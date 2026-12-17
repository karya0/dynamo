// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, hash_map::Entry},
    sync::OnceLock,
};

use anyhow::Result;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use dynamo_runtime::component::Endpoint;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::EventPublisher;

use dynamo_state_sync::indexer::{
    MULTIMODAL_EMBEDDING_CACHE_SUBJECT, MultimodalEmbeddingCacheEvent,
    MultimodalEmbeddingCacheUpdate,
};

// Cache deltas are routing hints. Bound the queue so a slow event plane cannot
// grow memory without limit; if it fills, routing cache state may become stale.
const CACHE_UPDATE_CHANNEL_CAPACITY: usize = 4096;

// NATS rejects a message over the server's max_payload (1 MiB by default) and the
// event publisher does not expose the server's value, so a coalesced delta is split
// into events whose keys fit in 1 MiB minus headroom for the envelope and subject.
const MAX_EVENT_KEY_BYTES: usize = 1024 * 1024 - 64 * 1024;
// Upper bound of a msgpack string header, counted per key.
const KEY_OVERHEAD_BYTES: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheDeltaAction {
    Added,
    Removed,
}

pub struct MultimodalEmbeddingCachePublisher {
    tx: OnceLock<mpsc::Sender<MultimodalEmbeddingCacheUpdate>>,
    cancellation_token: CancellationToken,
}

impl MultimodalEmbeddingCachePublisher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish_delta(&self, added_keys: Vec<String>, removed_keys: Vec<String>) -> Result<()> {
        if added_keys.is_empty() && removed_keys.is_empty() {
            return Ok(());
        }

        self.publish_update(MultimodalEmbeddingCacheUpdate {
            added_keys,
            removed_keys,
        })
    }

    pub async fn create_endpoint(&self, endpoint: Endpoint) -> Result<()> {
        if self.tx.get().is_some() {
            return Ok(());
        }

        let worker_id = endpoint.drt().connection_id();
        let publisher =
            EventPublisher::for_endpoint(&endpoint, MULTIMODAL_EMBEDDING_CACHE_SUBJECT).await?;
        let (tx, rx) = mpsc::channel(CACHE_UPDATE_CHANNEL_CAPACITY);
        let cancellation_token = self.cancellation_token.clone();

        if self.tx.set(tx).is_err() {
            return Ok(());
        }

        endpoint.drt().runtime().secondary().spawn(async move {
            run_multimodal_embedding_cache_processor(publisher, worker_id, cancellation_token, rx)
                .await;
        });

        Ok(())
    }

    fn publish_update(&self, update: MultimodalEmbeddingCacheUpdate) -> Result<()> {
        let tx = self.tx.get().ok_or_else(|| {
            anyhow::anyhow!("multimodal embedding cache publisher not initialized")
        })?;
        tx.try_send(update).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => {
                anyhow::anyhow!("multimodal embedding cache publisher channel full")
            }
            mpsc::error::TrySendError::Closed(_) => {
                anyhow::anyhow!("multimodal embedding cache publisher channel closed")
            }
        })
    }
}

impl Default for MultimodalEmbeddingCachePublisher {
    fn default() -> Self {
        Self {
            tx: OnceLock::new(),
            cancellation_token: CancellationToken::new(),
        }
    }
}

impl Drop for MultimodalEmbeddingCachePublisher {
    fn drop(&mut self) {
        self.cancellation_token.cancel();
    }
}

async fn run_multimodal_embedding_cache_processor(
    publisher: EventPublisher,
    worker_id: u64,
    cancellation_token: CancellationToken,
    mut rx: mpsc::Receiver<MultimodalEmbeddingCacheUpdate>,
) {
    loop {
        tokio::select! {
            _ = cancellation_token.cancelled() => {
                tracing::debug!("Multimodal embedding cache publisher received cancellation signal");
                break;
            }
            update = rx.recv() => {
                let Some(update) = update else {
                    tracing::debug!("Multimodal embedding cache publisher channel closed");
                    break;
                };

                let delta = coalesce_delta_backlog(update, &mut rx);
                for update in split_delta(delta, MAX_EVENT_KEY_BYTES) {
                    let event = MultimodalEmbeddingCacheEvent { worker_id, update };
                    if let Err(error) = publisher.publish(&event).await {
                        tracing::warn!(
                            error = %error,
                            "failed to publish embedding cache state"
                        );
                    }
                }
            }
        }
    }
}

/// The net operation of every key in the backlog, in queue order: a key sits where its net
/// operation was first queued, and moves only when that operation changes. A repeated
/// announcement keeps its place ahead of what was queued after it. One entry per distinct key
/// is held while merging, however many times the key flips.
fn coalesce_delta_backlog(
    first_update: MultimodalEmbeddingCacheUpdate,
    rx: &mut mpsc::Receiver<MultimodalEmbeddingCacheUpdate>,
) -> Vec<(String, CacheDeltaAction)> {
    let mut net = HashMap::new();
    let mut next_position = 0;
    merge_delta(&mut net, &mut next_position, first_update);

    while let Ok(update) = rx.try_recv() {
        merge_delta(&mut net, &mut next_position, update);
    }

    let mut ops: Vec<_> = net
        .into_iter()
        .map(|(key, (position, action))| (position, key, action))
        .collect();
    ops.sort_unstable_by_key(|(position, _, _)| *position);
    ops.into_iter().map(|(_, key, action)| (key, action)).collect()
}

fn merge_delta(
    net: &mut HashMap<String, (usize, CacheDeltaAction)>,
    next_position: &mut usize,
    update: MultimodalEmbeddingCacheUpdate,
) {
    let added = update
        .added_keys
        .into_iter()
        .map(|key| (key, CacheDeltaAction::Added));
    let removed = update
        .removed_keys
        .into_iter()
        .map(|key| (key, CacheDeltaAction::Removed));
    for (key, action) in added.chain(removed) {
        match net.entry(key) {
            Entry::Occupied(entry) if entry.get().1 == action => {}
            Entry::Occupied(mut entry) => {
                entry.insert((*next_position, action));
                *next_position += 1;
            }
            Entry::Vacant(entry) => {
                entry.insert((*next_position, action));
                *next_position += 1;
            }
        }
    }
}

/// Split a coalesced delta, in order, into updates whose keys fit in `max_key_bytes`. Each key
/// appears in one update only, so the updates apply independently and, in order, leave a
/// subscriber in the state the whole delta would. A delta that fits is one update. A single key
/// that cannot fit in `max_key_bytes` on its own is rejected (logged at WARN, not published):
/// no event could carry it under the NATS payload limit.
fn split_delta(
    delta: Vec<(String, CacheDeltaAction)>,
    max_key_bytes: usize,
) -> Vec<MultimodalEmbeddingCacheUpdate> {
    let mut updates = Vec::new();
    let mut current = MultimodalEmbeddingCacheUpdate {
        added_keys: Vec::new(),
        removed_keys: Vec::new(),
    };
    let mut bytes = 0;
    for (key, action) in delta {
        let size = key.len() + KEY_OVERHEAD_BYTES;
        if size > max_key_bytes {
            tracing::warn!(
                key_bytes = key.len(),
                max_key_bytes,
                "dropping embedding cache key larger than the event size limit"
            );
            continue;
        }
        if bytes + size > max_key_bytes {
            updates.push(std::mem::replace(
                &mut current,
                MultimodalEmbeddingCacheUpdate {
                    added_keys: Vec::new(),
                    removed_keys: Vec::new(),
                },
            ));
            bytes = 0;
        }
        bytes += size;
        match action {
            CacheDeltaAction::Added => current.added_keys.push(key),
            CacheDeltaAction::Removed => current.removed_keys.push(key),
        }
    }
    if bytes > 0 {
        updates.push(current);
    }
    updates
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    const NATS_DEFAULT_MAX_PAYLOAD: usize = 1024 * 1024;

    fn update(added: &[String], removed: &[String]) -> MultimodalEmbeddingCacheUpdate {
        MultimodalEmbeddingCacheUpdate {
            added_keys: added.to_vec(),
            removed_keys: removed.to_vec(),
        }
    }

    /// A DRAM Guard registrar's startup: the announce, a replay of 60k 20-digit hashes (over
    /// 1 MiB of keys) and some removals, then a repeated announce. Every event fits in a NATS
    /// message, every key is published once with its net operation, and the announce keys stay
    /// first, so a router that applies the events in order never clears the replayed hashes.
    #[test]
    fn a_delta_over_the_payload_limit_is_split_without_losing_a_key() {
        let (tx, mut rx) = mpsc::channel(16);
        let announce = vec![
            "endpoint=tcp://guard:23280".to_string(),
            "instance=abc".to_string(),
        ];
        let added: Vec<String> = (0..60_000u64)
            .map(|i| (10_000_000_000_000_000_000 + i).to_string())
            .collect();
        let removed: Vec<String> = (0..1_000u64)
            .map(|i| (12_000_000_000_000_000_000 + i).to_string())
            .collect();
        tx.try_send(update(&added, &removed)).unwrap();
        // Re-adding a removed key moves it to its last operation.
        tx.try_send(update(&removed[..1], &[])).unwrap();
        tx.try_send(update(&announce, &[])).unwrap();
        let delta = coalesce_delta_backlog(update(&announce, &[]), &mut rx);
        let updates = split_delta(delta, MAX_EVENT_KEY_BYTES);

        assert!(updates.len() > 1);
        assert_eq!(updates[0].added_keys[..2], announce[..]);
        assert_eq!(updates.last().unwrap().added_keys.last(), Some(&removed[0]));
        let mut seen_added = HashSet::new();
        let mut seen_removed = HashSet::new();
        for update in &updates {
            let event = MultimodalEmbeddingCacheEvent {
                worker_id: u64::MAX,
                update: update.clone(),
            };
            let payload = rmp_serde::to_vec_named(&event).unwrap();
            // Leaves room for the envelope and subject.
            assert!(payload.len() + 4096 <= NATS_DEFAULT_MAX_PAYLOAD);
            for key in &update.added_keys {
                assert!(seen_added.insert(key.clone()), "{key} published twice");
            }
            for key in &update.removed_keys {
                assert!(seen_removed.insert(key.clone()), "{key} published twice");
            }
        }
        let mut expected_added: HashSet<String> = announce.iter().chain(&added).cloned().collect();
        expected_added.insert(removed[0].clone());
        let expected_removed: HashSet<String> = removed[1..].iter().cloned().collect();
        assert_eq!(seen_added, expected_added);
        assert_eq!(seen_removed, expected_removed);
    }

    #[test]
    fn a_delta_under_the_limit_is_one_update() {
        let (_tx, mut rx) = mpsc::channel(1);
        let keys = vec!["a".to_string(), "b".to_string()];
        let delta = coalesce_delta_backlog(update(&keys, &["c".to_string()]), &mut rx);
        let updates = split_delta(delta, MAX_EVENT_KEY_BYTES);
        assert_eq!(updates, [update(&keys, &["c".to_string()])]);
    }

    #[test]
    fn a_flipping_key_is_one_operation_at_its_last_flip() {
        let (tx, mut rx) = mpsc::channel(8);
        let flip = "k".to_string();
        let other = "o".to_string();
        tx.try_send(update(&[], &[flip.clone()])).unwrap();
        tx.try_send(update(&[other.clone()], &[])).unwrap();
        tx.try_send(update(&[flip.clone()], &[])).unwrap();
        tx.try_send(update(&[], &[flip.clone()])).unwrap();
        let delta = coalesce_delta_backlog(update(&[flip.clone()], &[]), &mut rx);
        // flip: Added, Removed, Added, Removed -> one Removed, placed after `other`.
        assert_eq!(
            delta,
            [
                (other, CacheDeltaAction::Added),
                (flip, CacheDeltaAction::Removed)
            ]
        );
    }

    #[test]
    fn a_key_larger_than_the_budget_is_rejected_at_the_boundary() {
        let max = 100;
        let fits = "a".repeat(max - KEY_OVERHEAD_BYTES);
        let too_big = "b".repeat(max - KEY_OVERHEAD_BYTES + 1);
        let delta = vec![
            ("x".to_string(), CacheDeltaAction::Added),
            (too_big, CacheDeltaAction::Added),
            (fits.clone(), CacheDeltaAction::Removed),
        ];
        let updates = split_delta(delta, max);
        // The exact-fit key gets its own event; the oversized one is dropped.
        assert_eq!(
            updates,
            [update(&["x".to_string()], &[]), update(&[], &[fits])]
        );
        assert!(split_delta(vec![("c".repeat(max), CacheDeltaAction::Added)], max).is_empty());
    }
}
