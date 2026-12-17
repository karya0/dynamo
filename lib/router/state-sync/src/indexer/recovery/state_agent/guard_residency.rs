// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, time::Duration};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::residency::ResidencyOwner;
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_router_protocol::identity::CacheOwnerId;
use dynamo_runtime::protocols::EndpointId;
use serde::{Deserialize, Serialize};
use tokio::{
    sync::{mpsc, oneshot},
    time::Instant,
};

use super::{Indexer, OwnerRuntime, SharedFence, clear_cache_owner};

// The controller schedules expiry at this age. A pending index operation can
// delay processing expiry, so fetch hints continue to be advisory.
const LEASE: Duration = Duration::from_secs(5);
const MAX_HASHES: usize = 16_384;

/// One inventory cut from a standalone Guard. The trusted caller binds the
/// physical Guard to its advertised Dynamo publisher and obtains a new cut
/// (with its next sequence) periodically, even when residency is unchanged.
#[derive(Debug, Serialize, Deserialize)]
pub struct GuardResidencySnapshot {
    /// Decimal Dynamo publisher ID of the destination cache owner.
    pub guard_incarnation: String,
    pub sequence: u64,
    pub sources: Vec<GuardResidencyPrefix>,
}

/// Native hashes confirmed by Guard for a transfer. Each row describes one
/// root-aligned prefix; several rows may refer to the same origin.
#[derive(Debug, Serialize, Deserialize)]
pub struct GuardResidencyPrefix {
    /// The canonical Display representation of a Dynamo CacheOwnerId.
    pub source_id: String,
    /// Decimal publisher ID of that owner at copy time.
    pub source_incarnation: String,
    pub hashes: Vec<ExternalSequenceBlockHash>,
}

type Origin = (CacheOwnerId, u64);

struct Prefix {
    origin: Origin,
    hashes: Vec<ExternalSequenceBlockHash>,
}

pub(in crate::indexer) struct GuardResidencyCommand {
    owner: CacheOwnerId,
    publisher: u64,
    sequence: u64,
    prefixes: Vec<Prefix>,
    deadline: Instant,
    fresh_until: Option<Instant>,
    reply: oneshot::Sender<Result<()>>,
}

#[derive(Clone)]
pub(in crate::indexer) struct GuardResidencyIngress {
    endpoint: EndpointId,
    commands: mpsc::Sender<GuardResidencyCommand>,
}

impl GuardResidencyIngress {
    pub(super) fn channel(endpoint: EndpointId) -> (Self, mpsc::Receiver<GuardResidencyCommand>) {
        let (commands, rx) = mpsc::channel(16);
        (Self { endpoint, commands }, rx)
    }

    pub(in crate::indexer) fn endpoint(&self) -> &EndpointId {
        &self.endpoint
    }

    pub(in crate::indexer) async fn submit(
        &self,
        owner: CacheOwnerId,
        snapshot: GuardResidencySnapshot,
        fresh_until: Option<Instant>,
    ) -> Result<()> {
        let deadline = Instant::now() + LEASE;
        let publisher = snapshot
            .guard_incarnation
            .parse()
            .context("invalid Guard publisher ID")?;
        ensure!(
            snapshot.sequence > 0,
            "Guard snapshot sequence must be positive"
        );
        ensure!(
            snapshot.sources.len() <= MAX_HASHES,
            "too many Guard prefixes"
        );
        let mut count = 0usize;
        let mut prefixes = Vec::with_capacity(snapshot.sources.len());
        for prefix in snapshot.sources {
            count = count.saturating_add(prefix.hashes.len());
            ensure!(count <= MAX_HASHES, "too many Guard hashes");
            let source: CacheOwnerId = prefix
                .source_id
                .parse()
                .context("invalid Guard source owner")?;
            let source_publisher = prefix
                .source_incarnation
                .parse()
                .context("invalid Guard source publisher ID")?;
            ensure!(
                source != owner && source.pool().indexer_domain() == owner.pool().indexer_domain(),
                "Guard source must be a different owner in the same indexer domain"
            );
            if !prefix.hashes.is_empty() {
                prefixes.push(Prefix {
                    origin: (source, source_publisher),
                    hashes: prefix.hashes,
                });
            }
        }
        let (reply, response) = oneshot::channel();
        self.commands
            .send(GuardResidencyCommand {
                owner,
                publisher,
                sequence: snapshot.sequence,
                prefixes,
                deadline,
                fresh_until,
                reply,
            })
            .await
            .context("Guard residency ingress closed")?;
        response.await.context("Guard residency ingress closed")?
    }
}

struct AdmittedSnapshot {
    publisher: u64,
    sequence: u64,
    deadline: Option<Instant>,
    // One source provenance per confirmed native hash. The Dynamo index owns
    // prefix transitions. Keeping this receipt set allows evictions after the
    // origin disappears without making still-held hashes depend on it again.
    admitted: HashMap<ExternalSequenceBlockHash, Origin>,
}

#[derive(Default)]
pub(super) struct GuardResidencies(HashMap<CacheOwnerId, AdmittedSnapshot>);

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn guard_rejects_another_indexer_domain_before_queueing() {
        let owner: CacheOwnerId =
            "11111111111111111111111111111111:22222222222222222222222222222222/0000000000000003/44444444444444444444444444444444"
                .parse()
                .unwrap();
        let source_id = "33333333333333333333333333333333:22222222222222222222222222222222/0000000000000003/55555555555555555555555555555555";
        let (ingress, mut commands) =
            GuardResidencyIngress::channel(EndpointId::from("test/worker/generate"));
        let snapshot = GuardResidencySnapshot {
            guard_incarnation: "15".into(),
            sequence: 1,
            sources: vec![GuardResidencyPrefix {
                source_id: source_id.into(),
                source_incarnation: "10".into(),
                hashes: vec![ExternalSequenceBlockHash(7)],
            }],
        };
        let result = tokio::select! {
            _ = commands.recv() => panic!("another domain entered the Guard queue"),
            result = ingress.submit(owner, snapshot, None) => result,
        };
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("same indexer domain")
        );
        assert!(commands.try_recv().is_err());
    }
}

impl GuardResidencies {
    pub(super) fn next_expiry(&self) -> Option<Instant> {
        self.0.values().filter_map(|state| state.deadline).min()
    }

    pub(super) fn expired_owners(&self) -> Vec<CacheOwnerId> {
        let now = Instant::now();
        self.0
            .iter()
            .filter(|(_, state)| state.deadline.is_some_and(|at| at <= now))
            .map(|(&owner, _)| owner)
            .collect()
    }

    /// Stops advertising the overlay on expiry or before native recovery.
    /// Keep the high-water mark for the same incarnation even after expiry.
    pub(super) async fn withdraw(
        &mut self,
        owner: CacheOwnerId,
        indexer: &Indexer,
        runtime: &HashMap<CacheOwnerId, OwnerRuntime>,
    ) -> Result<()> {
        let Some(state) = self.0.get_mut(&owner) else {
            return Ok(());
        };
        if runtime.get(&owner).and_then(|state| state.publisher_id) != Some(state.publisher) {
            state.deadline = None;
            state.admitted.clear();
        } else if state.deadline.is_some() {
            if let Err(error) = clear_cache_owner(indexer, owner, 0).await {
                state.deadline = Some(Instant::now() + Duration::from_secs(1));
                return Err(error);
            }
            state.deadline = None;
            state.admitted.clear();
        }
        Ok(())
    }

    pub(super) async fn expire(
        &mut self,
        owner: CacheOwnerId,
        indexer: &Indexer,
        runtime: &HashMap<CacheOwnerId, OwnerRuntime>,
        fence: &SharedFence,
    ) -> Result<()> {
        let Some(target) = runtime.get(&owner).filter(|target| {
            self.0
                .get(&owner)
                .is_some_and(|snapshot| target.publisher_id == Some(snapshot.publisher))
        }) else {
            return self.withdraw(owner, indexer, runtime).await;
        };
        let published = {
            let mut fence = fence.lock().await;
            let published = fence.published.remove(&owner);
            if published.is_some() {
                fence.publish(indexer);
            }
            published
        };
        self.withdraw(owner, indexer, runtime).await?;
        let mut fence = fence.lock().await;
        if fence.revision(&owner) == target.revision
            && let Some(published) = published
        {
            fence.published.insert(owner, published);
            fence.publish(indexer);
        }
        Ok(())
    }

    pub(super) async fn apply(
        &mut self,
        command: GuardResidencyCommand,
        indexer: &Indexer,
        runtime: &HashMap<CacheOwnerId, OwnerRuntime>,
        fence: &SharedFence,
        withdrawn: &mpsc::UnboundedSender<(CacheOwnerId, u64)>,
    ) {
        let GuardResidencyCommand {
            owner,
            publisher,
            sequence,
            prefixes,
            deadline,
            fresh_until,
            reply,
        } = command;
        let result = self
            .apply_snapshot(
                owner,
                publisher,
                sequence,
                prefixes,
                deadline,
                fresh_until,
                indexer,
                runtime,
                fence,
                withdrawn,
            )
            .await;
        let _ = reply.send(result);
    }

    #[allow(clippy::too_many_arguments)]
    async fn apply_snapshot(
        &mut self,
        owner: CacheOwnerId,
        publisher: u64,
        sequence: u64,
        mut prefixes: Vec<Prefix>,
        deadline: Instant,
        fresh_until: Option<Instant>,
        indexer: &Indexer,
        runtime: &HashMap<CacheOwnerId, OwnerRuntime>,
        fence: &SharedFence,
        withdrawn: &mpsc::UnboundedSender<(CacheOwnerId, u64)>,
    ) -> Result<()> {
        let target = runtime
            .get(&owner)
            .filter(|target| {
                target.hint_ready
                    && target.publisher_id == Some(publisher)
                    && target.attachment_generation.is_none()
            })
            .context("Guard publisher is stale or has not recovered")?;
        let mut target_ingest = target
            .ingest
            .as_ref()
            .context("Guard publisher is unbound")?
            .lock()
            .await;
        ensure!(
            !target_ingest.retired
                && !target_ingest.recovery_required
                && target_ingest.tail.is_none()
                && target_ingest.recovered_cursor == 0,
            "Guard snapshot requires a ready, empty V2 event source"
        );
        let admission_deadline =
            fresh_until.map_or(deadline, |fresh_until| fresh_until.min(deadline));
        ensure!(
            admission_deadline > Instant::now(),
            "Guard snapshot expired before admission"
        );
        ensure!(
            fence.lock().await.revision(&owner) == target.revision,
            "Guard publisher was withdrawn during admission"
        );

        let state = self.0.entry(owner).or_insert_with(|| AdmittedSnapshot {
            publisher,
            sequence: 0,
            deadline: None,
            admitted: HashMap::new(),
        });
        if state.publisher != publisher {
            *state = AdmittedSnapshot {
                publisher,
                sequence: 0,
                deadline: None,
                admitted: HashMap::new(),
            };
        }
        if sequence <= state.sequence {
            // A duplicate must not extend the lease; a late frame cannot
            // repopulate entries already removed by a newer snapshot.
            return Ok(());
        }

        let mut confirmed = HashMap::new();
        for prefix in &prefixes {
            for &hash in &prefix.hashes {
                confirmed
                    .entry(hash)
                    .and_modify(|origin| {
                        if let Some(admitted) = state.admitted.get(&hash).copied()
                            && (Some(admitted) == *origin || admitted == prefix.origin)
                        {
                            *origin = Some(admitted);
                        } else if *origin != Some(prefix.origin) {
                            *origin = None;
                        }
                    })
                    .or_insert(Some(prefix.origin));
            }
        }
        let removed: Vec<_> = state
            .admitted
            .iter()
            .filter_map(|(&hash, &origin)| {
                (confirmed.get(&hash) != Some(&Some(origin))).then_some(hash)
            })
            .collect();
        prefixes.retain(|prefix| {
            prefix
                .hashes
                .iter()
                .all(|hash| confirmed.get(hash) == Some(&Some(prefix.origin)))
                && prefix
                    .hashes
                    .iter()
                    .any(|hash| state.admitted.get(hash) != Some(&prefix.origin))
                && runtime.get(&prefix.origin.0).is_some_and(|source| {
                    (source.ready || source.hint_ready)
                        && source.publisher_id == Some(prefix.origin.1)
                })
        });

        let mut projection = fence.lock().await;
        ensure!(
            projection.revision(&owner) == target.revision,
            "Guard publisher was withdrawn during admission"
        );
        ensure!(
            admission_deadline > Instant::now(),
            "Guard snapshot expired before admission"
        );
        prefixes.retain(|prefix| {
            let source = prefix.origin.0;
            runtime[&source].revision == projection.revision(&source)
        });
        state.deadline = Some(deadline);
        target_ingest.guard_snapshot = true;
        if removed.is_empty() && prefixes.is_empty() {
            state.sequence = sequence;
            return Ok(());
        }

        // Keep the independent discovery fence free to withdraw any owner
        // while the lane work runs. Hide only the Guard during its update.
        let published = projection.published.remove(&owner);
        if published.is_some() {
            projection.publish(indexer);
        }
        drop(projection);

        let retire = |error, ingest: &mut super::OwnerIngest| {
            ingest.recovery_required = true;
            let _ = withdrawn.send((owner, publisher));
            error
        };
        indexer
            .remove_cache_owner_residency(owner, &removed)
            .await
            .map_err(|error| retire(error, &mut target_ingest))?;
        state
            .admitted
            .retain(|hash, origin| confirmed.get(hash) == Some(&Some(*origin)));
        for prefix in prefixes {
            let source = prefix.origin.0;
            let source_state = &runtime[&source];
            let Some(source_ingest) = &source_state.ingest else {
                continue;
            };
            let source_ingest = source_ingest.lock().await;
            if source_ingest.retired
                || source_ingest.recovery_required
                || source_ingest.tail.is_some()
            {
                continue;
            }
            {
                let projection = fence.lock().await;
                if projection.revision(&owner) != target.revision
                    || admission_deadline <= Instant::now()
                {
                    break;
                }
                if projection.revision(&source) != source_state.revision {
                    continue;
                }
            }
            match indexer
                .add_cache_owner_residency(
                    ResidencyOwner::cache_owner(source),
                    owner,
                    &prefix.hashes,
                )
                .await
            {
                Ok(()) => {
                    let source_current =
                        fence.lock().await.revision(&source) == source_state.revision;
                    if source_current {
                        state
                            .admitted
                            .extend(prefix.hashes.into_iter().map(|hash| (hash, prefix.origin)));
                    } else {
                        let rollback: Vec<_> = prefix
                            .hashes
                            .into_iter()
                            .filter(|hash| !state.admitted.contains_key(hash))
                            .collect();
                        indexer
                            .remove_cache_owner_residency(owner, &rollback)
                            .await
                            .map_err(|error| retire(error, &mut target_ingest))?;
                    }
                }
                // A cold router, partial physical prefix or prior eviction can
                // leave gaps. Another independently confirmed prefix can still
                // resolve. The next full snapshot can retry any misses.
                Err(dynamo_kv_indexer::host::KvRouterError::BlockNotFound) => {}
                Err(error) => {
                    tracing::warn!(%owner, %source, %error, "Guard prefix admission failed")
                }
            }
        }

        state.sequence = sequence;
        let mut projection = fence.lock().await;
        if admission_deadline <= Instant::now() {
            drop(projection);
            clear_cache_owner(indexer, owner, 0)
                .await
                .inspect_err(|_| {
                    target_ingest.recovery_required = true;
                    let _ = withdrawn.send((owner, publisher));
                })?;
            state.deadline = None;
            state.admitted.clear();
            projection = fence.lock().await;
        }
        if projection.revision(&owner) == target.revision
            && let Some(published) = published
        {
            projection.published.insert(owner, published);
            projection.publish(indexer);
        }
        Ok(())
    }
}
