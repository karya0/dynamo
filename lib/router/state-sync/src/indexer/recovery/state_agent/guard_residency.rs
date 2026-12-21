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

use super::{
    Indexer, OwnerRuntime, ProjectionFence, PublishedOwner, SharedFence, clear_cache_owner,
};

// The controller schedules expiry at this age. A pending index operation can
// delay processing expiry, so fetch hints continue to be advisory.
const LEASE: Duration = Duration::from_secs(5);
const MAX_HASHES: usize = 16_384;

/// One inventory cut from a standalone Guard. The trusted caller binds the
/// physical Guard to its advertised Dynamo publisher and obtains a new cut
/// (with its next sequence) periodically, even when residency is unchanged.
#[derive(Debug, Serialize, Deserialize)]
pub struct GuardResidencySnapshot {
    /// Physical Guard identity. The file reader binds it to a Dynamo publisher.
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

struct GuardCut {
    owner: CacheOwnerId,
    publisher: u64,
    sequence: u64,
    prefixes: Vec<Prefix>,
    deadline: Instant,
    admission_deadline: Instant,
}

pub(in crate::indexer) struct GuardResidencyCommand {
    cut: GuardCut,
    reply: oneshot::Sender<Result<()>>,
}

#[derive(Clone)]
pub struct GuardResidencyIngress {
    endpoint: EndpointId,
    commands: mpsc::Sender<GuardResidencyCommand>,
}

impl GuardResidencyIngress {
    pub(super) fn channel(endpoint: EndpointId) -> (Self, mpsc::Receiver<GuardResidencyCommand>) {
        let (commands, rx) = mpsc::channel(16);
        (Self { endpoint, commands }, rx)
    }

    pub fn endpoint(&self) -> &EndpointId {
        &self.endpoint
    }

    /// Submit a cut already authenticated and bound to its Dynamo publisher.
    pub async fn submit(
        &self,
        owner: CacheOwnerId,
        publisher: u64,
        snapshot: GuardResidencySnapshot,
        fresh_until: Option<Instant>,
    ) -> Result<()> {
        let deadline = Instant::now() + LEASE;
        let admission_deadline = fresh_until.unwrap_or(deadline).min(deadline);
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
                cut: GuardCut {
                    owner,
                    publisher,
                    sequence: snapshot.sequence,
                    prefixes,
                    deadline,
                    admission_deadline,
                },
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

impl AdmittedSnapshot {
    fn new(publisher: u64) -> Self {
        Self {
            publisher,
            sequence: 0,
            deadline: None,
            admitted: HashMap::new(),
        }
    }

    fn clear(&mut self) {
        self.deadline = None;
        self.admitted.clear();
    }
}

impl ProjectionFence {
    fn hide_guard(&mut self, indexer: &Indexer, owner: CacheOwnerId) -> Option<PublishedOwner> {
        let published = self.published.remove(&owner);
        if published.is_some() {
            self.publish(indexer);
        }
        published
    }

    fn restore_guard(
        &mut self,
        indexer: &Indexer,
        owner: CacheOwnerId,
        target: &OwnerRuntime,
        published: Option<PublishedOwner>,
    ) {
        if self.revision(&owner) == target.revision
            && let Some(published) = published
        {
            self.published.insert(owner, published);
            self.publish(indexer);
        }
    }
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
            result = ingress.submit(owner, 15, snapshot, None) => result,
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

    /// Stop advertising on expiry or before native recovery. Keep the sequence
    /// high-water mark until a different publisher takes over the owner.
    pub(super) async fn withdraw(
        &mut self,
        owner: CacheOwnerId,
        indexer: &Indexer,
        target: Option<&OwnerRuntime>,
        projection: Option<&SharedFence>,
    ) -> Result<()> {
        let Some(state) = self.0.get_mut(&owner) else {
            return Ok(());
        };
        if let Some(target) = target.filter(|target| {
            state.deadline.is_some() && target.publisher_id == Some(state.publisher)
        }) {
            let published = match projection {
                Some(fence) => fence.lock().await.hide_guard(indexer, owner),
                None => None,
            };
            if let Err(error) = clear_cache_owner(indexer, owner, 0).await {
                state.deadline = Some(Instant::now() + Duration::from_secs(1));
                return Err(error);
            }
            if let Some(fence) = projection {
                fence
                    .lock()
                    .await
                    .restore_guard(indexer, owner, target, published);
            }
        }
        state.clear();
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
        let result = self
            .apply_snapshot(command.cut, indexer, runtime, fence, withdrawn)
            .await;
        let _ = command.reply.send(result);
    }

    async fn apply_snapshot(
        &mut self,
        cut: GuardCut,
        indexer: &Indexer,
        runtime: &HashMap<CacheOwnerId, OwnerRuntime>,
        fence: &SharedFence,
        withdrawn: &mpsc::UnboundedSender<(CacheOwnerId, u64)>,
    ) -> Result<()> {
        let GuardCut {
            owner,
            publisher,
            sequence,
            mut prefixes,
            deadline,
            admission_deadline,
        } = cut;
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
        ensure!(
            admission_deadline > Instant::now(),
            "Guard snapshot expired before admission"
        );
        ensure!(
            fence.lock().await.revision(&owner) == target.revision,
            "Guard publisher was withdrawn during admission"
        );

        let state = self
            .0
            .entry(owner)
            .or_insert_with(|| AdmittedSnapshot::new(publisher));
        if state.publisher != publisher {
            *state = AdmittedSnapshot::new(publisher);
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
        let published = projection.hide_guard(indexer, owner);
        drop(projection);

        let retire = |ingest: &mut super::OwnerIngest| {
            ingest.recovery_required = true;
            let _ = withdrawn.send((owner, publisher));
        };
        indexer
            .remove_cache_owner_residency(owner, &removed)
            .await
            .inspect_err(|_| retire(&mut target_ingest))?;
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
                Ok(()) => {}
                // A later full inventory can retry unresolved prefixes.
                Err(dynamo_kv_indexer::host::KvRouterError::BlockNotFound) => continue,
                Err(error) => {
                    tracing::warn!(%owner, %source, %error, "Guard prefix admission failed");
                    continue;
                }
            }
            if fence.lock().await.revision(&source) == source_state.revision {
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
                    .inspect_err(|_| retire(&mut target_ingest))?;
            }
        }

        state.sequence = sequence;
        let mut projection = fence.lock().await;
        let expired = admission_deadline <= Instant::now();
        if expired {
            drop(projection);
            clear_cache_owner(indexer, owner, 0)
                .await
                .inspect_err(|_| retire(&mut target_ingest))?;
            state.clear();
            projection = fence.lock().await;
        }
        projection.restore_guard(indexer, owner, target, published);
        ensure!(!expired, "Guard snapshot expired during admission");
        Ok(())
    }
}
