// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, hash_map::Entry},
    path::Path,
    time::{Duration, SystemTime},
};

use anyhow::{Result, ensure};
use dynamo_kv_events::{
    event::{
        BlockIdMapping, BlockIdMappingUpdate, KvCacheEvent, KvCacheEventData, KvCacheRemoveData,
        KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
    },
    residency::{ResidencyDomain, StorageTier},
};
use dynamo_kv_hashing::ExternalSequenceBlockHash as BlockHash;
use dynamo_router_protocol::identity::CacheOwnerId;
use serde::Deserialize;
use tokio::{fs::File, io::AsyncReadExt};

const MAX_CUT_AGE: Duration = Duration::from_secs(3);
const MAX_METADATA: usize = 65_536;

#[derive(Deserialize)]
pub(crate) struct CopyCut {
    pub guard_endpoint: String,
    pub guard_incarnation: String,
    pub complete_native_ids: Vec<BlockHash>,
}

/// KVCR atomically replaces this file in the Guard pod's private volume.
pub(crate) async fn read_cut(path: &Path) -> Result<CopyCut> {
    let mut file = File::open(path).await?;
    let metadata = file.metadata().await?;
    ensure!(
        metadata.is_file() && cut_is_fresh(metadata.modified()?),
        "stale Guard copy feed"
    );
    let mut data = Vec::new();
    file.read_to_end(&mut data).await?;
    let cut: CopyCut = serde_json::from_slice(&data)?;
    ensure!(
        !cut.guard_endpoint.is_empty() && !cut.guard_incarnation.is_empty(),
        "missing Guard copy feed identity"
    );
    Ok(cut)
}

fn cut_is_fresh(modified: SystemTime) -> bool {
    modified.elapsed().is_ok_and(|age| age < MAX_CUT_AGE)
}

#[derive(Clone, PartialEq)]
struct Descriptor {
    block: KvCacheStoredBlockData,
    parent: Option<BlockHash>,
    alias: Option<BlockIdMapping>,
}

/// Match fully confirmed native IDs to Stored events in the Guard's indexer domain.
#[derive(Default)]
pub struct GuardJoin {
    metadata: HashMap<BlockHash, Option<Descriptor>>,
    published: HashMap<BlockHash, Descriptor>,
}

impl GuardJoin {
    pub fn observe(&mut self, owner: CacheOwnerId, event: &RouterEvent) {
        if !event.state_source.is_some_and(|source| {
            source != owner && source.pool().indexer_domain() == owner.pool().indexer_domain()
        }) || event.storage_tier != StorageTier::HostPinned
            || event.resolved_residency_domain() != Ok(ResidencyDomain::CacheOwner)
            || event.kv_cache_group.is_some()
        {
            return;
        }
        let KvCacheEventData::Stored(store) = &event.event.data else {
            // A Worker clear cannot invalidate a confirmed copy on the Guard.
            return;
        };
        let mut parent = store.parent_hash;
        for block in &store.blocks {
            let alias = if let Some(mapping) = &event.block_id_mapping {
                let Some(alias) = mapping
                    .stored
                    .iter()
                    .find(|row| row.routing == block.block_hash)
                else {
                    parent = Some(block.block_hash);
                    continue;
                };
                Some(*alias)
            } else {
                None
            };
            let descriptor = Descriptor {
                block: block.clone(),
                parent,
                alias,
            };
            let at_capacity = self.metadata.len() == MAX_METADATA;
            match self
                .metadata
                .entry(alias.map_or(block.block_hash, |alias| alias.native))
            {
                Entry::Occupied(mut row) if row.get().as_ref() != Some(&descriptor) => {
                    row.insert(None);
                }
                Entry::Vacant(row) if !at_capacity => {
                    row.insert(Some(descriptor));
                    if self.metadata.len() == MAX_METADATA {
                        tracing::warn!(
                            MAX_METADATA,
                            "Guard metadata limit reached; ignoring new blocks"
                        );
                    }
                }
                _ => {}
            }
            parent = Some(block.block_hash);
        }
    }

    pub(crate) fn clear_published(&mut self) {
        self.published.clear();
    }

    pub fn update(
        &mut self,
        owner: CacheOwnerId,
        rank: u32,
        complete_native_ids: &[BlockHash],
    ) -> Vec<RouterEvent> {
        let mut next = HashMap::new();
        for native_id in complete_native_ids {
            if let Some(Some(row)) = self.metadata.get(native_id) {
                next.entry(row.block.block_hash)
                    .or_insert_with(|| row.clone());
            }
        }
        let make_event = |data| {
            RouterEvent::with_cache_owner(
                0,
                KvCacheEvent {
                    event_id: 0,
                    data,
                    dp_rank: rank,
                },
                StorageTier::HostPinned,
                owner,
            )
        };
        let mut stores = Vec::new();
        for (hash, row) in &next {
            if self.published.get(hash) != Some(row) {
                let mut event = make_event(KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: row.parent,
                    start_position: row.parent.is_none().then_some(0),
                    blocks: vec![row.block.clone()],
                }));
                event.block_id_mapping = row.alias.map(|alias| {
                    Box::new(BlockIdMappingUpdate {
                        stored: vec![alias],
                        removed: Vec::new(),
                    })
                });
                stores.push(event);
            }
        }
        let mut removals = Vec::new();
        for (hash, prior) in &self.published {
            if next.get(hash) != Some(prior) {
                let mut event = make_event(KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![*hash],
                }));
                event.block_id_mapping = prior.alias.map(|alias| {
                    Box::new(BlockIdMappingUpdate {
                        stored: Vec::new(),
                        removed: vec![alias.native],
                    })
                });
                removals.push(event);
            }
        }
        self.published = next;
        removals.extend(stores);
        removals
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_hashing::LocalBlockHash;

    #[test]
    fn copy_cut_accepts_the_flat_feed() -> Result<()> {
        let cut: CopyCut = serde_json::from_value(serde_json::json!({
            "guard_endpoint": "tcp://guard:9000",
            "guard_incarnation": "guard-1",
            "complete_native_ids": [u64::MAX],
        }))?;
        assert_eq!(cut.complete_native_ids, vec![BlockHash(u64::MAX)]);
        Ok(())
    }

    #[test]
    fn joins_compatible_owners_across_ranks_and_withdraws_evicted_copy() -> Result<()> {
        let owner: CacheOwnerId = format!("{0:032x}:{0:032x}/{0:016x}/{0:032x}", 1).parse()?;
        let guard: CacheOwnerId = format!("{0:032x}:{0:032x}/{0:016x}/{1:032x}", 1, 2).parse()?;
        let other_owner = format!("{0:032x}:{0:032x}/{0:016x}/{1:032x}", 1, 3).parse()?;
        let incompatible = format!("{1:032x}:{0:032x}/{0:016x}/{0:032x}", 1, 3).parse()?;
        let store = |source, rank, id| {
            RouterEvent::with_cache_owner(
                7,
                KvCacheEvent {
                    event_id: 0,
                    data: KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: None,
                        start_position: Some(0),
                        blocks: vec![KvCacheStoredBlockData {
                            block_hash: BlockHash(id),
                            tokens_hash: LocalBlockHash(id),
                            mm_extra_info: None,
                        }],
                    }),
                    dp_rank: rank,
                },
                StorageTier::HostPinned,
                source,
            )
        };
        let mut join = GuardJoin::default();
        join.observe(guard, &store(incompatible, 0, 1));
        join.observe(guard, &store(guard, 0, 2));
        let confirmed = [BlockHash(1), BlockHash(2)];
        assert!(join.update(guard, 0, &confirmed).is_empty());

        join.observe(guard, &store(owner, 1, 1));
        join.observe(guard, &store(other_owner, 2, 2));
        let stored = join.update(guard, 0, &confirmed);
        assert_eq!(stored.len(), 2);
        assert!(stored.iter().all(|event| event.event.dp_rank == 0));

        let removed = join.update(guard, 0, &confirmed[..1]);
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            removed[0].event.data,
            KvCacheEventData::Removed(_)
        ));

        join.metadata
            .extend((3..=MAX_METADATA as u64).map(|id| (BlockHash(id), None)));
        join.observe(guard, &store(owner, 1, MAX_METADATA as u64 + 1));
        assert_eq!(join.metadata.len(), MAX_METADATA);
        let mut conflict = store(other_owner, 2, 1);
        let KvCacheEventData::Stored(store_data) = &mut conflict.event.data else {
            unreachable!();
        };
        store_data.blocks[0].tokens_hash = LocalBlockHash(3);
        join.observe(guard, &conflict);
        let withdrawn = join.update(guard, 0, &confirmed[..1]);
        assert_eq!(withdrawn.len(), 1);
        assert!(matches!(
            &withdrawn[0].event.data,
            KvCacheEventData::Removed(data) if data.block_hashes == [BlockHash(1)]
        ));
        join.observe(guard, &store(owner, 1, 1));
        assert!(join.update(guard, 0, &confirmed[..1]).is_empty());
        Ok(())
    }
}
