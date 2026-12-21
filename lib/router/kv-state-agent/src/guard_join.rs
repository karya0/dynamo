// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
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
    pub sources: Vec<CopySource>,
}

#[derive(Deserialize)]
/// A KVCR source's native IDs with every required group confirmed.
pub struct CopySource {
    source_id: String,
    rank: u32,
    complete_native_ids: Vec<BlockHash>,
}

/// KVCR atomically replaces this file in the Guard pod's private volume.
pub(crate) async fn read_cut(path: &Path) -> Result<(CopyCut, SystemTime)> {
    let mut file = File::open(path).await?;
    let metadata = file.metadata().await?;
    let modified = metadata.modified()?;
    ensure!(
        metadata.is_file() && cut_is_fresh(modified),
        "stale Guard copy feed"
    );
    let mut data = Vec::new();
    file.read_to_end(&mut data).await?;
    let cut: CopyCut = serde_json::from_slice(&data)?;
    ensure!(
        !cut.guard_endpoint.is_empty() && !cut.guard_incarnation.is_empty(),
        "missing Guard copy feed identity"
    );
    Ok((cut, modified))
}

pub(crate) fn cut_is_fresh(modified: SystemTime) -> bool {
    modified.elapsed().is_ok_and(|age| age < MAX_CUT_AGE)
}

#[derive(Clone, PartialEq)]
struct Descriptor {
    block: KvCacheStoredBlockData,
    parent: Option<BlockHash>,
    alias: Option<BlockIdMapping>,
}

/// Match fully confirmed copies to source-owner Stored events.
#[derive(Default)]
pub struct GuardJoin {
    metadata: HashMap<(CacheOwnerId, BlockHash), Descriptor>,
    published: HashMap<BlockHash, Descriptor>,
}

impl GuardJoin {
    pub fn observe(&mut self, owner: CacheOwnerId, rank: u32, event: &RouterEvent) {
        if self.metadata.len() == MAX_METADATA {
            return;
        }
        let Some(source) = event.state_source.filter(|source| {
            *source != owner && source.pool().indexer_domain() == owner.pool().indexer_domain()
        }) else {
            return;
        };
        if event.event.dp_rank != rank
            || event.storage_tier != StorageTier::HostPinned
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
            self.metadata
                .entry((source, alias.map_or(block.block_hash, |alias| alias.native)))
                .or_insert(descriptor);
            if self.metadata.len() == MAX_METADATA {
                tracing::warn!(
                    MAX_METADATA,
                    "Guard metadata limit reached; ignoring new blocks"
                );
                break;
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
        sources: Vec<CopySource>,
    ) -> Result<Vec<RouterEvent>> {
        let mut next = HashMap::new();
        for source in sources.into_iter().filter(|source| source.rank == rank) {
            let source_id = source.source_id.parse()?;
            for native_id in source.complete_native_ids {
                if let Some(row) = self.metadata.get(&(source_id, native_id)) {
                    next.entry(row.block.block_hash)
                        .or_insert_with(|| row.clone());
                }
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
        Ok(removals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_hashing::LocalBlockHash;

    #[test]
    fn joins_only_matching_source_and_withdraws_evicted_copy() -> Result<()> {
        let owner: CacheOwnerId = format!("{0:032x}:{0:032x}/{0:016x}/{0:032x}", 1).parse()?;
        let guard: CacheOwnerId = format!("{0:032x}:{0:032x}/{0:016x}/{1:032x}", 1, 2).parse()?;
        let source = |id: CacheOwnerId, rank, ids: &[u64]| CopySource {
            source_id: id.to_string(),
            rank,
            complete_native_ids: ids.iter().copied().map(BlockHash).collect(),
        };
        let store = KvCacheEventData::Stored(KvCacheStoreData {
            parent_hash: None,
            start_position: Some(0),
            blocks: (1..=2)
                .map(|id| KvCacheStoredBlockData {
                    block_hash: BlockHash(id),
                    tokens_hash: LocalBlockHash(id),
                    mm_extra_info: None,
                })
                .collect(),
        });
        let mut join = GuardJoin::default();
        join.observe(
            guard,
            0,
            &RouterEvent::with_cache_owner(
                7,
                KvCacheEvent {
                    event_id: 0,
                    data: store,
                    dp_rank: 0,
                },
                StorageTier::HostPinned,
                owner,
            ),
        );
        assert!(
            join.update(
                guard,
                0,
                vec![source(guard, 0, &[1]), source(owner, 1, &[2])]
            )?
            .is_empty()
        );
        assert_eq!(
            join.update(guard, 0, vec![source(owner, 0, &[1, 2])])?
                .len(),
            2
        );
        let removed = join.update(guard, 0, vec![source(owner, 0, &[1])])?;
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            removed[0].event.data,
            KvCacheEventData::Removed(_)
        ));
        Ok(())
    }
}
