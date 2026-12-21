// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, path::Path, time::Duration};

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

#[derive(Deserialize)]
pub(crate) struct CopyCut {
    pub guard_endpoint: String,
    pub guard_incarnation: String,
    pub sources: Vec<CopySource>,
}

#[derive(Deserialize)]
pub(crate) struct CopySource {
    source_id: String,
    source_incarnation: String,
    rank: u32,
    copies: Vec<ConfirmedCopy>,
}

/// KVCR atomically replaces this file in the Guard pod's private volume.
pub(crate) async fn read_cut(path: &Path) -> Result<CopyCut> {
    let mut file = File::open(path).await?;
    let metadata = file.metadata().await?;
    ensure!(
        metadata.is_file() && metadata.modified()?.elapsed()? < MAX_CUT_AGE,
        "stale Guard copy feed"
    );
    let mut data = Vec::new();
    file.read_to_end(&mut data).await?;
    Ok(serde_json::from_slice(&data)?)
}

#[derive(Deserialize)]
struct ConfirmedCopy {
    native_id: BlockHash,
    key: String,
}

type Source = (CacheOwnerId, u64, u32);

#[derive(Clone, PartialEq)]
struct Descriptor {
    block: KvCacheStoredBlockData,
    parent: Option<BlockHash>,
    alias: Option<BlockIdMapping>,
}

/// Confirmed copies are matched against their source publisher and rank.
#[derive(Default)]
pub(crate) struct GuardJoin {
    metadata: HashMap<(Source, BlockHash), Option<Descriptor>>,
    published: HashMap<BlockHash, Descriptor>,
}

impl GuardJoin {
    pub fn observe(
        &mut self,
        owner: CacheOwnerId,
        publisher: u64,
        event: &RouterEvent,
    ) -> Result<()> {
        let Some(source) = event.state_source.filter(|source| {
            *source != owner && source.pool().indexer_domain() == owner.pool().indexer_domain()
        }) else {
            return Ok(());
        };
        let source = (source, publisher, event.event.dp_rank);
        if event.storage_tier != StorageTier::HostPinned
            || event.resolved_residency_domain() != Ok(ResidencyDomain::CacheOwner)
            || event.kv_cache_group.is_some()
        {
            return Ok(());
        }
        let KvCacheEventData::Stored(store) = &event.event.data else {
            // A Worker clear cannot invalidate a confirmed copy on the Guard.
            return Ok(());
        };
        let mut parent = store.parent_hash;
        for block in &store.blocks {
            let alias = if let Some(mapping) = &event.block_id_mapping {
                let mut aliases = mapping
                    .stored
                    .iter()
                    .filter(|row| row.routing == block.block_hash);
                let Some(alias) = aliases.next().filter(|_| aliases.next().is_none()) else {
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
                .and_modify(|prior| {
                    if prior.as_ref() != Some(&descriptor) {
                        *prior = None;
                    }
                })
                .or_insert(Some(descriptor));
            parent = Some(block.block_hash);
        }
        ensure!(
            self.metadata.len() <= 65_536,
            "Guard metadata limit exceeded"
        );
        Ok(())
    }

    pub fn update(
        &mut self,
        owner: CacheOwnerId,
        rank: u32,
        sources: Vec<CopySource>,
    ) -> Result<Vec<RouterEvent>> {
        let mut candidates = HashMap::new();
        for source in sources.into_iter().filter(|source| source.rank == rank) {
            let source_key = (
                source.source_id.parse()?,
                source.source_incarnation.parse()?,
                rank,
            );
            for copy in source.copies {
                // The router matches attention group zero. KVCR confirms individual keys.
                if !copy.key.ends_with("00000000") {
                    continue;
                }
                if let Some(Some(row)) = self.metadata.get(&(source_key, copy.native_id)) {
                    candidates
                        .entry(row.block.block_hash)
                        .and_modify(|prior| {
                            if *prior != Some(row) {
                                *prior = None;
                            }
                        })
                        .or_insert(Some(row));
                }
            }
        }
        let next: HashMap<_, _> = candidates
            .into_iter()
            .filter_map(|(hash, row)| Some((hash, row?.clone())))
            .collect();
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
        let source = |id: CacheOwnerId, publisher: u64, ids: &[u64]| CopySource {
            source_id: id.to_string(),
            source_incarnation: publisher.to_string(),
            rank: 0,
            copies: ids
                .iter()
                .map(|&id| ConfirmedCopy {
                    native_id: BlockHash(id),
                    key: format!("{id:016x}00000000"),
                })
                .collect(),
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
            41,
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
        )?;
        assert!(
            join.update(
                guard,
                0,
                vec![source(guard, 41, &[1]), source(owner, 42, &[2])]
            )?
            .is_empty()
        );
        assert_eq!(
            join.update(guard, 0, vec![source(owner, 41, &[1, 2])])?
                .len(),
            2
        );
        let removed = join.update(guard, 0, vec![source(owner, 41, &[1])])?;
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            removed[0].event.data,
            KvCacheEventData::Removed(_)
        ));
        Ok(())
    }
}
