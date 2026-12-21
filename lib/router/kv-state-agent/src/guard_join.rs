// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    time::Duration,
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
const MAX_CUT_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Deserialize)]
pub(crate) struct CopyCut {
    pub guard_endpoint: String,
    pub guard_incarnation: String,
    pub compatibility_digest: String,
    pub sequence: u64,
    pub sources: Vec<CopySource>,
}

#[derive(Deserialize)]
pub(crate) struct CopySource {
    pub source_id: String,
    pub source_incarnation: String,
    pub endpoint: String,
    pub incarnation: String,
    pub rank: u32,
    pub copies: Vec<ConfirmedCopy>,
}

/// KVCR atomically replaces this file in the Guard pod's private volume.
pub(crate) async fn read_cut(path: &Path) -> Result<CopyCut> {
    anyhow::ensure!(
        tokio::fs::symlink_metadata(path).await?.is_file(),
        "expected a Guard copy file"
    );
    let file = File::open(path).await?;
    let metadata = file.metadata().await?;
    ensure!(
        metadata.is_file() && metadata.modified()?.elapsed()? < MAX_CUT_AGE,
        "stale Guard copy feed"
    );
    let mut data = Vec::new();
    file.take(MAX_CUT_BYTES + 1).read_to_end(&mut data).await?;
    ensure!(
        data.len() as u64 <= MAX_CUT_BYTES,
        "Guard copy feed exceeds its size limit"
    );
    Ok(serde_json::from_slice(&data)?)
}

#[derive(Deserialize, PartialEq, Eq)]
pub(crate) struct ConfirmedCopy {
    native_id: BlockHash,
    key: String,
    generation: u64,
}

impl CopySource {
    pub fn matches_worker(
        &self,
        owner: CacheOwnerId,
        publisher: u64,
        endpoint: &str,
        incarnation: &str,
        rank: u32,
    ) -> bool {
        self.source_id.parse::<CacheOwnerId>().ok() == Some(owner)
            && self.source_incarnation.parse::<u64>() == Ok(publisher)
            && self.endpoint == endpoint
            && self.incarnation == incarnation
            && self.rank == rank
    }
}

#[derive(Clone, PartialEq)]
struct Descriptor {
    block: KvCacheStoredBlockData,
    parent: Option<BlockHash>,
    alias: Option<BlockIdMapping>,
}

/// One source, rank and attention group. Source provenance is fenced before
/// accepting events or selecting the corresponding confirmed-copy rows.
#[derive(Default)]
pub(crate) struct GuardJoin {
    metadata: HashMap<BlockHash, Option<Descriptor>>,
    published: HashMap<BlockHash, (ConfirmedCopy, Descriptor)>,
}

impl GuardJoin {
    pub fn observe(&mut self, event: &RouterEvent) -> Result<()> {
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
                .entry(alias.map_or(block.block_hash, |alias| alias.native))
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
        copies: Vec<ConfirmedCopy>,
    ) -> Vec<RouterEvent> {
        let mut candidates = HashMap::new();
        let mut native_ids = HashSet::new();
        let mut ambiguous = HashSet::new();
        for copy in copies {
            if !native_ids.insert(copy.native_id) {
                if let Some(Some(row)) = self.metadata.get(&copy.native_id) {
                    ambiguous.insert(row.block.block_hash);
                }
                continue;
            }
            // Group zero follows the engine hash. vLLM emits its low 64 bits.
            if copy.key.len() < 24
                || copy.key.len() % 2 != 0
                || !copy.key.bytes().all(|byte| byte.is_ascii_hexdigit())
                || !copy.key.ends_with("00000000")
                || u64::from_str_radix(&copy.key[copy.key.len() - 24..copy.key.len() - 8], 16)
                    != Ok(copy.native_id.0)
            {
                continue;
            }
            if let Some(Some(row)) = self.metadata.get(&copy.native_id)
                && candidates
                    .insert(row.block.block_hash, (copy, row.clone()))
                    .is_some()
            {
                ambiguous.insert(row.block.block_hash);
            }
        }
        let mut children = HashMap::<_, Vec<_>>::new();
        for (hash, (_, row)) in &candidates {
            if !ambiguous.contains(hash) {
                children.entry(row.parent).or_default().push(*hash);
            }
        }
        let mut ordered = children.remove(&None).unwrap_or_default();
        let mut next = HashMap::new();
        let mut stores = Vec::new();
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
        let mut index = 0;
        while let Some(&hash) = ordered.get(index) {
            index += 1;
            ordered.extend(children.remove(&Some(hash)).unwrap_or_default());
            let (copy, row) = candidates.remove(&hash).expect("child was present");
            let changed = self
                .published
                .get(&hash)
                .is_none_or(|prior| prior.0 != copy || prior.1 != row);
            if changed {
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
            next.insert(hash, (copy, row));
        }
        let mut removals = Vec::new();
        for (hash, prior) in &self.published {
            if next.get(hash) != Some(prior) {
                let mut event = make_event(KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![*hash],
                }));
                event.block_id_mapping = prior.1.alias.map(|alias| {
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
    fn joins_only_matching_copy_prefix() -> Result<()> {
        let owner: CacheOwnerId = format!("{0:032x}:{0:032x}/{0:016x}/{0:032x}", 1).parse()?;
        let copy = |id| ConfirmedCopy {
            native_id: BlockHash(id),
            key: format!("{id:016x}00000000"),
            generation: 1,
        };
        let source = CopySource {
            source_id: owner.to_string(),
            source_incarnation: "41".into(),
            endpoint: "tcp://worker:23280".into(),
            incarnation: "worker-live".into(),
            rank: 0,
            copies: vec![copy(1), copy(2)],
        };
        assert!(!source.matches_worker(owner, 41, "tcp://worker:23280", "worker-old", 0));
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
        join.observe(&RouterEvent::with_cache_owner(
            7,
            KvCacheEvent {
                event_id: 0,
                data: store,
                dp_rank: 0,
            },
            StorageTier::HostPinned,
            owner,
        ))?;
        assert!(join.update(owner, 0, vec![copy(2)]).is_empty());
        assert_eq!(join.update(owner, 0, source.copies).len(), 2);
        let removed = join.update(owner, 0, vec![copy(1)]);
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            removed[0].event.data,
            KvCacheEventData::Removed(_)
        ));
        Ok(())
    }
}
