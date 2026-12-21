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
    use dynamo_kv_events::zmq_wire::{RawKvEvent, ZmqEventNormalizer};
    use dynamo_router_protocol::worker::WorkerWithDpRank;

    const R24_IDS: [u64; 4] = [
        8498126366148878364,
        320462051779686362,
        6673584948444819451,
        10944118617442981928,
    ];

    fn r24_copy_rows() -> Vec<ConfirmedCopy> {
        // Physical keys recovered from the r24 Guard inventory. The copy
        // generation in this fixture is synthetic.
        let keys = [
            "6d97c0fda36695e95e74f274a8fcc05709a075033f2e751575ef68e7aeaf601c00000000",
            "e59d7cbab0cc256c4018724ed7e719250e933708b43058c904728289c8522fda00000000",
            "a1ccbe8add805e55087c0d09e7bfac7db6f69b97ed8eed035c9d562706726ffb00000000",
            "a02abfb7e23e4324bbed2ca75b86f26b7a21d39e2730bdcb97e151e5ec6d982800000000",
        ];
        R24_IDS
            .into_iter()
            .zip(keys)
            .map(|(id, key)| ConfirmedCopy {
                native_id: BlockHash(id),
                key: key.into(),
                generation: 1,
            })
            .collect()
    }

    #[test]
    fn joins_r24_worker_chain_and_withdraws_orphans() -> Result<()> {
        use dynamo_router_protocol::identity::{
            CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId, RoutingScopeId,
            StableDpSlotId,
        };
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let mut join = GuardJoin::default();
        let source = CopySource {
            source_id: owner.to_string(),
            source_incarnation: "41".into(),
            endpoint: "tcp://worker:23280".into(),
            incarnation: "worker-live".into(),
            rank: 0,
            copies: r24_copy_rows(),
        };
        assert!(!source.matches_worker(owner, 42, "tcp://worker:23280", "worker-live", 0));
        assert!(!source.matches_worker(owner, 41, "tcp://worker:23280", "worker-old", 0));
        assert!(source.matches_worker(owner, 41, "tcp://worker:23280", "worker-live", 0));
        let mut normalizer = ZmqEventNormalizer::new(64);
        for (index, id) in R24_IDS.into_iter().enumerate() {
            let start = 1000 + index * 64;
            let raw: RawKvEvent = serde_json::from_value(serde_json::json!({
                "type": "BlockStored", "block_hashes": [id],
                "parent_block_hash": index.checked_sub(1).map(|parent| R24_IDS[parent]),
                "token_ids": (start..start + 64).collect::<Vec<_>>(),
                "block_size": 64, "medium": "CPU", "group_idx": 0,
                "kv_cache_spec_kind": "full_attention", "ownership": "kvcr",
            }))?;
            let normalized = normalizer
                .normalize(raw, index as u64, WorkerWithDpRank::new(7, 0))
                .expect("r24 row is supported");
            join.observe(&RouterEvent::with_cache_owner(
                7,
                normalized.event,
                StorageTier::HostPinned,
                owner,
            ))?;
        }
        let events = join.update(owner, 0, r24_copy_rows().into_iter().skip(1).collect());
        assert!(events.is_empty(), "the root copy is required");
        let events = join.update(owner, 0, source.copies);
        assert_eq!(
            events
                .iter()
                .map(|event| match &event.event.data {
                    KvCacheEventData::Stored(store) => store.blocks[0].block_hash.0,
                    _ => panic!("expected a store"),
                })
                .collect::<Vec<_>>(),
            R24_IDS
        );
        let mut incomplete = r24_copy_rows();
        incomplete.remove(1);
        let events = join.update(owner, 0, incomplete);
        assert_eq!(events.len(), 3);
        assert!(
            events
                .iter()
                .all(|event| matches!(event.event.data, KvCacheEventData::Removed(_)))
        );
        Ok(())
    }
}
