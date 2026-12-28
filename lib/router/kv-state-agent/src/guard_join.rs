// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joins the block IDs a KVCR Guard holds with the metadata engines publish for them.
//!
//! A Guard knows only the native ID of each block it holds. Routing also needs the token hash and
//! the parent, which only the engines' Stored events carry.

use std::collections::HashMap;

use dynamo_kv_events::{
    event::{
        BlockIdMapping, BlockIdMappingUpdate, KvCacheEvent, KvCacheEventData, KvCacheRemoveData,
        KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
    },
    residency::{ResidencyDomain, StorageTier},
};
use dynamo_kv_hashing::ExternalSequenceBlockHash as BlockHash;
use dynamo_router_protocol::identity::{CacheOwnerId, StableDpSlotId};

use crate::guard_producer::RANK;

/// Rows a metadata generation holds before new blocks start the next one.
const GENERATION_ROWS: usize = 32_768;

/// The worker ID in the events of a Guard's cache owner. Engines' events carry their own.
const NO_WORKER: u64 = 0;

#[derive(Clone, PartialEq)]
struct Descriptor {
    block: KvCacheStoredBlockData,
    parent: Option<BlockHash>,
    alias: Option<BlockIdMapping>,
}

/// Metadata by native block ID. `None` marks an ID that engines described in conflicting ways; it
/// is never published.
type Generation = HashMap<BlockHash, Option<Descriptor>>;

/// How many blocks the Guard listed, how many of them are published, and how many no engine has
/// described. The rest have conflicting metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BlockCounts {
    pub(crate) listed: usize,
    pub(crate) published: usize,
    pub(crate) unknown: usize,
}

/// Turns a KVCR Guard's inventory into the events its standalone cache owner publishes.
///
/// Metadata lives in two generations. A row that is neither observed nor held by the Guard for a
/// whole generation is dropped. Rows of the blocks in the last [`update`](Self::update) are kept,
/// however many there are and however long ago it ran.
pub(crate) struct GuardJoin {
    slot: StableDpSlotId,
    /// The Guard's cache owner, in the pool of the first worker that stored a block.
    owner: Option<CacheOwnerId>,
    /// Whether a cache owner in another indexer domain was logged.
    logged_other_domain: bool,
    current: Generation,
    previous: Generation,
    /// The blocks the Guard listed last.
    held: Vec<BlockHash>,
    published: HashMap<BlockHash, Descriptor>,
}

impl GuardJoin {
    /// `slot` is the last part of the ID of the Guard's standalone cache owner.
    pub(crate) fn new(slot: StableDpSlotId) -> Self {
        Self {
            slot,
            owner: None,
            logged_other_domain: false,
            current: Generation::new(),
            previous: Generation::new(),
            held: Vec::new(),
            published: HashMap::new(),
        }
    }

    /// The Guard's standalone cache owner, or `None` before a worker stored a block.
    pub(crate) fn owner(&self) -> Option<CacheOwnerId> {
        self.owner
    }

    /// Record the metadata of blocks that another cache owner in the same indexer domain stored.
    pub(crate) fn observe(&mut self, event: &RouterEvent) {
        let Some(source) = event.state_source else {
            return;
        };
        if event.storage_tier != StorageTier::HostPinned
            || event.resolved_residency_domain() != Ok(ResidencyDomain::CacheOwner)
            || event.kv_cache_group.is_some()
        {
            return;
        }
        // Removed and Cleared describe the engine's copy, not the Guard's.
        let KvCacheEventData::Stored(store) = &event.event.data else {
            return;
        };
        let owner = match self.owner {
            Some(owner) => owner,
            None if event.worker_id == NO_WORKER => return,
            None => *self
                .owner
                .insert(CacheOwnerId::new(source.pool(), self.slot)),
        };
        if source.pool().indexer_domain() != owner.pool().indexer_domain() {
            if !std::mem::replace(&mut self.logged_other_domain, true) {
                tracing::warn!(
                    %source,
                    %owner,
                    "Ignoring KV events from another indexer domain than the KVCR Guard's"
                );
            }
            return;
        }
        if source == owner {
            return;
        }
        let mut parent = store.parent_hash;
        for block in &store.blocks {
            let block_parent = parent.replace(block.block_hash);
            let alias = match &event.block_id_mapping {
                Some(mapping) => {
                    let alias = mapping
                        .stored
                        .iter()
                        .find(|alias| alias.routing == block.block_hash);
                    if alias.is_none() {
                        continue;
                    }
                    alias.copied()
                }
                None => None,
            };
            let native_id = alias.map_or(block.block_hash, |alias| alias.native);
            let descriptor = Some(Descriptor {
                block: block.clone(),
                parent: block_parent,
                alias,
            });
            match self.promote(native_id) {
                Some(row) => {
                    if *row != descriptor {
                        *row = None;
                    }
                }
                None => {
                    if self.current.len() >= GENERATION_ROWS {
                        self.start_generation();
                    }
                    self.current.insert(native_id, descriptor);
                }
            }
        }
    }

    /// Return the events that bring the published inventory to `complete_native_ids`, the blocks
    /// the Guard holds in full. Removals come first.
    pub(crate) fn update(&mut self, complete_native_ids: &[BlockHash]) -> Vec<RouterEvent> {
        self.held = complete_native_ids.to_vec();
        let mut next = HashMap::new();
        for native_id in complete_native_ids {
            if let Some(Some(row)) = self.promote(*native_id) {
                next.entry(row.block.block_hash)
                    .or_insert_with(|| row.clone());
            }
        }
        let mut events = Vec::new();
        for (hash, row) in &self.published {
            if next.get(hash) != Some(row) {
                events.push(self.event(
                    KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![*hash],
                    }),
                    row.alias.map(|alias| BlockIdMappingUpdate {
                        stored: Vec::new(),
                        removed: vec![alias.native],
                    }),
                ));
            }
        }
        for (hash, row) in &next {
            if self.published.get(hash) != Some(row) {
                events.push(self.event(
                    KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: row.parent,
                        start_position: row.parent.is_none().then_some(0),
                        blocks: vec![row.block.clone()],
                    }),
                    row.alias.map(|alias| BlockIdMappingUpdate {
                        stored: vec![alias],
                        removed: Vec::new(),
                    }),
                ));
            }
        }
        self.published = next;
        events
    }

    /// Count the blocks of the last [`update`](Self::update), which left every row it found in the
    /// current generation.
    pub(crate) fn counts(&self) -> BlockCounts {
        let unknown = |id: &&BlockHash| !self.current.contains_key(id);
        BlockCounts {
            listed: self.held.len(),
            published: self.published.len(),
            unknown: self.held.iter().filter(unknown).count(),
        }
    }

    /// Forget what was published, because its cache owner is gone. The next
    /// [`update`](Self::update) returns the whole inventory.
    ///
    /// Metadata and conflicts stay: they describe the engines' blocks, not the Guard process.
    pub(crate) fn clear_published(&mut self) {
        self.published.clear();
    }

    /// Drop the previous generation, except the rows of held blocks. A forgotten conflict could
    /// be published again.
    fn start_generation(&mut self) {
        for native_id in &self.held {
            if let Some(row) = self.previous.remove(native_id) {
                self.current.insert(*native_id, row);
            }
        }
        self.previous = std::mem::take(&mut self.current);
    }

    /// Find a row, moving it to the current generation.
    fn promote(&mut self, native_id: BlockHash) -> Option<&mut Option<Descriptor>> {
        if let Some(row) = self.previous.remove(&native_id) {
            self.current.insert(native_id, row);
        }
        self.current.get_mut(&native_id)
    }

    pub(crate) fn event(
        &self,
        data: KvCacheEventData,
        mapping: Option<BlockIdMappingUpdate>,
    ) -> RouterEvent {
        // The cache owner assigns the event ID. No worker is involved.
        let event = KvCacheEvent {
            event_id: 0,
            data,
            dp_rank: RANK,
        };
        let owner = self.owner.expect("only observed blocks are published");
        let mut event =
            RouterEvent::with_cache_owner(NO_WORKER, event, StorageTier::HostPinned, owner);
        event.block_id_mapping = mapping.map(Box::new);
        event
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use dynamo_kv_hashing::LocalBlockHash;

    /// A cache owner in indexer domain `domain`.
    pub(crate) fn owner(domain: u8, slot: u8) -> CacheOwnerId {
        format!("{domain:032x}:{0:032x}/{0:016x}/{slot:032x}", 1)
            .parse()
            .unwrap()
    }

    fn join() -> GuardJoin {
        GuardJoin::new(owner(1, 2).slot())
    }

    /// `source` stores the blocks `ids` as one chain.
    pub(crate) fn store(
        source: CacheOwnerId,
        rank: u32,
        ids: impl IntoIterator<Item = u64>,
    ) -> RouterEvent {
        let blocks = ids
            .into_iter()
            .map(|id| KvCacheStoredBlockData {
                block_hash: BlockHash(id),
                tokens_hash: LocalBlockHash(id),
                mm_extra_info: None,
            })
            .collect();
        let event = KvCacheEvent {
            event_id: 0,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: Some(0),
                blocks,
            }),
            dp_rank: rank,
        };
        RouterEvent::with_cache_owner(7, event, StorageTier::HostPinned, source)
    }

    /// Stores block `id` with other tokens than [`store`] gives it.
    fn conflicting_store(id: u64) -> RouterEvent {
        let mut event = store(owner(1, 3), 0, [id]);
        let KvCacheEventData::Stored(data) = &mut event.event.data else {
            unreachable!();
        };
        data.blocks[0].tokens_hash = LocalBlockHash(id + 1);
        event
    }

    /// Observe enough new blocks to drop every row that is not held, without an update.
    fn age(join: &mut GuardJoin) {
        let first = GENERATION_ROWS as u64;
        join.observe(&store(owner(1, 1), 0, first..=3 * first));
    }

    #[test]
    fn publishes_held_blocks_described_by_compatible_owners() {
        let mut join = join();
        let held = [BlockHash(1), BlockHash(2)];
        // The list comes first. Another Guard's cache owner does not decide the indexer domain.
        assert!(join.update(&held).is_empty());
        let mut other_guard = store(owner(9, 3), 0, [1]);
        other_guard.worker_id = NO_WORKER;
        join.observe(&other_guard);
        assert_eq!(join.owner(), None);
        // The first worker does.
        join.observe(&store(owner(1, 1), 0, [3]));
        assert_eq!(join.owner(), Some(owner(1, 2)));
        join.observe(&store(owner(9, 1), 0, [1]));
        join.observe(&store(owner(1, 2), 0, [2]));
        assert!(join.update(&held).is_empty());

        join.observe(&store(owner(1, 1), 1, [1]));
        join.observe(&store(owner(1, 3), 2, [2]));
        let stored = join.update(&held);
        assert_eq!(stored.len(), 2);
        assert!(stored.iter().all(|event| event.event.dp_rank == 0));
        assert!(join.update(&held).is_empty());

        let removed = join.update(&held[..1]);
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            &removed[0].event.data,
            KvCacheEventData::Removed(data) if data.block_hashes == held[1..]
        ));

        // The next cache owner gets the whole inventory again.
        join.clear_published();
        assert_eq!(join.update(&held).len(), 2);
    }

    #[test]
    fn conflicting_metadata_withdraws_the_block() {
        let mut join = join();
        let held = [BlockHash(1)];
        join.observe(&store(owner(1, 1), 0, [1]));
        assert_eq!(join.update(&held).len(), 1);

        join.observe(&conflicting_store(1));
        let withdrawn = join.update(&held);
        let counts = BlockCounts {
            listed: 1,
            published: 0,
            unknown: 0,
        };
        assert_eq!(join.counts(), counts);
        assert_eq!(withdrawn.len(), 1);
        assert!(matches!(
            &withdrawn[0].event.data,
            KvCacheEventData::Removed(data) if data.block_hashes == held
        ));
        join.observe(&store(owner(1, 1), 0, [1]));
        assert!(join.update(&held).is_empty());
    }

    #[test]
    fn unused_row_ages_out_while_a_held_row_stays() {
        let mut join = join();
        let (held, unused) = (BlockHash(1), BlockHash(2));
        join.observe(&store(owner(1, 1), 0, [1]));
        join.observe(&store(owner(1, 1), 0, [2]));
        assert_eq!(join.update(&[held]).len(), 1);
        age(&mut join);
        // The held block is still published, and the unused one can no longer be.
        assert!(join.update(&[held, unused]).is_empty());
    }

    #[test]
    fn conflict_on_a_held_block_never_ages_out() {
        let mut join = join();
        let held = [BlockHash(1)];
        join.observe(&store(owner(1, 1), 0, [1]));
        join.observe(&conflicting_store(1));
        assert!(join.update(&held).is_empty());
        age(&mut join);
        join.observe(&store(owner(1, 1), 0, [1]));
        assert!(join.update(&held).is_empty());
    }

    #[test]
    fn held_rows_outlive_the_published_cache_owner() {
        let mut join = join();
        let (conflicting, clean) = (BlockHash(1), BlockHash(2));
        join.observe(&store(owner(1, 1), 0, [1]));
        join.observe(&conflicting_store(1));
        join.observe(&store(owner(1, 1), 0, [2]));
        assert_eq!(join.update(&[conflicting, clean]).len(), 1);

        // The Guard is silent while the engines keep storing blocks.
        join.clear_published();
        age(&mut join);
        join.observe(&store(owner(1, 1), 0, [1]));
        let stored = join.update(&[conflicting, clean]);
        assert_eq!(stored.len(), 1);
        assert!(matches!(
            &stored[0].event.data,
            KvCacheEventData::Stored(data) if data.blocks[0].block_hash == clean
        ));
    }
}
