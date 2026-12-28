// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Makes each KVCR Guard an owner of the blocks it holds, so that hints can name it as a source.
//!
//! A Guard binds a ZMQ XPUB socket. When a router subscribes, it sends the IDs of all blocks it
//! can serve, and from then on what changes. A message without a change is its sign of life. The
//! rest of a block's index entry comes from a worker that stores the block. Discovery tells which
//! Guards there are.

use std::{
    collections::{HashMap, HashSet},
    sync::LazyLock,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::{
    event::{KvCacheEvent, KvCacheEventData, KvCacheRemoveData, RouterEvent},
    residency::StorageTier,
};
use dynamo_kv_hashing::ExternalSequenceBlockHash as BlockHash;
use dynamo_kv_indexer::host::RouterHintSourceMetadata;
use dynamo_router_protocol::{
    identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    },
    worker_type::WorkerType,
};
use dynamo_runtime::{
    discovery::{
        DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryStream,
        EventSourceInstanceId,
    },
    transports::zmq::ipv6_option_for,
};
use futures::StreamExt;
use serde::Deserialize;
use tokio::time::{Instant, sleep, timeout_at};
use tokio_util::task::AbortOnDropHandle;

use super::state_agent::{SharedFence, clear_cache_owner};
use crate::{indexer::Indexer, membership::kv_state_agent::KvcrGuardAdvertisement};

/// Time without a message after which the Guard is no longer hinted.
const MAX_SILENCE: Duration = Duration::from_secs(3);

/// Largest message accepted from the Guard: a full list of about 1.8 million blocks.
const MAX_MESSAGE_BYTES: i64 = 16 << 20;

/// Most blocks looked up in the index at a time, so that events get their turn.
/// Not derived from a measurement.
const MAX_LOOKUP: usize = 1 << 16;

/// Pause after a failed connection or subscription.
const RETRY_DELAY: Duration = Duration::from_secs(1);

/// Never dropped: that would block a runtime thread until a running DNS lookup ends.
static CONTEXT: LazyLock<tmq::Context> = LazyLock::new(tmq::Context::new);

/// One message of the Guard: either the full list, or what changed. A block has the ID that its
/// engine gives it in KV events.
#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
struct GuardMessage {
    guard_endpoint: String,
    guard_incarnation: String,
    complete_native_ids: Option<HashSet<BlockHash>>,
    added_native_ids: Vec<BlockHash>,
    removed_native_ids: Vec<BlockHash>,
}

/// Read a message: a MessagePack map in a single frame.
fn read(message: &tmq::Multipart) -> Result<GuardMessage> {
    ensure!(message.len() == 1, "{} frames", message.len());
    let message: GuardMessage = rmp_serde::from_slice(&message[0])?;
    ensure!(!message.guard_endpoint.is_empty(), "no Guard address");
    Ok(message)
}

/// The Guard as a cache owner. No other kind of owner has this pool.
fn owner_id(publisher_id: u64) -> CacheOwnerId {
    let source = IdentitySource::Explicit;
    let domain = IndexerDomainId::new(
        CacheSemanticsId::new([0; 16], source),
        RoutingScopeId::new([0; 16], source),
    );
    CacheOwnerId::new(
        PoolId::new(domain, ClusterId::new(0)),
        StableDpSlotId::new(u128::from(publisher_id).to_be_bytes(), source),
    )
}

/// The Guards that this router follows, until this is dropped.
pub(super) struct Guards {
    worker_type: WorkerType,
    indexer: Indexer,
    fence: SharedFence,
    max_silence: Duration,
    followed: HashMap<CacheOwnerId, AbortOnDropHandle<()>>,
}

impl Guards {
    pub(super) fn new(worker_type: WorkerType, indexer: Indexer, fence: SharedFence) -> Self {
        Self {
            worker_type,
            indexer,
            fence,
            max_silence: MAX_SILENCE,
            followed: HashMap::new(),
        }
    }

    /// Follow each Guard for as long as it has a record.
    pub(super) async fn follow_records(mut self, mut records: DiscoveryStream) {
        while let Some(event) = records.next().await {
            let (publisher_id, address) = match event {
                Ok(DiscoveryEvent::Added(DiscoveryInstance::EventSource {
                    publisher_id,
                    metadata,
                    ..
                })) => match serde_json::from_value::<KvcrGuardAdvertisement>(metadata) {
                    Ok(record) => (publisher_id, Some(record.feed_address)),
                    Err(error) => {
                        tracing::warn!(%error, publisher_id, "Ignoring an invalid KVCR Guard record");
                        continue;
                    }
                },
                Ok(DiscoveryEvent::Removed(DiscoveryInstanceId::EventSource(
                    EventSourceInstanceId { publisher_id, .. },
                ))) => (publisher_id, None),
                Ok(_) => continue,
                Err(error) => {
                    tracing::warn!(%error, "Ignoring a KVCR Guard discovery error");
                    continue;
                }
            };
            self.set(owner_id(publisher_id), address).await;
        }
        // The Guards found so far are still of use: one that is gone falls silent.
        tracing::error!("KVCR Guard discovery watch ended; the router will find no other Guard");
        std::future::pending().await
    }

    /// Follow the Guard `owner` at `address`, or no longer follow it if that is `None`. Either way
    /// its earlier blocks go, and those of the other Guards stay.
    async fn set(&mut self, owner: CacheOwnerId, address: Option<String>) {
        if let Some(follow) = self.followed.remove(&owner) {
            // It must have ended, or it could still add blocks after they are cleared.
            follow.abort();
            let _ = follow.await;
            let mut fence = self.fence.lock().await;
            fence.set_guard(&self.indexer, owner, None);
            drop(fence);
            if let Err(error) = clear_cache_owner(&self.indexer, owner, 0).await {
                tracing::warn!(%owner, %error, "Cannot remove the blocks of a KVCR Guard");
            }
        }
        if let Some(address) = address {
            let (indexer, fence) = (self.indexer.clone(), self.fence.clone());
            let guard = Guard::new(owner, address, self.worker_type, indexer, fence);
            let follow = tokio::spawn(guard.follow(self.max_silence));
            self.followed.insert(owner, AbortOnDropHandle::new(follow));
        }
    }
}

/// What this router knows of one Guard.
struct Guard {
    address: String,
    owner: CacheOwnerId,
    /// The type of this router's workers: a source serves targets of its own type.
    worker_type: WorkerType,
    indexer: Indexer,
    fence: SharedFence,
    incarnation: String,
    /// The Guard's blocks in the index.
    held: HashSet<BlockHash>,
    /// The Guard's other blocks: no worker that the index knows holds them.
    unresolved: HashSet<BlockHash>,
    /// Those not yet looked up again in this round. Some may be resolved or removed by now.
    to_retry: Vec<BlockHash>,
}

impl Guard {
    fn new(
        owner: CacheOwnerId,
        address: String,
        worker_type: WorkerType,
        indexer: Indexer,
        fence: SharedFence,
    ) -> Self {
        Self {
            address,
            owner,
            worker_type,
            indexer,
            fence,
            incarnation: String::new(),
            held: HashSet::new(),
            unresolved: HashSet::new(),
            to_retry: Vec::new(),
        }
    }

    /// Keep the Guard's blocks in the index, and hint the Guard while it is heard.
    async fn follow(mut self, max_silence: Duration) {
        loop {
            // A new subscription asks for the full list, which makes up for a lost message. It is
            // also needed after a silence: a SUB socket sends nothing, so it does not notice that
            // its peer's host is gone, and would not hear a Guard that comes back there.
            let result = self.follow_until_silent(max_silence).await;
            // The Guard may still hold its blocks: the next message tells.
            let mut fence = self.fence.lock().await;
            fence.set_guard(&self.indexer, self.owner, None);
            drop(fence);
            if let Err(error) = result {
                tracing::warn!(
                    error = %format!("{error:#}"),
                    address = self.address,
                    "Cannot follow the KVCR Guard; retrying"
                );
                sleep(RETRY_DELAY).await;
            }
        }
    }

    async fn follow_until_silent(&mut self, max_silence: Duration) -> Result<()> {
        let mut socket = tmq::subscribe(&CONTEXT)
            .set_linger(0)
            .set_ipv6(ipv6_option_for(&self.address)?)
            .set_maxmsgsize(MAX_MESSAGE_BYTES)
            .connect(&self.address)?
            .subscribe(b"")?;
        let mut expiry = Instant::now() + max_silence;
        while let Ok(message) = timeout_at(expiry, socket.next()).await {
            let message = message.context("the socket closed")??;
            // A message that was already waiting is returned even after the expiry.
            if Instant::now() >= expiry {
                break;
            }
            self.apply(read(&message).context("unreadable message")?)
                .await?;
            expiry = Instant::now() + max_silence;
        }
        Ok(())
    }

    async fn apply(&mut self, message: GuardMessage) -> Result<()> {
        if self.incarnation != message.guard_incarnation {
            self.incarnation = message.guard_incarnation;
            self.unresolved.clear();
            self.to_retry.clear();
            self.remove(self.held.iter().copied().collect()).await?;
        }
        let mut removed = message.removed_native_ids;
        let mut unknown = message.added_native_ids;
        if let Some(complete) = message.complete_native_ids {
            removed = self.held.difference(&complete).copied().collect();
            self.unresolved = complete;
            self.unresolved.retain(|id| !self.held.contains(id));
            unknown = self.unresolved.iter().copied().collect();
            self.to_retry.clear();
        } else if removed.is_empty() && unknown.is_empty() {
            // A sign of life: look again for what workers have stored meanwhile. Not on every
            // change, because a full Guard sends those all the time.
            unknown = self.next_retries();
        }
        self.remove(removed).await?;
        unknown.retain(|id| !self.held.contains(id));
        self.unresolved.extend(&unknown);
        for ids in unknown.chunks(MAX_LOOKUP) {
            for store in self.indexer.find_host_blocks(ids.to_vec()).await? {
                let id = store.blocks[0].block_hash;
                if self.unresolved.remove(&id) {
                    self.held.insert(id);
                    self.index(KvCacheEventData::Stored(store)).await?;
                }
            }
        }
        tracing::debug!(
            resolved = self.held.len(),
            unresolved = self.unresolved.len(),
            "Blocks of the KVCR Guard"
        );
        let hint_source = RouterHintSourceMetadata {
            source_control_endpoint: message.guard_endpoint,
            worker_type: self.worker_type.to_string(),
            topology_domains: Default::default(),
        };
        let mut fence = self.fence.lock().await;
        fence.set_guard(&self.indexer, self.owner, Some(hint_source));
        Ok(())
    }

    /// The unresolved blocks to look up again now. All get their turn before any gets another.
    fn next_retries(&mut self) -> Vec<BlockHash> {
        if self.to_retry.is_empty() {
            self.to_retry.extend(&self.unresolved);
        }
        let rest = self.to_retry.len().saturating_sub(MAX_LOOKUP);
        let mut ids = self.to_retry.split_off(rest);
        ids.retain(|id| self.unresolved.contains(id));
        ids
    }

    async fn remove(&mut self, mut block_hashes: Vec<BlockHash>) -> Result<()> {
        block_hashes.retain(|id| !self.unresolved.remove(id) && self.held.remove(id));
        if block_hashes.is_empty() {
            return Ok(());
        }
        self.index(KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes,
        }))
        .await
    }

    /// Change what the index says the Guard holds.
    async fn index(&self, data: KvCacheEventData) -> Result<()> {
        let event = KvCacheEvent {
            event_id: 0,
            data,
            dp_rank: 0,
        };
        let event = RouterEvent::with_cache_owner(0, event, StorageTier::HostPinned, self.owner);
        Ok(self.indexer.try_apply_event(event).await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::membership::kv_state_agent::KVCR_GUARD_TOPIC_V1;
    use dynamo_kv_events::event::{KvCacheStoreData, KvCacheStoredBlockData};
    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_kv_indexer::{
        KvTransferCandidateSource, LowerTierQueryOptions,
        host::{KvIndexer, KvIndexerMetrics, LowerTierIndexers},
    };
    use dynamo_runtime::{
        discovery::{
            Discovery, DiscoveryQuery, DiscoverySpec, EventScope, EventSourceQuery, MockDiscovery,
            SharedMockRegistry,
        },
        transports::zmq::sockets::{SharedPubSocket, bind_pub_socket, send_multipart},
    };
    use std::{
        collections::BTreeMap,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };
    use tmq::AsZmqSocket;
    use tokio::time::timeout;

    /// A short stand-in for `MAX_SILENCE`. The test Guards send much more often.
    const SILENCE: Duration = Duration::from_millis(400);
    const SEND_INTERVAL: Duration = Duration::from_millis(20);
    const DEADLINE: Duration = Duration::from_secs(10);

    /// A list as the Guard writes it, with the largest and the smallest ID.
    const ENCODED_LIST: &[u8] = b"\x83\xaeguard_endpoint\xb0tcp://guard:9000\
        \xb1guard_incarnation\xa11\xb3complete_native_ids\
        \x92\xcf\xff\xff\xff\xff\xff\xff\xff\xff\x00";

    fn ids<T: FromIterator<BlockHash>>(ids: &[u64]) -> T {
        ids.iter().copied().map(BlockHash).collect()
    }

    fn complete(address: &str, incarnation: &str, listed: &[u64]) -> GuardMessage {
        GuardMessage {
            guard_endpoint: address.into(),
            guard_incarnation: incarnation.into(),
            complete_native_ids: Some(ids(listed)),
            ..Default::default()
        }
    }

    fn change(added: &[u64], removed: &[u64]) -> GuardMessage {
        GuardMessage {
            guard_endpoint: "a".into(),
            guard_incarnation: "1".into(),
            complete_native_ids: None,
            added_native_ids: ids(added),
            removed_native_ids: ids(removed),
        }
    }

    fn encode(message: serde_json::Value) -> Vec<u8> {
        rmp_serde::to_vec(&message).unwrap()
    }

    fn encoded_list(incarnation: &str, listed: &[u64]) -> Vec<u8> {
        encode(serde_json::json!({
            "guard_endpoint": "a", "guard_incarnation": incarnation, "complete_native_ids": listed,
        }))
    }

    fn encoded_change(incarnation: &str, added: &[u64], removed: &[u64]) -> Vec<u8> {
        encode(serde_json::json!({
            "guard_endpoint": "a", "guard_incarnation": incarnation,
            "added_native_ids": added, "removed_native_ids": removed,
        }))
    }

    #[test]
    fn reads_both_kinds_of_message() -> Result<()> {
        let read = |message: &[u8]| read(&vec![message].into());
        assert_eq!(
            read(ENCODED_LIST)?,
            complete("tcp://guard:9000", "1", &[u64::MAX, 0])
        );
        assert_eq!(read(&encoded_change("1", &[1], &[2]))?, change(&[1], &[2]));
        assert!(read(b"not a message").is_err());
        Ok(())
    }

    /// The index of a router for prefill workers.
    struct Router {
        indexer: Indexer,
        fence: SharedFence,
    }

    impl Router {
        fn new() -> Self {
            let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
            let indexer = Indexer::Single {
                primary: KvIndexer::new(Default::default(), 4, metrics),
                // Several lanes, so that the Guard and the workers need not share one.
                lower_tier: LowerTierIndexers::new(4, 4),
                approx: None,
                primary_records_routing_decisions: false,
                session_updates: None,
            };
            let fence = SharedFence::default();
            Self { indexer, fence }
        }

        /// The only Guard.
        fn guard(&self, address: &str) -> Guard {
            let (indexer, fence) = (self.indexer.clone(), self.fence.clone());
            Guard::new(
                owner_id(1),
                address.into(),
                WorkerType::Prefill,
                indexer,
                fence,
            )
        }

        fn guards(&self, max_silence: Duration) -> Guards {
            let (indexer, fence) = (self.indexer.clone(), self.fence.clone());
            Guards {
                max_silence,
                ..Guards::new(WorkerType::Prefill, indexer, fence)
            }
        }

        async fn apply(&self, worker: &str, data: KvCacheEventData) -> Result<()> {
            let event = KvCacheEvent {
                event_id: 1,
                data,
                dp_rank: 0,
            };
            let worker = owner_id(worker.as_bytes()[0].into());
            let event = RouterEvent::with_cache_owner(7, event, StorageTier::HostPinned, worker);
            Ok(self.indexer.try_apply_event(event).await?)
        }

        async fn store(&self, worker: &str, parent: Option<u64>, blocks: &[u64]) -> Result<()> {
            let blocks = blocks.iter().map(|id| KvCacheStoredBlockData {
                block_hash: BlockHash(*id),
                tokens_hash: LocalBlockHash(id + 10),
                mm_extra_info: None,
            });
            let data = KvCacheStoreData {
                parent_hash: parent.map(BlockHash),
                start_position: None,
                blocks: blocks.collect(),
            };
            self.apply(worker, KvCacheEventData::Stored(data)).await
        }

        async fn clear(&self, worker: &str) -> Result<()> {
            self.apply(worker, KvCacheEventData::Cleared).await
        }

        /// The address of each Guard that can be hinted, and how many of its blocks a request for
        /// blocks 1, 2 and 3 can use.
        async fn offers(&self) -> BTreeMap<String, usize> {
            let Indexer::Single { lower_tier, .. } = &self.indexer else {
                unreachable!()
            };
            for tier in lower_tier.all() {
                tier.flush().await;
            }
            let request = [11, 12, 13].map(LocalBlockHash).to_vec();
            let options = LowerTierQueryOptions {
                retain_kv_transfer_chain: true,
            };
            let matches = self
                .indexer
                .find_tiered_matches_with_options(request, options);
            let Some(candidates) = matches.await.unwrap().into_kv_transfer_candidates() else {
                return BTreeMap::new();
            };
            let snapshot = candidates.routing_snapshot.unwrap();
            let offers = candidates.owner_prefix_blocks.iter();
            offers
                .filter_map(|(source, blocks)| {
                    let KvTransferCandidateSource::CacheOwner(owner) = source else {
                        return None;
                    };
                    let source = &snapshot.router_hint_source(*owner)?.metadata;
                    assert_eq!(source.worker_type, "prefill");
                    Some((source.source_control_endpoint.clone(), *blocks))
                })
                .collect()
        }

        /// The same for the only Guard.
        async fn offer(&self) -> Option<(String, usize)> {
            let mut offers = self.offers().await;
            assert!(offers.len() <= 1, "{offers:?}");
            offers.pop_first()
        }

        async fn wait_for_offers(&self, expected: &[(&str, usize)]) -> Result<()> {
            let expected = expected
                .iter()
                .map(|(guard, blocks)| (guard.to_string(), *blocks));
            let expected: BTreeMap<_, _> = expected.collect();
            timeout(DEADLINE, async {
                while self.offers().await != expected {
                    sleep(SEND_INTERVAL).await;
                }
            })
            .await
            .with_context(|| format!("the Guards must offer {expected:?}"))
        }

        async fn wait_for_offer(&self, blocks: Option<usize>) -> Result<()> {
            timeout(DEADLINE, async {
                while self.offer().await.map(|(_, blocks)| blocks) != blocks {
                    sleep(SEND_INTERVAL).await;
                }
            })
            .await
            .with_context(|| format!("the Guard must offer {blocks:?} blocks"))
        }

        async fn assert_offer(&self, address: &str, blocks: usize) {
            assert_eq!(self.offer().await, Some((address.into(), blocks)));
        }
    }

    #[tokio::test]
    async fn a_guard_owns_the_listed_blocks_that_a_worker_stored() -> Result<()> {
        let router = Router::new();
        let mut guard = router.guard("guard");
        // Two workers share a block, and none has stored the third one yet.
        router.store("x", None, &[1, 2]).await?;
        router.store("y", None, &[1]).await?;
        guard.apply(complete("a", "1", &[1, 2, 3])).await?;
        router.assert_offer("a", 2).await;
        router.store("y", Some(2), &[3]).await?;
        guard.apply(change(&[], &[])).await?;
        router.assert_offer("a", 3).await;

        // The Guard's blocks outlive those of the workers, and the loss of the discovery watches.
        router.clear("x").await?;
        router.clear("y").await?;
        router.fence.lock().await.withdraw_all(&router.indexer);
        router.assert_offer("a", 3).await;

        // The list for another router changes nothing here, and a shorter one drops the rest.
        guard.apply(complete("a", "1", &[1, 2, 3])).await?;
        router.assert_offer("a", 3).await;
        guard.apply(complete("a", "1", &[1, 2])).await?;
        router.assert_offer("a", 2).await;
        guard.apply(change(&[], &[2])).await?;
        router.assert_offer("a", 1).await;

        // Nobody can describe the block any more. It waits for a worker, unless the Guard drops it.
        guard.apply(change(&[2, 3], &[])).await?;
        router.assert_offer("a", 1).await;
        guard.apply(change(&[], &[3])).await?;
        router.store("x", Some(1), &[2, 3]).await?;
        guard.apply(change(&[], &[])).await?;
        router.assert_offer("a", 2).await;
        router.clear("x").await?;

        // A restarted Guard holds nothing until it says so.
        guard.apply(complete("b", "2", &[])).await?;
        assert_eq!(router.offer().await, None);
        guard.apply(complete("b", "2", &[1, 2])).await?;
        assert_eq!(router.offer().await, None);
        router.store("x", None, &[1]).await?;
        guard.apply(complete("b", "2", &[1, 2])).await?;
        router.assert_offer("b", 1).await;
        Ok(())
    }

    #[tokio::test]
    async fn signs_of_life_retry_the_unresolved_blocks_in_turn() -> Result<()> {
        let router = Router::new();
        let mut guard = router.guard("guard");
        let listed: Vec<u64> = (0..=2 * MAX_LOOKUP as u64).collect();
        guard.apply(complete("a", "1", &listed)).await?;
        router.store("x", None, &[1, 2, 3]).await?;

        // A change does not retry the others.
        guard.apply(change(&[], &[0])).await?;
        assert_eq!(router.offer().await, None);

        // Two signs of life cover the rest, half of it each.
        guard.apply(change(&[], &[])).await?;
        assert_eq!(guard.to_retry.len(), MAX_LOOKUP);
        guard.apply(change(&[], &[])).await?;
        router.assert_offer("a", 3).await;

        // A restarted Guard does not wait for the round of the last one.
        guard.apply(change(&[], &[])).await?;
        router.clear("x").await?;
        let restarted = |added: &[u64]| GuardMessage {
            guard_incarnation: "2".into(),
            ..change(added, &[])
        };
        guard.apply(restarted(&[1])).await?;
        router.store("x", None, &[1]).await?;
        guard.apply(restarted(&[])).await?;
        router.assert_offer("a", 1).await;
        Ok(())
    }

    /// A Guard's socket, on a port that ZMQ picks, and its address.
    async fn bind_guard() -> Result<(SharedPubSocket, String)> {
        let guard = bind_pub_socket("tcp://127.0.0.1:*").await?;
        let address = guard.lock().await.get_socket().get_last_endpoint()?;
        Ok((guard, address.expect("a TCP endpoint is text")))
    }

    #[tokio::test]
    async fn a_silent_guard_is_hidden_until_its_next_message() -> Result<()> {
        let router = Router::new();
        let (guard, address) = bind_guard().await?;
        let follow = router.guard(&address).follow(SILENCE);
        let _following = AbortOnDropHandle::new(tokio::spawn(follow));
        router.store("x", None, &[1, 2]).await?;
        // The Guard's blocks are kept, although no worker holds them when it is heard again.
        for message in [encoded_list("1", &[1, 2]), encoded_change("1", &[], &[])] {
            timeout(DEADLINE, async {
                while router.offer().await.is_none() {
                    send_multipart(&guard, vec![message.clone()]).await?;
                    sleep(SEND_INTERVAL).await;
                }
                anyhow::Ok(())
            })
            .await??;
            router.assert_offer("a", 2).await;
            router.clear("x").await?;

            let heard = Instant::now();
            router.wait_for_offer(None).await?;
            let silent = heard.elapsed();
            assert!(silent > SILENCE / 2 && silent < SILENCE * 5, "{silent:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_message_that_waited_past_the_expiry_is_not_fresh() -> Result<()> {
        let router = Router::new();
        let (guard, address) = bind_guard().await?;
        router.store("x", None, &[1]).await?;
        let mut follow = std::pin::pin!(router.guard(&address).follow(SILENCE));
        timeout(DEADLINE, async {
            while router.offer().await.is_none() {
                send_multipart(&guard, vec![encoded_list("1", &[1])]).await?;
                let _ = timeout(SEND_INTERVAL, &mut follow).await;
            }
            anyhow::Ok(())
        })
        .await??;

        // The router is stalled while the Guard sends one more message and dies.
        send_multipart(&guard, vec![encoded_list("1", &[1])]).await?;
        sleep(SILENCE * 2).await;
        let _ = timeout(SEND_INTERVAL, &mut follow).await;
        assert_eq!(router.offer().await, None);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn an_unusable_address_is_retried_after_a_pause() {
        // A retry without a pause would never let the clock advance.
        let retries = Router::new().guard("tcp://::1:5555").follow(MAX_SILENCE);
        assert!(timeout(RETRY_DELAY * 60, retries).await.is_err());
    }

    /// A Guard that hears subscriptions, as `[1]`, and lost subscribers, as `[0]`.
    fn bind_listening_guard(address: &str) -> Result<zmq::Socket> {
        let guard = zmq::Context::new().socket(zmq::XPUB)?;
        guard.set_rcvtimeo(DEADLINE.as_millis() as i32)?;
        guard.bind(address)?;
        Ok(guard)
    }

    /// A Guard sends its full list when a router subscribes, so its next process at the same
    /// address must hear of the router too, even before the router has noticed the silence.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_restarted_guard_replaces_the_blocks_of_the_last_one() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let address = format!("ipc://{}", directory.path().join("guard").display());
        let router = Router::new();
        let follow = router.guard(&address).follow(DEADLINE * 100);
        let _following = AbortOnDropHandle::new(tokio::spawn(follow));
        router.store("x", None, &[1, 2, 3]).await?;
        // The list exceeds 1 MiB, so the change arrives while the router is busy with it.
        let others: Vec<u64> = (0..120_000).map(|block| u64::MAX - block).collect();
        for (incarnation, listed, added, removed, offered) in [
            ("1", &[1, 2][..], &[3][..], &[][..], 3),
            ("2", &[1, 2, 3], &[], &[2, 3], 1),
        ] {
            let guard = bind_listening_guard(&address)?;
            assert_eq!(guard.recv_bytes(0)?, [1]);
            let listed = [listed, &others].concat();
            guard.send(encoded_list(incarnation, &listed), 0)?;
            guard.send(encoded_change(incarnation, added, removed), 0)?;
            router.wait_for_offer(Some(offered)).await?;
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unreadable_message_makes_the_router_ask_for_the_list_again() -> Result<()> {
        let two_frames = vec![encoded_change("1", &[], &[]), Vec::new()];
        for unreadable in [vec![b"not a message".to_vec()], two_frames] {
            let directory = tempfile::tempdir()?;
            let address = format!("ipc://{}", directory.path().join("guard").display());
            let router = Router::new();
            let follow = router.guard(&address).follow(DEADLINE * 100);
            let _following = AbortOnDropHandle::new(tokio::spawn(follow));
            router.store("x", None, &[1, 2]).await?;
            let guard = bind_listening_guard(&address)?;
            assert_eq!(guard.recv_bytes(0)?, [1]);
            guard.send(encoded_list("1", &[1, 2]), 0)?;
            router.wait_for_offer(Some(2)).await?;
            router.clear("x").await?;

            guard.send_multipart(unreadable, 0)?;
            assert_eq!(guard.recv_bytes(0)?, [0]);
            assert_eq!(guard.recv_bytes(0)?, [1]);
            assert_eq!(router.offer().await, None);
            // The blocks were kept: no worker could describe them any more.
            guard.send(encoded_list("1", &[1, 2]), 0)?;
            router.wait_for_offer(Some(2)).await?;
        }
        Ok(())
    }

    /// A Guard in a thread of its own, until it is dropped. It sends its list whenever a router
    /// subscribes, and signs of life. Its address in hints is its name.
    struct RunningGuard {
        lists_sent: Arc<AtomicUsize>,
        thread: Option<(Arc<AtomicBool>, std::thread::JoinHandle<()>)>,
    }

    impl RunningGuard {
        fn start(address: &str, name: &str, incarnation: &str, listed: &[u64]) -> Self {
            let socket = zmq::Context::new().socket(zmq::XPUB).unwrap();
            // Without this, ZMQ reports only the first of several subscribers.
            socket.set_xpub_verbose(true).unwrap();
            socket.bind(address).unwrap();
            let list = encode(serde_json::json!({
                "guard_endpoint": name, "guard_incarnation": incarnation,
                "complete_native_ids": listed,
            }));
            let sign_of_life = encode(serde_json::json!({
                "guard_endpoint": name, "guard_incarnation": incarnation,
            }));
            let lists_sent = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let (sent, stopped) = (lists_sent.clone(), stop.clone());
            let thread = std::thread::spawn(move || {
                while !stopped.load(Ordering::SeqCst) {
                    while let Ok(subscription) = socket.recv_bytes(zmq::DONTWAIT) {
                        if subscription == [1] {
                            sent.fetch_add(1, Ordering::SeqCst);
                            socket.send(&list, 0).unwrap();
                        }
                    }
                    socket.send(&sign_of_life, 0).unwrap();
                    std::thread::sleep(SEND_INTERVAL);
                }
            });
            Self {
                lists_sent,
                thread: Some((stop, thread)),
            }
        }
    }

    impl Drop for RunningGuard {
        fn drop(&mut self) {
            let (stop, thread) = self.thread.take().unwrap();
            stop.store(true, Ordering::SeqCst);
            let _ = thread.join();
        }
    }

    fn two_addresses(directory: &tempfile::TempDir) -> [String; 2] {
        ["a", "b"].map(|name| format!("ipc://{}", directory.path().join(name).display()))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_lost_guard_takes_only_its_own_blocks() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let [a, b] = two_addresses(&directory);
        let guard_a = RunningGuard::start(&a, "a", "1", &[1, 2, 3]);
        let _guard_b = RunningGuard::start(&b, "b", "1", &[1, 2]);
        let router = Router::new();
        let mut guards = router.guards(SILENCE);
        router.store("x", None, &[1, 2, 3]).await?;
        guards.set(owner_id(1), Some(a.clone())).await;
        router.wait_for_offers(&[("a", 3)]).await?;
        // The second Guard is added later.
        guards.set(owner_id(2), Some(b)).await;
        router.wait_for_offers(&[("a", 3), ("b", 2)]).await?;
        router.clear("x").await?;

        // A dead Guard is not hinted. Its blocks stay until it is removed.
        drop(guard_a);
        router.wait_for_offers(&[("b", 2)]).await?;
        let find = || router.indexer.find_host_blocks(ids(&[3]));
        assert!(!find().await?.is_empty());
        guards.set(owner_id(1), None).await;
        assert!(find().await?.is_empty());
        // The blocks that both held are still there.
        router.wait_for_offers(&[("b", 2)]).await?;

        // No worker holds a block any more, so only the other Guard's blocks can be described.
        let _guard_a = RunningGuard::start(&a, "a", "2", &[1, 2, 3]);
        guards.set(owner_id(1), Some(a)).await;
        router.wait_for_offers(&[("a", 2), ("b", 2)]).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_removed_guard_is_no_longer_followed() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let [a, b] = two_addresses(&directory);
        let guard_a = RunningGuard::start(&a, "a", "1", &[1, 2, 3]);
        let _guard_b = RunningGuard::start(&b, "b", "1", &[1, 2]);
        let router = Router::new();
        let mut guards = router.guards(DEADLINE);
        router.store("x", None, &[1, 2, 3]).await?;
        guards.set(owner_id(1), Some(a.clone())).await;
        guards.set(owner_id(2), Some(b)).await;
        router.wait_for_offers(&[("a", 3), ("b", 2)]).await?;

        guards.set(owner_id(1), None).await;
        assert_eq!(router.offers().await, BTreeMap::from([("b".into(), 2)]));
        // A router that still followed the Guard would subscribe again within about 100 ms.
        drop(guard_a);
        let guard_a = RunningGuard::start(&a, "a", "2", &[1, 2, 3]);
        sleep(SEND_INTERVAL * 25).await;
        assert_eq!(guard_a.lists_sent.load(Ordering::SeqCst), 0);
        assert_eq!(router.offers().await, BTreeMap::from([("b".into(), 2)]));
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_restarted_guard_leaves_the_other_one_alone() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let [a, b] = two_addresses(&directory);
        let guard_a = RunningGuard::start(&a, "a", "1", &[1, 2, 3]);
        let guard_b = RunningGuard::start(&b, "b", "1", &[1, 2]);
        let router = Router::new();
        let mut guards = router.guards(DEADLINE * 100);
        router.store("x", None, &[1, 2, 3]).await?;
        guards.set(owner_id(1), Some(a.clone())).await;
        guards.set(owner_id(2), Some(b)).await;
        router.wait_for_offers(&[("a", 3), ("b", 2)]).await?;
        router.clear("x").await?;

        drop(guard_a);
        let _guard_a = RunningGuard::start(&a, "a", "2", &[1]);
        router.wait_for_offers(&[("a", 1), ("b", 2)]).await?;
        // The other one did not have to send its list again.
        assert_eq!(guard_b.lists_sent.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_new_router_gets_the_full_list_of_each_guard() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let [a, b] = two_addresses(&directory);
        let guard_a = RunningGuard::start(&a, "a", "1", &[1, 2, 3]);
        let guard_b = RunningGuard::start(&b, "b", "1", &[1, 2]);
        let routers = [Router::new(), Router::new()];
        // Following ends when these are dropped.
        let mut following = routers.each_ref().map(|router| router.guards(DEADLINE));
        for (index, (router, guards)) in routers.iter().zip(&mut following).enumerate() {
            router.store("x", None, &[1, 2, 3]).await?;
            guards.set(owner_id(1), Some(a.clone())).await;
            guards.set(owner_id(2), Some(b.clone())).await;
            router.wait_for_offers(&[("a", 3), ("b", 2)]).await?;
            for guard in [&guard_a, &guard_b] {
                assert_eq!(guard.lists_sent.load(Ordering::SeqCst), index + 1);
            }
        }
        // The first router got the second lists too.
        routers[0].wait_for_offers(&[("a", 3), ("b", 2)]).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_guard_is_followed_while_it_has_a_record() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let [a, b] = two_addresses(&directory);
        let _guard_a = RunningGuard::start(&a, "a", "1", &[1, 2, 3]);
        let _guard_b = RunningGuard::start(&b, "b", "1", &[1, 2]);
        let registry = MockDiscovery::new(None, SharedMockRegistry::new());
        let query = DiscoveryQuery::EventSources(EventSourceQuery::all());
        let records = registry.list_and_watch(query, None).await?;
        let router = Router::new();
        let follow = router.guards(DEADLINE).follow_records(records);
        let _following = AbortOnDropHandle::new(tokio::spawn(follow));
        router.store("x", None, &[1, 2, 3]).await?;

        let register = async |publisher_id, metadata| {
            let scope = EventScope::Endpoint {
                endpoint: "ns.workers.generate".into(),
            };
            let topic = KVCR_GUARD_TOPIC_V1.into();
            let spec = DiscoverySpec::EventSource {
                scope,
                topic,
                publisher_id,
                metadata,
            };
            registry.register(spec).await
        };
        // An invalid record is ignored, and so are fields that this router does not know.
        register(3, serde_json::json!({ "other": a })).await?;
        let record = serde_json::json!({ "feed_address": a, "control_address": "a" });
        let record_a = register(1, record).await?;
        router.wait_for_offers(&[("a", 3)]).await?;
        register(2, serde_json::json!({ "feed_address": b })).await?;
        router.wait_for_offers(&[("a", 3), ("b", 2)]).await?;

        registry.unregister(record_a).await?;
        router.wait_for_offers(&[("b", 2)]).await
    }
}
