// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publishes the blocks a KVCR Guard lists as a standalone cache owner.
//!
//! The Guard binds a ZMQ PUB socket and sends the full list of blocks it can serve about once a
//! second, changed or not. Each message replaces the one before it and is the Guard's heartbeat.

use std::{future::Future, time::Duration};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_hashing::ExternalSequenceBlockHash as BlockHash;
use dynamo_kv_indexer::host::RouterHintSourceMetadata;
use dynamo_router_protocol::{identity::CacheOwnerId, worker_type::WorkerType};
use dynamo_runtime::{
    component::Endpoint,
    protocols::EndpointId,
    traits::DistributedRuntimeProvider,
    transports::{event_plane::EventSubscriber, zmq::sockets::connect_sub_socket},
};
use dynamo_state_sync::membership::kv_state_agent::{
    KV_STATE_EVENT_TOPIC_V2, RouterHintAdvertisement,
};
use futures::StreamExt;
use serde::Deserialize;
use tokio::{
    sync::watch,
    time::{Instant, MissedTickBehavior},
};

use crate::{KvStateAgentSlotConfig, guard_join::GuardJoin, state_agent::StandaloneCacheOwner};

const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Age at which a list no longer describes a running Guard.
const MAX_CUT_AGE: Duration = Duration::from_secs(3);

/// A state source has a rank, but no engine rank backs a Guard. Any value works, as long as the
/// source and its events agree.
pub(crate) const RANK: u32 = 0;

/// Configuration of [`run_guard_producer`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardProducerConfig {
    /// Where the Guard publishes its list, as `tcp://host:port`.
    address: String,
    /// The workers' endpoint, as `namespace/component/endpoint`.
    kv_state_endpoint: String,
    /// The Guard's own cache owner ID, in the same indexer domain as the workers' IDs.
    owner_id: String,
    /// Tokens per KV block, as in the workers' KV events.
    block_size: u32,
}

/// One message of the Guard: a MessagePack map in a single frame.
#[derive(Clone, Deserialize)]
struct CopyCut {
    guard_endpoint: String,
    guard_incarnation: String,
    complete_native_ids: Vec<BlockHash>,
    /// When the Guard's heartbeat for this list runs out.
    #[serde(skip, default = "next_expiry")]
    expires: Instant,
}

fn next_expiry() -> Instant {
    Instant::now() + MAX_CUT_AGE
}

/// The newest list the Guard sent.
type Feed = watch::Receiver<Option<CopyCut>>;

fn fresh_cut(feed: &Feed) -> Result<CopyCut> {
    let cut = feed.borrow().clone().context("nothing received yet")?;
    ensure!(Instant::now() < cut.expires, "the Guard went silent");
    Ok(cut)
}

/// Keep the newest list that the Guard at `address` sent.
async fn receive(address: &str, newest: watch::Sender<Option<CopyCut>>) -> Result<()> {
    loop {
        // Reconnect after a silence: a SUB sends nothing, so it does not notice that its peer's
        // host is gone, and would not hear a Guard that comes back at the same address.
        let mut socket = connect_sub_socket(address, None).await?;
        while let Ok(Some(Ok(message))) = tokio::time::timeout(MAX_CUT_AGE, socket.next()).await {
            match rmp_serde::from_slice(&message[0]) {
                Ok(cut) => {
                    newest.send_replace(Some(cut));
                }
                Err(error) => tracing::warn!(%error, address, "Skipping unreadable Guard list"),
            }
        }
    }
}

/// Publish `events` in order, none of them once their list has expired, unless a newer list still
/// describes `guard`. Its blocks may have changed; the next pass publishes that.
async fn publish_until<F: Future<Output = Result<()>>>(
    feed: &Feed,
    guard: &(String, String),
    mut expires: Instant,
    events: Vec<RouterEvent>,
    mut publish: impl FnMut(RouterEvent) -> F,
) -> Result<()> {
    for event in events {
        if Instant::now() >= expires {
            let cut = fresh_cut(feed)?;
            ensure!(
                cut.guard_endpoint == guard.0 && cut.guard_incarnation == guard.1,
                "the Guard changed"
            );
            expires = cut.expires;
        }
        publish(event).await?;
    }
    Ok(())
}

/// Publish the Guard's blocks until the runtime shuts down.
///
/// `endpoint` hosts the Guard's state source. The blocks are withdrawn while the Guard is silent,
/// and on return.
pub async fn run_guard_producer(endpoint: Endpoint, config: GuardProducerConfig) -> Result<()> {
    // Holds runtime teardown until the blocks are withdrawn.
    let _withdrawal = endpoint.drt().register_graceful_task();
    let shutdown = endpoint.drt().runtime().shutdown_started_token();
    let address = config.address.clone();
    let mut producer = GuardProducer::new(endpoint, config)?;
    let (newest, feed) = watch::channel(None);
    // Receiving goes on while a long list is published, so that the list can be renewed.
    let result = tokio::select! {
        biased;
        _ = shutdown.cancelled() => Ok(()),
        result = receive(&address, newest) => result,
        result = producer.run(&feed) => result,
    };
    result.and(producer.withdraw().await)
}

struct GuardProducer {
    endpoint: Endpoint,
    kv_state_endpoint: EndpointId,
    owner_id: CacheOwnerId,
    block_size: u32,
    join: GuardJoin,
    /// The published cache owner, with the endpoint and incarnation of the Guard it describes.
    published: Option<(StandaloneCacheOwner, (String, String))>,
}

impl GuardProducer {
    fn new(endpoint: Endpoint, config: GuardProducerConfig) -> Result<Self> {
        let owner_id = config.owner_id.parse().context("invalid owner_id")?;
        let kv_state_endpoint = EndpointId::from(config.kv_state_endpoint.as_str());
        ensure!(
            kv_state_endpoint.namespace == endpoint.id().namespace,
            "kv_state_endpoint must be in this process's Dynamo namespace"
        );
        ensure!(config.block_size != 0, "block_size cannot be zero");
        Ok(Self {
            endpoint,
            kv_state_endpoint,
            owner_id,
            block_size: config.block_size,
            join: GuardJoin::new(owner_id),
            published: None,
        })
    }

    async fn run(&mut self, feed: &Feed) -> Result<()> {
        let mut worker_events = EventSubscriber::for_endpoint_id(
            self.endpoint.drt(),
            &self.kv_state_endpoint,
            KV_STATE_EVENT_TOPIC_V2,
        )
        .await?
        .typed::<Vec<RouterEvent>>();
        let mut poll = tokio::time::interval(POLL_INTERVAL);
        poll.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let mut failing = false;
        loop {
            tokio::select! {
                next = worker_events.next() => {
                    match next.context("the workers' KV event stream ended")? {
                        Ok((_, events)) => {
                            for event in &events {
                                self.join.observe(event);
                            }
                        }
                        Err(error) => tracing::warn!(%error, "Skipping unreadable KV events"),
                    }
                }
                _ = poll.tick() => {
                    let result = self.publish_feed(feed).await;
                    if let Err(error) = &result {
                        if !failing {
                            tracing::warn!(
                                error = %format!("{error:#}"),
                                "Not publishing KVCR Guard blocks until its list can be published"
                            );
                        }
                        self.withdraw().await?;
                    }
                    failing = result.is_err();
                }
            }
        }
    }

    /// Bring the published cache owner to the Guard's newest list.
    async fn publish_feed(&mut self, feed: &Feed) -> Result<()> {
        let cut = fresh_cut(feed)?;
        let guard = (cut.guard_endpoint, cut.guard_incarnation);
        if matches!(&self.published, Some((_, current)) if *current != guard) {
            self.withdraw().await?;
        }
        // Run this for an unchanged list too: workers may have described more of its blocks.
        let events = self.join.update(&cut.complete_native_ids);
        if self.published.is_none() && !events.is_empty() {
            let hint_source = RouterHintSourceMetadata {
                source_control_endpoint: guard.0.clone(),
                worker_type: WorkerType::Aggregated.to_string(),
                topology_domains: Default::default(),
            };
            let owner = StandaloneCacheOwner::start(
                self.endpoint.clone(),
                self.kv_state_endpoint.clone(),
                KvStateAgentSlotConfig {
                    cache_owner_id: self.owner_id,
                    global_dp_rank: RANK,
                    router_hint_source: RouterHintAdvertisement::new(Some(hint_source), true),
                },
                self.block_size,
            )
            .await?;
            self.published = Some((owner, guard));
        }
        if let Some((owner, guard)) = &self.published {
            let publish = |event| owner.publish(event);
            publish_until(feed, guard, cut.expires, events, publish).await?;
        }
        Ok(())
    }

    /// Stop the cache owner, which withdraws all its blocks from routers at once.
    async fn withdraw(&mut self) -> Result<()> {
        if let Some((owner, _)) = &self.published {
            owner.shutdown().await?;
            self.published = None;
        }
        // The next owner starts from the full list, even for the same Guard.
        self.join.clear_published();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_events::{
        event::{KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData},
        residency::StorageTier,
    };
    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    /// `msgspec.msgpack.encode` of a list with the largest and the smallest ID.
    const MSGSPEC_LIST: &[u8] = b"\x83\xaeguard_endpoint\xb0tcp://guard:9000\
        \xb1guard_incarnation\xa11\xb3complete_native_ids\
        \x92\xcf\xff\xff\xff\xff\xff\xff\xff\xff\x00";

    #[test]
    fn reads_a_list_that_msgspec_encoded() -> Result<()> {
        let cut: CopyCut = rmp_serde::from_slice(MSGSPEC_LIST)?;
        assert_eq!(cut.guard_endpoint, "tcp://guard:9000");
        assert_eq!(cut.guard_incarnation, "1");
        assert_eq!(cut.complete_native_ids, [BlockHash(u64::MAX), BlockHash(0)]);
        Ok(())
    }

    /// A Stored event of block `id` from the cache owner `owner`.
    fn store(owner: CacheOwnerId, id: u64) -> RouterEvent {
        let event = KvCacheEvent {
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
            dp_rank: RANK,
        };
        RouterEvent::with_cache_owner(0, event, StorageTier::HostPinned, owner)
    }

    fn owner(slot: u8) -> String {
        format!("{0:032x}:{0:032x}/{0:016x}/{slot:032x}", 1)
    }

    #[tokio::test]
    async fn publishes_nothing_of_a_list_that_expired_during_owner_startup() -> Result<()> {
        let drt =
            DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
                .await?;
        let endpoint = drt
            .namespace("guard")?
            .component("guard")?
            .endpoint("guard");
        let mut producer = GuardProducer::new(
            endpoint,
            GuardProducerConfig {
                address: String::new(),
                kv_state_endpoint: "guard/worker/generate".to_string(),
                owner_id: owner(2),
                block_size: 4,
            },
        )?;
        producer.join.observe(&store(owner(1).parse()?, 1));

        // Fresh when it is read, expired by the time its owner has started.
        let mut cut = list("1", &[1]);
        cut.expires = Instant::now() + Duration::from_millis(1);
        let (_newest, feed) = watch::channel(Some(cut));
        let error = producer.publish_feed(&feed).await.unwrap_err();
        assert_eq!(error.to_string(), "the Guard went silent");
        assert!(producer.published.is_some());
        producer.withdraw().await
    }

    fn guard() -> (String, String) {
        ("tcp://guard:9000".to_string(), "1".to_string())
    }

    /// A list that the Guard sends now.
    fn list(incarnation: &str, ids: &[u64]) -> CopyCut {
        CopyCut {
            guard_endpoint: guard().0,
            guard_incarnation: incarnation.to_string(),
            complete_native_ids: ids.iter().copied().map(BlockHash).collect(),
            expires: next_expiry(),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stops_publishing_when_the_list_expires_partway() {
        let events = vec![
            store(owner(2).parse().unwrap(), 1),
            store(owner(2).parse().unwrap(), 2),
        ];
        let mut sent = 0;
        let publish = |_| {
            sent += 1;
            async {
                tokio::time::advance(MAX_CUT_AGE).await;
                Ok(())
            }
        };
        let (_newest, feed) = watch::channel(Some(list("1", &[1, 2])));
        let result = publish_until(&feed, &guard(), next_expiry(), events, publish).await;
        assert!(result.is_err());
        assert_eq!(sent, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn long_batch_continues_while_the_guard_sends() -> Result<()> {
        let mut join = GuardJoin::new(owner(2).parse()?);
        let ids = [1, 2, 3, 4, 5];
        for id in ids {
            join.observe(&store(owner(1).parse()?, id));
        }
        let (newest, feed) = watch::channel(Some(list("1", &ids)));
        let cut = fresh_cut(&feed)?;
        let events = join.update(&cut.complete_native_ids);

        // The batch takes over three lifetimes, and the Guard drops block 5 meanwhile.
        let mut sent = 0;
        publish_until(&feed, &guard(), cut.expires, events, |_| {
            sent += 1;
            newest.send_replace(Some(list("1", &ids[..4])));
            async {
                tokio::time::advance(Duration::from_secs(2)).await;
                Ok(())
            }
        })
        .await?;
        assert_eq!(sent, 5);

        let removed = join.update(&fresh_cut(&feed)?.complete_native_ids);
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            &removed[0].event.data,
            KvCacheEventData::Removed(data) if data.block_hashes == [BlockHash(5)]
        ));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn long_batch_stops_when_the_guard_goes_silent_or_changes() -> Result<()> {
        for (incarnation, age, expected) in [
            ("1", MAX_CUT_AGE, "the Guard went silent"),
            ("2", Duration::ZERO, "the Guard changed"),
        ] {
            let (newest, feed) = watch::channel(Some(list("1", &[1])));
            let cut = fresh_cut(&feed)?;
            let events = vec![store(owner(2).parse()?, 1); 5];
            // The list is renewed once in time, and not a second time.
            let mut sent = 0;
            let publish = |_| {
                sent += 1;
                if sent == 2 {
                    newest.send_replace(Some(list("1", &[1])));
                }
                if sent == 3 {
                    let mut last = list(incarnation, &[1]);
                    last.expires -= age;
                    newest.send_replace(Some(last));
                }
                async {
                    tokio::time::advance(Duration::from_secs(2)).await;
                    Ok(())
                }
            };
            let error = publish_until(&feed, &guard(), cut.expires, events, publish)
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), expected);
            // The renewed list expires 5 s in, before the fourth event at 6 s.
            assert_eq!(sent, 3);
        }
        Ok(())
    }
}
