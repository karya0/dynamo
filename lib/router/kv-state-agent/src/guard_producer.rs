// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publishes the blocks a KVCR Guard lists as a standalone cache owner.
//!
//! The Guard binds a ZMQ PUB socket and sends the full list of blocks it can serve once a second,
//! changed or not. Each message replaces the one before it and is the Guard's heartbeat.

use std::{future::Future, mem::ManuallyDrop, time::Duration};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::event::{KvCacheEventData, KvCacheRemoveData, RouterEvent};
use dynamo_kv_hashing::ExternalSequenceBlockHash as BlockHash;
use dynamo_kv_indexer::host::RouterHintSourceMetadata;
use dynamo_router_protocol::{
    identity::{IdentitySource, StableDpSlotId},
    worker_type::WorkerType,
};
use dynamo_runtime::{
    component::Endpoint,
    protocols::EndpointId,
    traits::DistributedRuntimeProvider,
    transports::{event_plane::EventSubscriber, zmq::ipv6_option_for},
};
use dynamo_state_sync::membership::kv_state_agent::{
    KV_STATE_EVENT_TOPIC_V2, RouterHintAdvertisement,
};
use futures::StreamExt;
use serde::Deserialize;
use tokio::{
    sync::watch,
    time::{Instant, sleep, timeout, timeout_at},
};

use crate::{
    KvStateAgentSlotConfig,
    guard_join::{BlockCounts, GuardJoin},
    state_agent::StandaloneCacheOwner,
};

/// Time without a valid list after which the Guard's blocks are withdrawn.
const MAX_SILENCE: Duration = Duration::from_secs(3);

/// Largest message accepted from the Guard. A full list of 16,384 blocks takes about 150 kB.
const MAX_MESSAGE_BYTES: i64 = 1 << 20;

/// Longest time a published cache owner sends no event.
const MAX_IDLE: Duration = Duration::from_secs(5);

/// Longest time the last withdrawal may take. The process drains its HTTP requests only after it.
const MAX_WITHDRAWAL: Duration = Duration::from_secs(5);

/// Pause after a failed connection or subscription.
const RETRY_DELAY: Duration = Duration::from_secs(1);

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
    /// Tokens per KV block, as in the workers' KV events.
    block_size: u32,
}

/// One message of the Guard: a MessagePack map in a single frame.
#[derive(Clone, Deserialize)]
struct GuardList {
    guard_endpoint: String,
    guard_incarnation: String,
    complete_native_ids: Vec<BlockHash>,
}

/// The Guard's newest list, or `None` while the Guard is silent.
type Feed = watch::Receiver<Option<GuardList>>;

/// Keep `newest` at the last list that the Guard at `address` sent.
async fn receive(address: &str, max_silence: Duration, newest: watch::Sender<Option<GuardList>>) {
    // Never dropped: that would block a runtime thread until a running DNS lookup ends.
    let context = ManuallyDrop::new(tmq::Context::new());
    loop {
        // Connect again after each silence. A SUB socket sends nothing, so it does not notice that
        // its peer's host is gone, and would not hear a Guard that comes back at the same address.
        // The old socket's unread lists go with it: they say nothing about the Guard now.
        let result = receive_until_silent(&context, address, max_silence, &newest).await;
        newest.send_replace(None);
        if let Err(error) = result {
            tracing::warn!(
                error = %format!("{error:#}"),
                address,
                "Cannot listen to the KVCR Guard; retrying"
            );
            sleep(RETRY_DELAY).await;
        }
    }
}

async fn receive_until_silent(
    context: &tmq::Context,
    address: &str,
    max_silence: Duration,
    newest: &watch::Sender<Option<GuardList>>,
) -> Result<()> {
    let mut socket = tmq::subscribe(context)
        .set_linger(0)
        .set_ipv6(ipv6_option_for(address)?)
        .set_maxmsgsize(MAX_MESSAGE_BYTES)
        .connect(address)?
        .subscribe(b"")?;
    let mut expiry = Instant::now() + max_silence;
    while let Ok(message) = timeout_at(expiry, socket.next()).await {
        let message = message.context("the socket closed")??;
        // A message that was already waiting is returned even after the expiry.
        if Instant::now() >= expiry {
            break;
        }
        match rmp_serde::from_slice(&message[0]) {
            Ok(list) if message.len() == 1 => {
                newest.send_replace(Some(list));
                expiry = Instant::now() + max_silence;
            }
            result => tracing::warn!(
                error = ?result.err(),
                frames = message.len(),
                address,
                "Skipping unreadable KVCR Guard list"
            ),
        }
    }
    Ok(())
}

/// Publish `events` in order while `feed` still describes `guard`. The Guard's blocks may have
/// changed meanwhile; the next pass publishes that.
async fn publish_while_current<F: Future<Output = Result<()>>>(
    feed: &Feed,
    guard: &(String, String),
    events: Vec<RouterEvent>,
    mut publish: impl FnMut(RouterEvent) -> F,
) -> Result<()> {
    for event in events {
        let current = feed.borrow().as_ref().is_some_and(|list| {
            list.guard_endpoint == guard.0 && list.guard_incarnation == guard.1
        });
        ensure!(current, "the Guard went silent or changed");
        publish(event).await?;
    }
    Ok(())
}

/// Publish the Guard's blocks until the runtime shuts down.
///
/// `endpoint` hosts the Guard's state source. The blocks are withdrawn while the Guard is silent,
/// and on return, unless that takes longer than `MAX_WITHDRAWAL`. Only an invalid `config` or a
/// failed last withdrawal is an error; other failures are retried.
pub async fn run_guard_producer(endpoint: Endpoint, config: GuardProducerConfig) -> Result<()> {
    // Holds runtime teardown until the blocks are withdrawn.
    let _withdrawal = endpoint.drt().register_graceful_task();
    let shutdown = endpoint.drt().runtime().shutdown_started_token();
    let address = config.address.clone();
    let mut producer = GuardProducer::new(endpoint, config)?;
    let (newest, mut feed) = watch::channel(None);
    // Receiving goes on while a long list is published.
    tokio::select! {
        biased;
        _ = shutdown.cancelled() => {}
        _ = receive(&address, MAX_SILENCE, newest) => {}
        _ = producer.run(&mut feed) => {}
    }
    let Ok(result) = timeout(MAX_WITHDRAWAL, producer.withdraw()).await else {
        tracing::warn!("Shutting down before the KVCR Guard blocks are withdrawn");
        return Ok(());
    };
    result
}

struct GuardProducer {
    endpoint: Endpoint,
    kv_state_endpoint: EndpointId,
    block_size: u32,
    join: GuardJoin,
    /// The published cache owner, with the endpoint and incarnation of the Guard it describes.
    published: Option<(StandaloneCacheOwner, (String, String))>,
    /// When the published cache owner last sent an event.
    last_event: Instant,
    /// The block counts logged last.
    logged: Option<BlockCounts>,
}

impl GuardProducer {
    fn new(endpoint: Endpoint, config: GuardProducerConfig) -> Result<Self> {
        let kv_state_endpoint = EndpointId::from(config.kv_state_endpoint.as_str());
        ensure!(config.block_size != 0, "block_size cannot be zero");
        // The owner's stream and learned blocks end with this process, and after a crash a stable
        // ID would clash with its own old record. So each start uses a new one.
        let slot = StableDpSlotId::new(rand::random(), IdentitySource::Explicit);
        Ok(Self {
            endpoint,
            kv_state_endpoint,
            block_size: config.block_size,
            join: GuardJoin::new(slot),
            published: None,
            last_event: Instant::now(),
            logged: None,
        })
    }

    /// Follow the workers and the Guard, and start over after a failure. The join is kept: workers
    /// do not repeat what they said about the blocks it knows.
    async fn run(&mut self, feed: &mut Feed) {
        loop {
            if let Err(error) = self.follow(feed).await {
                tracing::warn!(
                    error = %format!("{error:#}"),
                    "Withdrawing KVCR Guard blocks until the workers' KV events can be followed"
                );
            }
            if let Err(error) = self.withdraw().await {
                tracing::warn!(error = %format!("{error:#}"), "Failed to withdraw KVCR Guard blocks");
            }
            sleep(RETRY_DELAY).await;
        }
    }

    async fn follow(&mut self, feed: &mut Feed) -> Result<()> {
        let mut worker_events = EventSubscriber::for_endpoint_id(
            self.endpoint.drt(),
            &self.kv_state_endpoint,
            KV_STATE_EVENT_TOPIC_V2,
        )
        .await?
        .typed::<Vec<RouterEvent>>();
        // Wait for the next list. A subscription that fails right away would otherwise publish and
        // withdraw the blocks on every retry.
        feed.mark_unchanged();
        let mut last_error = None;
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
                changed = feed.changed() => {
                    changed?;
                    let result = self.publish_list(feed).await;
                    let error = result.err().map(|error| format!("{error:#}"));
                    if let Some(error) = &error {
                        if last_error.as_ref() != Some(error) {
                            tracing::warn!(
                                %error,
                                "Not publishing KVCR Guard blocks until its list can be published"
                            );
                        }
                        self.withdraw().await?;
                    }
                    last_error = error;
                }
            }
        }
    }

    /// Bring the published cache owner to the Guard's newest list.
    async fn publish_list(&mut self, feed: &Feed) -> Result<()> {
        let list = feed.borrow().clone().context("the Guard is silent")?;
        let guard = (list.guard_endpoint, list.guard_incarnation);
        if matches!(&self.published, Some((_, current)) if *current != guard) {
            self.withdraw().await?;
        }
        // Run this for an unchanged list too: workers may have described more of its blocks.
        let mut events = self.join.update(&list.complete_native_ids);
        if self.published.is_none() && !events.is_empty() {
            let hint_source = RouterHintSourceMetadata {
                source_control_endpoint: guard.0.clone(),
                worker_type: WorkerType::Aggregated.to_string(),
                topology_domains: Default::default(),
            };
            let cache_owner_id = self.join.owner().context("no cache owner ID yet")?;
            let owner = StandaloneCacheOwner::start(
                self.endpoint.clone(),
                self.kv_state_endpoint.clone(),
                KvStateAgentSlotConfig {
                    cache_owner_id,
                    global_dp_rank: RANK,
                    router_hint_source: RouterHintAdvertisement::new(Some(hint_source), true),
                },
                self.block_size,
            )
            .await?;
            tracing::info!(%cache_owner_id, guard = guard.0, "Publishing blocks of the KVCR Guard");
            self.published = Some((owner, guard));
        }
        if let Some((owner, guard)) = &self.published {
            // A router that missed this owner's last event notices only at the next one, and then
            // takes a new snapshot. So send an event that changes nothing.
            if events.is_empty() && self.last_event.elapsed() >= MAX_IDLE {
                let nothing = KvCacheRemoveData {
                    block_hashes: Vec::new(),
                };
                events.push(self.join.event(KvCacheEventData::Removed(nothing), None));
            }
            if !events.is_empty() {
                let publish = |event| owner.publish(event);
                publish_while_current(feed, guard, events, publish).await?;
                self.last_event = Instant::now();
            }
        }
        let counts = self.join.counts();
        if self.logged != Some(counts) {
            tracing::info!(?counts, "KVCR Guard blocks changed");
            let all_unknown =
                |counts: BlockCounts| counts.listed > 0 && counts.unknown == counts.listed;
            if all_unknown(counts) && !self.logged.is_some_and(all_unknown) {
                tracing::warn!(
                    kv_state_endpoint = %self.kv_state_endpoint,
                    "No worker at this endpoint has described a block of the KVCR Guard"
                );
            }
            self.logged = Some(counts);
        }
        Ok(())
    }

    /// Stop the cache owner, which withdraws all its blocks from routers at once.
    async fn withdraw(&mut self) -> Result<()> {
        // The next owner starts from the full list, even for the same Guard.
        self.join.clear_published();
        self.logged = None;
        if let Some((owner, _)) = &self.published {
            owner.shutdown().await?;
            self.published = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard_join::tests::{owner, store};
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        discovery::{DiscoveryQuery, EventSourceQuery},
        distributed::{DiscoveryBackend, DistributedConfig},
        storage::kv,
        transports::zmq::sockets::{SharedPubSocket, bind_pub_socket, send_multipart},
    };
    use std::{cell::Cell, collections::HashSet};
    use tmq::AsZmqSocket;

    /// A short stand-in for `MAX_SILENCE`. The test Guards send much more often.
    const SILENCE: Duration = Duration::from_millis(400);
    const SEND_INTERVAL: Duration = Duration::from_millis(20);

    /// A list as KVCR's `msgspec.msgpack.encode` writes it, with the largest and smallest ID.
    const MSGSPEC_LIST: &[u8] = b"\x83\xaeguard_endpoint\xb0tcp://guard:9000\
        \xb1guard_incarnation\xa11\xb3complete_native_ids\
        \x92\xcf\xff\xff\xff\xff\xff\xff\xff\xff\x00";

    #[test]
    fn reads_a_list_that_msgspec_encoded() -> Result<()> {
        let list: GuardList = rmp_serde::from_slice(MSGSPEC_LIST)?;
        assert_eq!(list.guard_endpoint, "tcp://guard:9000");
        assert_eq!(list.guard_incarnation, "1");
        assert_eq!(
            list.complete_native_ids,
            [BlockHash(u64::MAX), BlockHash(0)]
        );
        Ok(())
    }

    fn message(incarnation: &str, ids: &[u64]) -> Vec<u8> {
        rmp_serde::to_vec(&serde_json::json!({
            "guard_endpoint": "tcp://guard:9000",
            "guard_incarnation": incarnation,
            "complete_native_ids": ids,
        }))
        .unwrap()
    }

    /// A Guard's socket, on a port that ZMQ picks, and its address.
    async fn bind_guard() -> Result<(SharedPubSocket, String)> {
        let guard = bind_pub_socket("tcp://127.0.0.1:*").await?;
        let address = guard.lock().await.get_socket().get_last_endpoint()?;
        Ok((guard, address.expect("a TCP endpoint is text")))
    }

    /// Send `frames` over and over until `done`.
    async fn send_until(
        guard: &SharedPubSocket,
        frames: &[Vec<u8>],
        mut done: impl FnMut() -> bool,
    ) {
        while !done() {
            send_multipart(guard, frames.to_vec()).await.unwrap();
            sleep(SEND_INTERVAL).await;
        }
    }

    fn incarnation(feed: &Feed) -> Option<String> {
        feed.borrow()
            .as_ref()
            .map(|list| list.guard_incarnation.clone())
    }

    #[tokio::test]
    async fn only_valid_lists_keep_a_guard_alive() -> Result<()> {
        let (guard, address) = bind_guard().await?;
        let (newest, feed) = watch::channel(None);
        let guard_sends = async {
            let hears = |name: &'static str| {
                let feed = feed.clone();
                move || incarnation(&feed).as_deref() == Some(name)
            };
            send_until(&guard, &[message("1", &[1])], hears("1")).await;
            let heard = Instant::now();
            while feed.borrow().is_some() {
                send_multipart(&guard, vec![b"not a list".to_vec()])
                    .await
                    .unwrap();
                send_multipart(&guard, vec![message("1", &[]), Vec::new()])
                    .await
                    .unwrap();
                sleep(SEND_INTERVAL).await;
            }
            let silent = heard.elapsed();
            assert!(silent > SILENCE / 2 && silent < SILENCE * 5, "{silent:?}");

            // The next valid list counts again, and a new Guard replaces the old one at once.
            send_until(&guard, &[message("1", &[1])], hears("1")).await;
            let heard = Instant::now();
            send_until(&guard, &[message("2", &[])], hears("2")).await;
            assert!(heard.elapsed() < SILENCE);
        };
        tokio::select! {
            _ = receive(&address, SILENCE, newest) => unreachable!(),
            result = timeout(SILENCE * 20, guard_sends) => Ok(result?),
        }
    }

    #[tokio::test]
    async fn a_list_that_waited_past_the_expiry_is_not_fresh() -> Result<()> {
        let (guard, address) = bind_guard().await?;
        let (newest, feed) = watch::channel(None);
        let mut receive = std::pin::pin!(receive(&address, SILENCE, newest));
        timeout(SILENCE * 20, async {
            while feed.borrow().is_none() {
                send_multipart(&guard, vec![message("1", &[1])]).await?;
                let _ = timeout(SEND_INTERVAL, &mut receive).await;
            }
            anyhow::Ok(())
        })
        .await??;

        // The listener is stalled while the Guard sends one more list and dies.
        send_multipart(&guard, vec![message("1", &[1])]).await?;
        sleep(SILENCE * 2).await;
        let _ = timeout(SEND_INTERVAL, &mut receive).await;
        assert!(feed.borrow().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn an_oversized_list_is_not_accepted() -> Result<()> {
        let (guard, address) = bind_guard().await?;
        let (newest, feed) = watch::channel(None);
        let accepted = || feed.borrow().is_some();
        // Each of these IDs takes 9 bytes.
        let oversized = message("1", &vec![u64::MAX; MAX_MESSAGE_BYTES as usize / 9 + 1]);
        let guard_sends = async {
            let until = Instant::now() + SILENCE * 3;
            send_until(&guard, &[oversized], || {
                accepted() || Instant::now() >= until
            })
            .await;
            assert!(!accepted());
            send_until(&guard, &[message("1", &[1])], accepted).await;
        };
        tokio::select! {
            _ = receive(&address, SILENCE, newest) => unreachable!(),
            result = timeout(SILENCE * 20, guard_sends) => Ok(result?),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_unusable_address_is_retried_after_a_pause() {
        let (newest, feed) = watch::channel(None);
        // A retry without a pause would never let the clock advance.
        let retries = receive("tcp://::1:5555", MAX_SILENCE, newest);
        assert!(timeout(RETRY_DELAY * 60, retries).await.is_err());
        assert!(feed.borrow().is_none());
    }

    /// A producer that has heard a worker store block 1.
    async fn producer(address: &str, discovery: kv::Selector) -> Result<GuardProducer> {
        let config = DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(discovery),
            ..DistributedConfig::process_local()
        };
        let drt = DistributedRuntime::new(Runtime::from_current()?, config).await?;
        let endpoint = drt
            .namespace("guard")?
            .component("guard")?
            .endpoint("guard");
        let mut producer = GuardProducer::new(
            endpoint,
            GuardProducerConfig {
                address: address.to_string(),
                kv_state_endpoint: "guard/worker/generate".to_string(),
                block_size: 4,
            },
        )?;
        producer.join.observe(&store(owner(1, 1), RANK, [1]));
        Ok(producer)
    }

    /// Run `producer` against the Guard at `address` while `script` runs.
    async fn run_with(
        producer: &mut GuardProducer,
        address: &str,
        script: impl Future<Output = ()>,
    ) -> Result<()> {
        let (newest, mut feed) = watch::channel(None);
        tokio::select! {
            _ = receive(address, SILENCE, newest) => unreachable!(),
            _ = producer.run(&mut feed) => unreachable!(),
            result = timeout(Duration::from_secs(20), script) => Ok(result?),
        }
    }

    /// Send `list` until routers can (`published`) or can no longer find the Guard's cache owner.
    async fn send_until_published(
        guard: &SharedPubSocket,
        endpoint: &Endpoint,
        list: Vec<u8>,
        published: bool,
    ) {
        let discovery = endpoint.drt().discovery();
        loop {
            let query = DiscoveryQuery::EventSources(EventSourceQuery::all());
            if discovery.list(query).await.unwrap().is_empty() != published {
                return;
            }
            send_multipart(guard, vec![list.clone()]).await.unwrap();
            sleep(SEND_INTERVAL).await;
        }
    }

    #[tokio::test]
    async fn a_guard_that_starts_late_is_published_soon() -> Result<()> {
        // The address is needed before the Guard binds it, and a free port could be taken by then.
        let directory = tempfile::tempdir()?;
        let address = format!("ipc://{}", directory.path().join("guard").display());
        let mut producer = producer(&address, kv::Selector::Memory).await?;
        let endpoint = producer.endpoint.clone();
        run_with(&mut producer, &address, async {
            // The listener connects again and again meanwhile.
            sleep(SILENCE * 6).await;
            let guard = bind_pub_socket(&address).await.unwrap();
            let bound = Instant::now();
            send_until_published(&guard, &endpoint, message("1", &[1, 2]), true).await;
            assert!(bound.elapsed() < SILENCE * 3, "{:?}", bound.elapsed());
            let until = Instant::now() + SEND_INTERVAL * 10;
            send_until(&guard, &[message("1", &[1, 2])], || Instant::now() >= until).await;
        })
        .await?;
        let counts = BlockCounts {
            listed: 2,
            published: 1,
            unknown: 1,
        };
        assert_eq!(producer.logged, Some(counts));
        producer.withdraw().await
    }

    #[tokio::test]
    async fn a_full_list_is_published_completely() -> Result<()> {
        // As many blocks as a Guard can hold. Real IDs are hashes, so each takes 9 bytes.
        let ids: Vec<u64> = (0..16_384).map(|block| u64::MAX - block).collect();
        let (guard, address) = bind_guard().await?;
        let mut producer = producer(&address, kv::Selector::Memory).await?;
        let worker_stores = store(owner(1, 1), RANK, ids.iter().copied());
        producer.join.observe(&worker_stores);
        let mut events = EventSubscriber::for_endpoint_id(
            producer.endpoint.drt(),
            &producer.kv_state_endpoint,
            KV_STATE_EVENT_TOPIC_V2,
        )
        .await?
        .typed::<Vec<RouterEvent>>();

        let subscribed = Cell::new(false);
        let guard_sends = async {
            // Events are lost until the subscription reaches the new cache owner. So first publish
            // and remove block 1 until that is heard. No worker stored block 0.
            for id in [1, 0].into_iter().cycle() {
                if subscribed.get() {
                    break;
                }
                send_multipart(&guard, vec![message("1", &[id])])
                    .await
                    .unwrap();
                sleep(SEND_INTERVAL).await;
            }
            loop {
                send_multipart(&guard, vec![message("1", &ids)])
                    .await
                    .unwrap();
                sleep(Duration::from_secs(1)).await;
            }
        };
        let published = async {
            let mut published = HashSet::new();
            while published.len() < ids.len() {
                let (_, events) = events.next().await.context("no more events")??;
                for event in events {
                    match event.event.data {
                        KvCacheEventData::Stored(data) => {
                            published.extend(data.blocks.iter().map(|block| block.block_hash));
                        }
                        KvCacheEventData::Removed(data) => {
                            published.retain(|hash| !data.block_hashes.contains(hash));
                        }
                        KvCacheEventData::Cleared => unreachable!(),
                    }
                }
                subscribed.set(true);
            }
            anyhow::Ok(published)
        };
        let (newest, mut feed) = watch::channel(None);
        let published = tokio::select! {
            _ = receive(&address, MAX_SILENCE, newest) => unreachable!(),
            _ = producer.run(&mut feed) => unreachable!(),
            _ = guard_sends => unreachable!(),
            result = timeout(Duration::from_secs(60), published) => result??,
        };
        assert_eq!(published, ids.into_iter().map(BlockHash).collect());
        producer.withdraw().await
    }

    #[tokio::test]
    async fn a_failed_discovery_watch_keeps_what_workers_said() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let (guard, address) = bind_guard().await?;
        let selector = kv::Selector::File(directory.path().into());
        let mut producer = producer(&address, selector).await?;
        let endpoint = producer.endpoint.clone();
        let publish =
            |published| send_until_published(&guard, &endpoint, message("1", &[1]), published);
        run_with(&mut producer, &address, publish(true)).await?;

        // Follow the workers again, now without the bucket that the subscription watches.
        let bucket = directory.path().join("v1/event_channels");
        let away = directory.path().join("away");
        std::fs::rename(&bucket, &away)?;
        run_with(&mut producer, &address, async {
            publish(false).await;
            std::fs::rename(&away, &bucket).unwrap();
            // No worker stores block 1 again.
            publish(true).await;
        })
        .await?;
        producer.withdraw().await
    }

    #[tokio::test]
    async fn a_long_publication_stops_when_the_guard_goes_silent_or_changes() -> Result<()> {
        let list =
            |incarnation, ids| Some(rmp_serde::from_slice(&message(incarnation, ids)).unwrap());
        let guard = ("tcp://guard:9000".to_string(), "1".to_string());
        let events = vec![store(owner(1, 2), RANK, [1]); 3];
        // What the Guard's list is during the first publish, and how many events are published.
        for (newer, expected) in [(list("1", &[2]), 3), (list("2", &[1]), 1), (None, 1)] {
            let (newest, feed) = watch::channel(list("1", &[1]));
            let mut sent = 0;
            let result = publish_while_current(&feed, &guard, events.clone(), |_| {
                sent += 1;
                newest.send_replace(newer.clone());
                async { Ok(()) }
            })
            .await;
            assert_eq!((result.is_ok(), sent), (expected == 3, expected));
        }
        Ok(())
    }
}
