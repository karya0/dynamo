// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publishes the blocks a KVCR Guard lists in its residency feed as a standalone cache owner.
//!
//! The feed is a file that the Guard replaces about once a second with the full list of blocks it
//! can serve. Its modification time is the Guard's heartbeat.

use std::{
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_hashing::ExternalSequenceBlockHash as BlockHash;
use dynamo_kv_indexer::host::RouterHintSourceMetadata;
use dynamo_router_protocol::{identity::CacheOwnerId, worker_type::WorkerType};
use dynamo_runtime::{
    component::Endpoint, protocols::EndpointId, traits::DistributedRuntimeProvider,
    transports::event_plane::EventSubscriber,
};
use dynamo_state_sync::membership::kv_state_agent::{
    KV_STATE_EVENT_TOPIC_V2, RouterHintAdvertisement,
};
use serde::Deserialize;
use tokio::{
    fs::File,
    io::AsyncReadExt,
    time::{Instant, MissedTickBehavior},
};

use crate::{KvStateAgentSlotConfig, guard_join::GuardJoin, state_agent::StandaloneCacheOwner};

const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Age at which a feed no longer describes a running Guard.
const MAX_CUT_AGE: Duration = Duration::from_secs(3);

/// A read of the feed that takes this long has stalled.
const READ_TIMEOUT: Duration = Duration::from_secs(1);

/// A state source has a rank, but no engine rank backs a Guard. Any value works, as long as the
/// source and its events agree.
pub(crate) const RANK: u32 = 0;

/// Configuration of [`run_guard_producer`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardProducerConfig {
    /// The Guard's residency feed file.
    copy_feed: PathBuf,
    /// The workers' endpoint, as `namespace/component/endpoint`.
    kv_state_endpoint: String,
    /// The Guard's own cache owner ID, in the same indexer domain as the workers' IDs.
    owner_id: String,
    /// Tokens per KV block, as in the workers' KV events.
    block_size: u32,
}

/// One version of the feed.
#[derive(Deserialize)]
struct CopyCut {
    guard_endpoint: String,
    guard_incarnation: String,
    complete_native_ids: Vec<BlockHash>,
    /// When the Guard's heartbeat for this list runs out.
    #[serde(skip, default = "Instant::now")]
    expires: Instant,
}

async fn read_cut(path: &Arc<PathBuf>) -> Result<CopyCut> {
    // A blocked thread cannot be cancelled. The read keeps `path` until it returns, so that no
    // other read starts while one is stalled.
    ensure!(Arc::strong_count(path) == 1, "an earlier read is still stalled");
    let path = path.clone();
    let read = tokio::spawn(async move { read_feed(&path).await });
    let read = tokio::time::timeout(READ_TIMEOUT, read).await;
    read.context("the read stalled")??
}

async fn read_feed(path: &Path) -> Result<CopyCut> {
    let mut file = File::open(path).await?;
    let modified = file.metadata().await?.modified()?;
    let age = modified.elapsed().ok().filter(|age| *age < MAX_CUT_AGE);
    let expires = Instant::now() + (MAX_CUT_AGE - age.context("the file is stale")?);
    let mut data = Vec::new();
    file.read_to_end(&mut data).await?;
    Ok(CopyCut {
        expires,
        ..serde_json::from_slice(&data)?
    })
}

/// Publish `events` in order, none of them once their list has expired, unless the feed is still
/// fresh and still describes `guard`. Its list may have changed; the next pass publishes that.
async fn publish_until<F: Future<Output = Result<()>>>(
    copy_feed: &Arc<PathBuf>,
    guard: &(String, String),
    mut expires: Instant,
    events: Vec<RouterEvent>,
    mut publish: impl FnMut(RouterEvent) -> F,
) -> Result<()> {
    for event in events {
        if Instant::now() >= expires {
            let cut = read_cut(copy_feed).await.context("the file became stale")?;
            ensure!(Instant::now() < cut.expires, "the file became stale");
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

/// Publish the blocks of the Guard's feed until the runtime shuts down.
///
/// `endpoint` hosts the Guard's state source. The blocks are withdrawn while the feed is missing
/// or stale, and on return.
pub async fn run_guard_producer(endpoint: Endpoint, config: GuardProducerConfig) -> Result<()> {
    // Holds runtime teardown until the blocks are withdrawn.
    let _withdrawal = endpoint.drt().register_graceful_task();
    let shutdown = endpoint.drt().runtime().shutdown_started_token();
    let mut producer = GuardProducer::new(endpoint, config)?;
    let result = tokio::select! {
        biased;
        _ = shutdown.cancelled() => Ok(()),
        result = producer.run() => result,
    };
    result.and(producer.withdraw().await)
}

struct GuardProducer {
    endpoint: Endpoint,
    kv_state_endpoint: EndpointId,
    copy_feed: Arc<PathBuf>,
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
            copy_feed: Arc::new(config.copy_feed),
            owner_id,
            block_size: config.block_size,
            join: GuardJoin::new(owner_id),
            published: None,
        })
    }

    async fn run(&mut self) -> Result<()> {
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
                    let result = self.publish_feed().await;
                    if let Err(error) = &result {
                        if !failing {
                            tracing::warn!(
                                error = %format!("{error:#}"),
                                feed = %self.copy_feed.display(),
                                "Not publishing KVCR Guard blocks until its feed can be published"
                            );
                        }
                        self.withdraw().await?;
                    }
                    failing = result.is_err();
                }
            }
        }
    }

    /// Bring the published cache owner to the feed's current list.
    async fn publish_feed(&mut self) -> Result<()> {
        let cut = read_cut(&self.copy_feed).await?;
        self.publish_cut(cut).await
    }

    async fn publish_cut(&mut self, cut: CopyCut) -> Result<()> {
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
            publish_until(&self.copy_feed, guard, cut.expires, events, publish).await?;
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
    use std::time::SystemTime;

    #[tokio::test]
    async fn reads_only_a_fresh_feed() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("feed.json");
        assert!(read_cut(&Arc::new(path.clone())).await.is_err());

        std::fs::write(
            &path,
            r#"{"guard_endpoint": "tcp://guard:9000", "guard_incarnation": "1",
                "complete_native_ids": [18446744073709551615, 1]}"#,
        )?;
        let cut = read_cut(&Arc::new(path.clone())).await?;
        assert_eq!(cut.guard_endpoint, "tcp://guard:9000");
        assert_eq!(cut.guard_incarnation, "1");
        assert_eq!(cut.complete_native_ids, [BlockHash(u64::MAX), BlockHash(1)]);

        let set_age = |age| {
            std::fs::File::options()
                .write(true)
                .open(&path)?
                .set_modified(SystemTime::now() - age)
        };
        // A list expires when its file, not its read, is MAX_CUT_AGE old.
        set_age(Duration::from_secs(2))?;
        let cut = read_cut(&Arc::new(path.clone())).await?;
        assert!(cut.expires <= Instant::now() + Duration::from_secs(1));

        set_age(MAX_CUT_AGE)?;
        assert!(read_cut(&Arc::new(path.clone())).await.is_err());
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
                copy_feed: PathBuf::new(),
                kv_state_endpoint: "guard/worker/generate".to_string(),
                owner_id: owner(2),
                block_size: 4,
            },
        )?;
        producer.join.observe(&store(owner(1).parse()?, 1));

        // Fresh when it was read, expired by the time its owner has started.
        let cut = CopyCut {
            guard_endpoint: "tcp://guard:9000".to_string(),
            guard_incarnation: "1".to_string(),
            complete_native_ids: vec![BlockHash(1)],
            expires: Instant::now(),
        };
        let error = producer.publish_cut(cut).await.unwrap_err();
        assert_eq!(error.to_string(), "the file became stale");
        assert!(producer.published.is_some());
        producer.withdraw().await
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn gives_up_on_a_stalled_read() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("feed.json");
        // Opening a FIFO with no writer blocks, as a read of a hung filesystem does.
        let mkfifo = std::process::Command::new("mkfifo").arg(&path).status()?;
        assert!(mkfifo.success());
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
                copy_feed: path.clone(),
                kv_state_endpoint: "guard/worker/generate".to_string(),
                owner_id: owner(2),
                block_size: 4,
            },
        )?;

        // A paused clock does not advance by itself while a blocking task runs.
        let first = tokio::time::timeout(MAX_CUT_AGE, producer.publish_feed());
        let (first, ()) = tokio::join!(first, tokio::time::advance(MAX_CUT_AGE));
        // The stalled thread still has the feed, so no second one joins it.
        let second = tokio::time::timeout(Duration::ZERO, producer.publish_feed()).await;
        // Release the thread before asserting: the test runtime waits for it on drop.
        drop(std::fs::File::options().write(true).open(&path)?);

        let first = first.expect("the read was not bounded").unwrap_err();
        assert_eq!(first.to_string(), "the read stalled");
        let second = second.expect("the read was not refused").unwrap_err();
        assert_eq!(second.to_string(), "an earlier read is still stalled");

        // Reading resumes once the stalled thread has returned.
        while Arc::strong_count(&producer.copy_feed) > 1 {
            tokio::task::yield_now().await;
        }
        std::fs::remove_file(&path)?;
        write_feed(&path, "1", &[]);
        producer.publish_feed().await
    }

    fn guard() -> (String, String) {
        ("tcp://guard:9000".to_string(), "1".to_string())
    }

    fn write_feed(path: &Path, incarnation: &str, ids: &[u64]) {
        let feed = serde_json::json!({
            "guard_endpoint": guard().0, "guard_incarnation": incarnation,
            "complete_native_ids": ids,
        });
        std::fs::write(path, feed.to_string()).unwrap();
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
        let expires = Instant::now() + MAX_CUT_AGE;
        let result = publish_until(&Arc::default(), &guard(), expires, events, publish).await;
        assert!(result.is_err());
        assert_eq!(sent, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn long_batch_continues_while_the_feed_is_fresh() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("feed.json");
        let mut join = GuardJoin::new(owner(2).parse()?);
        let ids = [1, 2, 3, 4, 5];
        for id in ids {
            join.observe(&store(owner(1).parse()?, id));
        }
        write_feed(&path, "1", &ids);
        let cut = read_cut(&Arc::new(path.clone())).await?;
        let events = join.update(&cut.complete_native_ids);

        // The batch takes over three lifetimes, and the Guard drops block 5 meanwhile.
        let mut sent = 0;
        publish_until(&Arc::new(path.clone()), &guard(), cut.expires, events, |_| {
            sent += 1;
            write_feed(&path, "1", &ids[..4]);
            async {
                tokio::time::advance(Duration::from_secs(2)).await;
                Ok(())
            }
        })
        .await?;
        assert_eq!(sent, 5);

        let removed = join.update(&read_cut(&Arc::new(path.clone())).await?.complete_native_ids);
        assert_eq!(removed.len(), 1);
        assert!(matches!(
            &removed[0].event.data,
            KvCacheEventData::Removed(data) if data.block_hashes == [BlockHash(5)]
        ));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn long_batch_stops_when_the_feed_goes_stale_or_the_guard_changes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("feed.json");
        for (incarnation, age, expected) in [
            ("1", MAX_CUT_AGE, "the file became stale"),
            ("2", Duration::ZERO, "the Guard changed"),
        ] {
            write_feed(&path, "1", &[1]);
            let cut = read_cut(&Arc::new(path.clone())).await?;
            let events = vec![store(owner(2).parse()?, 1); 5];
            // The feed is as before for the first renewal, and not for the second.
            let mut sent = 0;
            let publish = |_| {
                sent += 1;
                if sent == 3 {
                    write_feed(&path, incarnation, &[1]);
                    let file = std::fs::File::options().write(true).open(&path).unwrap();
                    file.set_modified(SystemTime::now() - age).unwrap();
                }
                async {
                    tokio::time::advance(Duration::from_secs(2)).await;
                    Ok(())
                }
            };
            let error = publish_until(&Arc::new(path.clone()), &guard(), cut.expires, events, publish)
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), expected);
            assert_eq!(sent, 4);
        }
        Ok(())
    }
}
