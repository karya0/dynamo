// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publishes the blocks a KVCR Guard lists in its residency feed as a standalone cache owner.
//!
//! The feed is a file that the Guard replaces about once a second with the full list of blocks it
//! can serve. Its modification time is the Guard's heartbeat.

use std::{
    path::{Path, PathBuf},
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
use tokio::{fs::File, io::AsyncReadExt, time::MissedTickBehavior};

use crate::{KvStateAgentSlotConfig, guard_join::GuardJoin, state_agent::StandaloneCacheOwner};

const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Age at which a feed no longer describes a running Guard.
const MAX_CUT_AGE: Duration = Duration::from_secs(3);

/// A state source has a rank, but no engine rank backs a Guard. Any value works, as long as the
/// source and its events agree.
const RANK: u32 = 0;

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
}

async fn read_cut(path: &Path) -> Result<CopyCut> {
    let mut file = File::open(path).await?;
    let modified = file.metadata().await?.modified()?;
    ensure!(
        modified.elapsed().is_ok_and(|age| age < MAX_CUT_AGE),
        "the file is stale"
    );
    let mut data = Vec::new();
    file.read_to_end(&mut data).await?;
    Ok(serde_json::from_slice(&data)?)
}

/// Publish the blocks of the Guard's feed until the runtime shuts down.
///
/// `endpoint` hosts the Guard's state source. The blocks are withdrawn while the feed is missing
/// or stale, and on return.
pub async fn run_guard_producer(endpoint: Endpoint, config: GuardProducerConfig) -> Result<()> {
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
    copy_feed: PathBuf,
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
            copy_feed: config.copy_feed,
            owner_id,
            block_size: config.block_size,
            join: GuardJoin::new(owner_id, RANK),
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
        if let Some((owner, _)) = &self.published {
            let (count, started) = (events.len(), std::time::Instant::now());
            for event in events {
                owner.publish(event).await?;
            }
            if count > 100 {
                eprintln!("LARGE published {count} events in {:?}", started.elapsed());
            }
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
    use std::time::SystemTime;

    #[tokio::test]
    async fn reads_only_a_fresh_feed() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("feed.json");
        assert!(read_cut(&path).await.is_err());

        std::fs::write(
            &path,
            r#"{"guard_endpoint": "tcp://guard:9000", "guard_incarnation": "1",
                "complete_native_ids": [18446744073709551615, 1]}"#,
        )?;
        let cut = read_cut(&path).await?;
        assert_eq!(cut.guard_endpoint, "tcp://guard:9000");
        assert_eq!(cut.guard_incarnation, "1");
        assert_eq!(cut.complete_native_ids, [BlockHash(u64::MAX), BlockHash(1)]);

        std::fs::File::options()
            .write(true)
            .open(&path)?
            .set_modified(SystemTime::now() - MAX_CUT_AGE)?;
        assert!(read_cut(&path).await.is_err());
        Ok(())
    }
}
