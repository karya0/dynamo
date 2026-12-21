// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::PathBuf, time::Duration};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::event::RouterEvent;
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

use crate::{
    KvStateAgentSlotConfig, StandaloneCacheOwner,
    guard_join::{GuardJoin, cut_is_fresh, read_cut},
};

/// Configuration for the Guard's local copy feed and standalone owner.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardProducerConfig {
    copy_feed: PathBuf,
    kv_state_endpoint: String,
    owner_id: String,
    block_size: u32,
    rank: u32,
}

pub async fn run_guard_producer(endpoint: Endpoint, config: GuardProducerConfig) -> Result<()> {
    let owner_id: CacheOwnerId = config
        .owner_id
        .parse()
        .context("invalid Guard cache owner ID")?;
    let kv_state_endpoint = EndpointId::from(config.kv_state_endpoint.as_str());
    ensure!(
        config.copy_feed.is_absolute()
            && config.block_size != 0
            && kv_state_endpoint.namespace == endpoint.id().namespace,
        "invalid Guard producer configuration"
    );
    let drt = endpoint.drt();
    let cancel = drt.primary_token();
    let mut subscriber =
        EventSubscriber::for_endpoint_id(drt, &kv_state_endpoint, KV_STATE_EVENT_TOPIC_V2)
            .await?
            .typed::<Vec<RouterEvent>>();
    let mut join = GuardJoin::default();
    let mut publisher: Option<(StandaloneCacheOwner, String, String)> = None;
    let mut poll = tokio::time::interval(Duration::from_millis(250));
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut feed_invalid = false;
    tracing::info!(owner = %config.owner_id, "Guard producer subscribed");
    let result = async {
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                next = subscriber.next() => {
                    match next.context("Worker KV event stream ended")? {
                        Ok((_, events)) => {
                            for event in &events {
                                join.observe(owner_id, config.rank, event);
                            }
                        }
                        Err(error) => tracing::warn!(%error, "Skipping unreadable Worker KV events"),
                    }
                }
                _ = poll.tick() => {
                    let cut = async {
                        let (cut, modified) = read_cut(&config.copy_feed).await?;
                        let events = join.update(owner_id, config.rank, cut.sources)?;
                        Ok::<_, anyhow::Error>((cut.guard_endpoint, cut.guard_incarnation, modified, events))
                    }.await;
                    let (guard_endpoint, guard_incarnation, modified, events) = match cut {
                        Ok(cut) => {
                            feed_invalid = false;
                            cut
                        }
                        Err(error) => {
                            if !feed_invalid {
                                tracing::warn!(%error, "Withdrawing hints until the Guard copy feed is readable");
                                feed_invalid = true;
                            }
                            if let Some((owner, _, _)) = publisher.take() {
                                owner.shutdown().await?;
                            }
                            join.clear_published();
                            continue;
                        }
                    };
                    if publisher.as_ref().is_some_and(|(_, endpoint, incarnation)| {
                        *endpoint != guard_endpoint || *incarnation != guard_incarnation
                    }) {
                        if let Some((owner, _, _)) = publisher.take() {
                            owner.shutdown().await?;
                        }
                        // The next cut republishes only currently confirmed copies.
                        join.clear_published();
                        continue;
                    }
                    if publisher.is_none() && !events.is_empty() {
                        let owner = StandaloneCacheOwner::start(
                            endpoint.clone(),
                            kv_state_endpoint.clone(),
                            KvStateAgentSlotConfig {
                                cache_owner_id: owner_id,
                                global_dp_rank: config.rank,
                                router_hint_source: RouterHintAdvertisement::new(Some(RouterHintSourceMetadata {
                                    source_control_endpoint: guard_endpoint.clone(),
                                    source_incarnation: Some(guard_incarnation.clone()),
                                    worker_type: WorkerType::Aggregated.to_string(),
                                    topology_domains: Default::default(),
                                }), true),
                            },
                            config.block_size,
                        ).await?;
                        publisher = Some((owner, guard_endpoint, guard_incarnation));
                    }
                    if let Some((owner, _, _)) = &publisher {
                        for event in events {
                            if !cut_is_fresh(modified) {
                                break;
                            }
                            owner.publish(event).await?;
                        }
                    }
                    if !cut_is_fresh(modified) {
                        tracing::warn!("Withdrawing hints because the Guard copy feed expired");
                        if let Some((owner, _, _)) = publisher.take() {
                            owner.shutdown().await?;
                        }
                        join.clear_published();
                    }
                }
            }
        }
        Ok(())
    }.await;
    if let Some((owner, _, _)) = publisher {
        let shutdown = owner.shutdown().await;
        result?;
        return shutdown;
    }
    result
}
