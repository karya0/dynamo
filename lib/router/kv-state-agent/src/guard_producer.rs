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
    guard_join::{GuardJoin, read_cut},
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
    tracing::info!(owner = %config.owner_id, "Guard producer subscribed");
    let result = async {
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                next = subscriber.next() => {
                    let (envelope, events) = next.context("Worker KV event stream ended")??;
                    for event in events.iter().filter(|event| event.event.dp_rank == config.rank) {
                        join.observe(owner_id, envelope.publisher_id, event)?;
                    }
                }
                _ = poll.tick() => {
                    let cut = match read_cut(&config.copy_feed).await {
                        Ok(cut) => cut,
                        Err(error) if publisher.is_none() => {
                            tracing::debug!(%error, "Waiting for fresh Guard copy feed");
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    ensure!(
                        !cut.guard_endpoint.is_empty()
                            && !cut.guard_incarnation.is_empty()
                            && publisher.as_ref().is_none_or(|(_, endpoint, incarnation)| {
                                *endpoint == cut.guard_endpoint && *incarnation == cut.guard_incarnation
                            }),
                        "Guard copy feed identity changed"
                    );
                    let events = join.update(owner_id, config.rank, cut.sources)?;
                    if publisher.is_none() && !events.is_empty() {
                        let owner = StandaloneCacheOwner::start(
                            endpoint.clone(),
                            kv_state_endpoint.clone(),
                            KvStateAgentSlotConfig {
                                cache_owner_id: owner_id,
                                global_dp_rank: config.rank,
                                router_hint_source: RouterHintAdvertisement::new(Some(RouterHintSourceMetadata {
                                    source_control_endpoint: cut.guard_endpoint.clone(),
                                    source_incarnation: Some(cut.guard_incarnation.clone()),
                                    worker_type: WorkerType::Aggregated.to_string(),
                                    topology_domains: Default::default(),
                                }), true),
                            },
                            config.block_size,
                        ).await?;
                        publisher = Some((owner, cut.guard_endpoint, cut.guard_incarnation));
                    }
                    if let Some((owner, _, _)) = &publisher {
                        for event in events {
                            owner.publish(event).await?;
                        }
                    }
                }
            }
        }
        Ok(())
    }.await;
    if let Some((owner, _, _)) = publisher {
        owner.shutdown().await?;
    }
    result
}
