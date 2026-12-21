// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::PathBuf, time::Duration};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::{
    cursor::{CursorObservation, CursorState},
    event::RouterEvent,
};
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

/// Configuration supplied by the deployment after discovering the seed Worker.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardProducerConfig {
    copy_feed: PathBuf,
    kv_state_endpoint: String,
    owner_id: String,
    guard_control_endpoint: String,
    compatibility_digest: String,
    block_size: u32,
    rank: u32,
    source_id: String,
    source_publisher_id: u64,
    source_worker_id: u64,
    source_control_endpoint: String,
    source_physical_incarnation: String,
}

pub async fn run_guard_producer(endpoint: Endpoint, config: GuardProducerConfig) -> Result<()> {
    let owner_id: CacheOwnerId = config
        .owner_id
        .parse()
        .context("invalid Guard cache owner ID")?;
    let source_id: CacheOwnerId = config
        .source_id
        .parse()
        .context("invalid Worker cache owner ID")?;
    let kv_state_endpoint = EndpointId::from(config.kv_state_endpoint.as_str());
    ensure!(
        config.copy_feed.is_absolute()
            && config.block_size != 0
            && owner_id != source_id
            && owner_id.pool().indexer_domain() == source_id.pool().indexer_domain()
            && kv_state_endpoint.namespace == endpoint.id().namespace
            && !kv_state_endpoint.component.is_empty()
            && !kv_state_endpoint.name.is_empty()
            && !config.compatibility_digest.trim().is_empty()
            && !config.guard_control_endpoint.is_empty()
            && !config.source_control_endpoint.is_empty()
            && !config.source_physical_incarnation.is_empty(),
        "invalid Guard producer configuration"
    );
    let drt = endpoint.drt();
    let cancel = drt.primary_token();
    let mut subscriber =
        EventSubscriber::for_endpoint_id(drt, &kv_state_endpoint, KV_STATE_EVENT_TOPIC_V2)
            .await?
            .typed::<Vec<RouterEvent>>();
    let mut join = GuardJoin::default();
    let mut publisher = None;
    let mut guard_incarnation = None;
    let mut sequence = 0;
    let mut cursor = CursorState::default();
    let mut poll = tokio::time::interval(Duration::from_millis(250));
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    tracing::info!(owner = %config.owner_id, "Guard producer subscribed");
    let result = async {
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                next = subscriber.next() => {
                    let (envelope, events) = next.context("Worker KV event stream ended")??;
                    if envelope.publisher_id != config.source_publisher_id {
                        continue;
                    }
                    for event in events {
                        match cursor.observe(event.event.event_id) {
                            CursorObservation::Stale { .. } => continue,
                            CursorObservation::Gap { .. } => anyhow::bail!("Worker KV event cursor gap"),
                            _ => cursor = cursor.advance_to(event.event.event_id),
                        }
                        ensure!(
                            event.state_source == Some(source_id)
                                && event.worker_id == config.source_worker_id
                                && event.event.dp_rank == config.rank,
                            "Worker event source identity changed"
                        );
                        join.observe(&event)?;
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
                        cut.guard_endpoint == config.guard_control_endpoint
                            && cut.compatibility_digest == config.compatibility_digest
                            && !cut.guard_incarnation.is_empty()
                            && cut.sequence >= sequence && cut.sequence != 0
                            && guard_incarnation.as_ref().is_none_or(|id| *id == cut.guard_incarnation),
                        "Guard copy feed identity or sequence changed"
                    );
                    if cut.sequence == sequence {
                        continue;
                    }
                    sequence = cut.sequence;
                    let mut sources = cut.sources.into_iter();
                    let copies = if let Some(source) = sources.next() {
                        ensure!(
                            sources.next().is_none()
                                && source.matches_worker(
                                    source_id, config.source_publisher_id,
                                    &config.source_control_endpoint,
                                    &config.source_physical_incarnation, config.rank,
                                ),
                            "Guard copy feed source does not match the seed Worker"
                        );
                        source.copies
                    } else {
                        Vec::new()
                    };
                    let events = join.update(owner_id, config.rank, copies);
                    if publisher.is_none() && !events.is_empty() {
                        guard_incarnation = Some(cut.guard_incarnation.clone());
                        publisher = Some(StandaloneCacheOwner::start(
                            endpoint.clone(),
                            kv_state_endpoint.clone(),
                            KvStateAgentSlotConfig {
                                cache_owner_id: owner_id,
                                global_dp_rank: config.rank,
                                router_hint_source: RouterHintAdvertisement::new(Some(RouterHintSourceMetadata {
                                    source_control_endpoint: cut.guard_endpoint,
                                    source_incarnation: Some(cut.guard_incarnation),
                                    worker_type: WorkerType::Aggregated.to_string(),
                                    topology_domains: Default::default(),
                                }), true),
                            },
                            config.block_size,
                        ).await?);
                    }
                    if let Some(owner) = &publisher {
                        for event in events {
                            owner.publish(event).await?;
                        }
                    }
                }
            }
        }
        Ok(())
    }.await;
    if let Some(owner) = publisher {
        owner.shutdown().await?;
    }
    result
}
