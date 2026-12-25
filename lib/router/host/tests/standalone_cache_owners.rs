// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A router hints blocks held by a cache owner that has no engine, such as a KVCR Guard.

use std::{collections::HashMap, io::Write, time::Duration};

use anyhow::{Context, Result};
use dynamo_kv_events::{
    event::RouterEvent,
    residency::StorageTier,
    zmq_wire::{RawKvEvent, ZmqEventNormalizer},
};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
};
use dynamo_kv_router::{config::KvRouterConfig, plugins::RouterPluginRegistry};
use dynamo_kv_state_agent::run_guard_producer;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_router_host::{
    FindBestMatchOutcome, KvRouter, SelectionPolicySource, plugins::install_router_plugin_registry,
};
use dynamo_router_protocol::{
    identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    },
    worker::WorkerWithDpRank,
    worker_type::WorkerType,
};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::Endpoint,
    discovery::{
        DiscoveryInstance, DiscoveryQuery, EventChannelQuery, EventSourceQuery, EventTransport,
    },
    distributed::DistributedConfig,
    traits::DistributedRuntimeProvider,
    transports::{
        event_plane::EventPublisher,
        zmq::sockets::{bind_pub_socket, connect_sub_socket, multipart_message, send_multipart},
    },
};
use dynamo_state_sync::membership::{
    KvSourceMembershipCoordinator, kv_state_agent::KV_STATE_EVENT_TOPIC_V2,
};
use futures::StreamExt;
use tokio::{sync::watch, task::JoinHandle, time::Instant};

const BLOCK_SIZE: u32 = 64;
const WORKER_ID: u64 = 7;
const GUARD: &str = "tcp://guard:9000";
const RESTARTED_GUARD: &str = "tcp://restarted-guard:9000";
const NATIVE_IDS: [u64; 4] = [101, 102, 103, 104];

fn owner_id(slot: u8) -> CacheOwnerId {
    CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        ),
        StableDpSlotId::new([slot; 16], IdentitySource::Explicit),
    )
}

async fn start_router(
    endpoint: &Endpoint,
    workers: watch::Receiver<HashMap<u64, ModelRuntimeConfig>>,
    config: KvRouterConfig,
) -> Result<KvRouter> {
    let membership = KvSourceMembershipCoordinator::start(
        endpoint.id(),
        workers.clone(),
        endpoint.drt().discovery(),
    )
    .subscribe();
    let client = endpoint.client().await?;
    KvRouter::new_with_worker_role(
        endpoint.clone(),
        client,
        workers,
        Some(membership),
        BLOCK_SIZE,
        SelectionPolicySource::Registry,
        Some(config),
        None,
        Some(WorkerType::Aggregated),
        "aggregated",
        None,
        0,
        None,
        None,
    )
    .await
}

/// Route `prompt` until its hint fetches exactly `expected` from `guard`, or until it has no hint
/// when `expected` is empty.
async fn wait_for_fetch(
    router: &KvRouter,
    prompt: &[u32],
    guard: &str,
    expected: &[u64],
) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let decision = router
                .find_best_match_details_with_policy_class(
                    Some("guard-fetch"),
                    prompt,
                    None,
                    None,
                    true,
                    false,
                    None,
                    None,
                    0.0,
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Default::default(),
                )
                .await?;
            let FindBestMatchOutcome::Routed { kv_hint, .. } = decision else {
                anyhow::bail!("the test request was rejected");
            };
            router.free("guard-fetch").await?;
            let matched = match kv_hint {
                None => expected.is_empty(),
                Some(hint) => {
                    let action = &hint.actions[0];
                    action.action_type == "kv.fetch"
                        && action.payload["source_control_endpoint"] == guard
                        && action.payload["block_hashes"] == serde_json::json!(expected)
                }
            };
            if matched {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("expected blocks {expected:?} of {guard}"))?
}

/// The events an engine with KVCR publishes when it stores `prompt` in host memory.
fn engine_stores(id: CacheOwnerId, prompt: &[u32]) -> Result<Vec<RouterEvent>> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let worker = WorkerWithDpRank::new(WORKER_ID, 0);
    let mut events = Vec::new();
    for (index, hash) in NATIVE_IDS.into_iter().enumerate() {
        let start = index * BLOCK_SIZE as usize;
        let raw: RawKvEvent = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [hash],
            "parent_block_hash": index.checked_sub(1).map(|parent| NATIVE_IDS[parent]),
            "token_ids": &prompt[start..start + BLOCK_SIZE as usize],
            "block_size": BLOCK_SIZE, "medium": "CPU", "group_idx": 0,
            "kv_cache_spec_kind": "full_attention", "ownership": "kvcr",
        }))?;
        let raw = normalizer
            .preprocess_residency_with_reason(raw, worker)
            .map_err(|reason| anyhow::anyhow!("normalizer rejected the event: {reason:?}"))?;
        let event = normalizer
            .normalize_preprocessed(raw, index as u64, worker)
            .context("normalizer dropped the event")?;
        let mut owned = RouterEvent::with_cache_owner(0, event.event, StorageTier::HostPinned, id);
        owned.block_id_mapping = event.block_id_mapping;
        events.push(owned);
    }
    Ok(events)
}

/// A worker endpoint in its own runtime, and a router configuration that sends fetch hints.
async fn serving_endpoint(
    policy: &mut tempfile::NamedTempFile,
) -> Result<(Endpoint, KvRouterConfig)> {
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry)?;
    install_router_plugin_registry(registry);
    let drt = DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
        .await?;
    let endpoint = drt
        .namespace("guard-events")?
        .component("worker")?
        .endpoint("generate");
    writeln!(
        policy,
        "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {{shared_cache_multiplier: 0.5}}"
    )?;
    let config = KvRouterConfig {
        router_policy_config: Some(policy.path().display().to_string()),
        router_event_threads: 1,
        skip_initial_worker_wait: true,
        ..Default::default()
    };
    Ok((endpoint, config))
}

fn one_worker() -> Result<HashMap<u64, ModelRuntimeConfig>> {
    let mut worker = ModelRuntimeConfig::default();
    worker.set_engine_specific(
        KV_HINT_TRANSFER_CAPABILITY_KEY,
        KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    )?;
    worker.set_engine_specific(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, "aggregated")?;
    Ok(HashMap::from([(WORKER_ID, worker)]))
}

fn free_address() -> Result<String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(format!("tcp://{}", listener.local_addr()?))
}

fn list(endpoint: &str, incarnation: &str, ids: &[u64]) -> Option<serde_json::Value> {
    Some(serde_json::json!({
        "guard_endpoint": endpoint,
        "guard_incarnation": incarnation,
        "complete_native_ids": ids,
    }))
}

/// Send the list like a running Guard while `lists` holds one, and store `events` over and
/// over like a busy engine, because the producer cannot replay what it did not hear.
async fn feed_producer(
    endpoint: Endpoint,
    events: Vec<RouterEvent>,
    address: String,
    lists: watch::Receiver<Option<serde_json::Value>>,
) -> Result<()> {
    let engine =
        EventPublisher::for_endpoint_id(endpoint.drt(), &endpoint.id(), KV_STATE_EVENT_TOPIC_V2)
            .await?;
    let guard = bind_pub_socket(&address).await?;
    loop {
        engine.publish(&events).await?;
        let list = lists.borrow().clone();
        if let Some(list) = list {
            send_multipart(&guard, vec![rmp_serde::to_vec(&list)?]).await?;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Start a producer, then an engine and a Guard that sends what the returned channel holds.
fn start_guard(
    endpoint: &Endpoint,
    prompt: &[u32],
) -> Result<(
    JoinHandle<Result<()>>,
    JoinHandle<Result<()>>,
    watch::Sender<Option<serde_json::Value>>,
)> {
    let address = free_address()?;
    let producer = tokio::spawn(run_guard_producer(
        endpoint.component().endpoint("guard"),
        serde_json::from_value(serde_json::json!({
            "address": &address,
            "kv_state_endpoint": endpoint.id().to_string(),
            "owner_id": owner_id(4).to_string(),
            "block_size": BLOCK_SIZE,
        }))?,
    ));
    let (guard, lists) = watch::channel(None);
    let events = engine_stores(owner_id(5), prompt)?;
    let sender = tokio::spawn(feed_producer(endpoint.clone(), events, address, lists));
    Ok((producer, sender, guard))
}

/// Put a relay between the Guard's cache owner and the routers that start after this returns.
/// It loses the owner's messages, and counts them, while `lossy` is set.
async fn relay_guard_events(
    endpoint: &Endpoint,
    lossy: watch::Receiver<bool>,
    lost: watch::Sender<usize>,
) -> Result<()> {
    let discovery = endpoint.drt().discovery();
    let publisher_id = loop {
        let sources = DiscoveryQuery::EventSources(EventSourceQuery::all());
        match discovery.list(sources).await?.first() {
            Some(DiscoveryInstance::EventSource { publisher_id, .. }) => break *publisher_id,
            _ => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    };
    let query = EventChannelQuery::endpoint_topic(endpoint.id(), KV_STATE_EVENT_TOPIC_V2);
    let channels = discovery.list(DiscoveryQuery::EventChannels(query)).await?;
    let mut channel = channels
        .into_iter()
        .find(|channel| channel.instance_id() == publisher_id)
        .context("the Guard's cache owner has no event channel")?;
    discovery.unregister(channel.clone()).await?;
    let DiscoveryInstance::EventChannel { transport, .. } = &mut channel else {
        unreachable!();
    };
    let relay = free_address()?;
    let EventTransport::Zmq { endpoint: owner } =
        std::mem::replace(transport, EventTransport::zmq(&relay))
    else {
        anyhow::bail!("the Guard's cache owner does not publish over ZMQ");
    };
    let mut from_owner = connect_sub_socket(&owner, None).await?;
    let to_routers = bind_pub_socket(&relay).await?;
    discovery.register_instance(channel).await?;
    tokio::spawn(async move {
        while let Some(Ok(message)) = from_owner.next().await {
            if *lossy.borrow() {
                lost.send_modify(|lost| *lost += 1);
            } else {
                let _ = send_multipart(&to_routers, multipart_message(message)).await;
            }
        }
    });
    Ok(())
}

#[tokio::test]
async fn router_hints_follow_the_list_of_a_guard() -> Result<()> {
    let mut policy = tempfile::NamedTempFile::new()?;
    let (endpoint, config) = serving_endpoint(&mut policy).await?;
    let (_workers_tx, workers) = watch::channel(one_worker()?);
    let prompt: Vec<u32> = (1000..1257).collect();

    let (producer, sender, guard) = start_guard(&endpoint, &prompt)?;
    let router = start_router(&endpoint, workers.clone(), config.clone()).await?;
    wait_for_fetch(&router, &prompt, GUARD, &[]).await?;

    guard.send(list(GUARD, "1", &NATIVE_IDS))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;

    // A later router recovers the same inventory and then follows it too.
    let late_router = start_router(&endpoint, workers, config).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS).await?;
    let [first, _, third, fourth] = NATIVE_IDS;
    guard.send(list(GUARD, "1", &[first, third, fourth]))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS[..1]).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS[..1]).await?;

    // A restarted Guard's blocks are published again under its new address.
    guard.send(list(GUARD, "1", &NATIVE_IDS))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;
    guard.send(list(RESTARTED_GUARD, "2", &NATIVE_IDS[..2]))?;
    wait_for_fetch(&router, &prompt, RESTARTED_GUARD, &NATIVE_IDS[..2]).await?;

    // A silent Guard loses its hints until it sends again.
    guard.send(None)?;
    wait_for_fetch(&router, &prompt, GUARD, &[]).await?;
    guard.send(list(RESTARTED_GUARD, "2", &NATIVE_IDS[..2]))?;
    wait_for_fetch(&router, &prompt, RESTARTED_GUARD, &NATIVE_IDS[..2]).await?;
    wait_for_fetch(&late_router, &prompt, RESTARTED_GUARD, &NATIVE_IDS[..2]).await?;

    sender.abort();
    endpoint.drt().shutdown();
    tokio::time::timeout(Duration::from_secs(10), producer).await??
}

#[tokio::test]
async fn router_recovers_from_a_lost_last_removal() -> Result<()> {
    let mut policy = tempfile::NamedTempFile::new()?;
    let (endpoint, config) = serving_endpoint(&mut policy).await?;
    let (_workers_tx, workers) = watch::channel(one_worker()?);
    let prompt: Vec<u32> = (1000..1257).collect();

    let (producer, sender, guard) = start_guard(&endpoint, &prompt)?;
    guard.send(list(GUARD, "1", &NATIVE_IDS))?;
    let (lossy, is_lossy) = watch::channel(false);
    let (lost, mut losses) = watch::channel(0);
    relay_guard_events(&endpoint, is_lossy, lost).await?;
    let router = start_router(&endpoint, workers, config).await?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;

    lossy.send(true)?;
    guard.send(list(GUARD, "1", &NATIVE_IDS[..3]))?;
    losses.wait_for(|lost| *lost == 1).await?;
    let removed = Instant::now();
    lossy.send(false)?;
    // The router still hints the block, and nothing changes any more.
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS[..3]).await?;
    let corrected = removed.elapsed();
    assert!(corrected < Duration::from_secs(8), "{corrected:?}");

    sender.abort();
    endpoint.drt().shutdown();
    tokio::time::timeout(Duration::from_secs(10), producer).await??
}
