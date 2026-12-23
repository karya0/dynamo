// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A router hints blocks held by a cache owner that has no engine, such as a KVCR Guard.

use std::{collections::HashMap, io::Write, path::PathBuf, time::Duration};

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
    DistributedRuntime, Runtime, component::Endpoint, distributed::DistributedConfig,
    traits::DistributedRuntimeProvider, transports::event_plane::EventPublisher,
};
use dynamo_state_sync::membership::{
    KvSourceMembershipCoordinator, kv_state_agent::KV_STATE_EVENT_TOPIC_V2,
};
use tokio::sync::watch;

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

/// Rewrite the feed like a running Guard while `cut` holds a list, and store `events` over and
/// over like a busy engine, because the producer cannot replay what it did not hear.
async fn feed_producer(
    endpoint: Endpoint,
    events: Vec<RouterEvent>,
    feed: PathBuf,
    cut: watch::Receiver<Option<serde_json::Value>>,
) -> Result<()> {
    let engine =
        EventPublisher::for_endpoint_id(endpoint.drt(), &endpoint.id(), KV_STATE_EVENT_TOPIC_V2)
            .await?;
    let temporary = feed.with_extension("tmp");
    loop {
        engine.publish(&events).await?;
        let list = cut.borrow().clone();
        if let Some(list) = list {
            std::fs::write(&temporary, list.to_string())?;
            std::fs::rename(&temporary, &feed)?;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test]
async fn router_hints_follow_the_residency_feed_of_a_guard() -> Result<()> {
    let mut policy = tempfile::NamedTempFile::new()?;
    let (endpoint, config) = serving_endpoint(&mut policy).await?;
    let (_workers_tx, workers) = watch::channel(one_worker()?);
    let prompt: Vec<u32> = (1000..1257).collect();
    let directory = tempfile::tempdir()?;
    let feed = directory.path().join("feed.json");
    let cut = |endpoint: &str, incarnation: &str, ids: &[u64]| {
        Some(serde_json::json!({
            "guard_endpoint": endpoint,
            "guard_incarnation": incarnation,
            "complete_native_ids": ids,
        }))
    };

    // The producer starts before the Guard has written a feed.
    let producer = tokio::spawn(run_guard_producer(
        endpoint.component().endpoint("guard"),
        serde_json::from_value(serde_json::json!({
            "copy_feed": &feed,
            "kv_state_endpoint": endpoint.id().to_string(),
            "owner_id": owner_id(4).to_string(),
            "block_size": BLOCK_SIZE,
        }))?,
    ));
    let (guard, cuts) = watch::channel(None);
    let events = engine_stores(owner_id(5), &prompt)?;
    let writer = tokio::spawn(feed_producer(endpoint.clone(), events, feed, cuts));
    let router = start_router(&endpoint, workers.clone(), config.clone()).await?;
    wait_for_fetch(&router, &prompt, GUARD, &[]).await?;

    guard.send(cut(GUARD, "1", &NATIVE_IDS))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;

    // A later router recovers the same inventory and then follows it too.
    let late_router = start_router(&endpoint, workers, config).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS).await?;
    let [first, _, third, fourth] = NATIVE_IDS;
    guard.send(cut(GUARD, "1", &[first, third, fourth]))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS[..1]).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS[..1]).await?;

    // A restarted Guard's blocks are published again under its new address.
    guard.send(cut(GUARD, "1", &NATIVE_IDS))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;
    guard.send(cut(RESTARTED_GUARD, "2", &NATIVE_IDS[..2]))?;
    wait_for_fetch(&router, &prompt, RESTARTED_GUARD, &NATIVE_IDS[..2]).await?;

    // A Guard that stops writing loses its hints until it writes again.
    guard.send(None)?;
    wait_for_fetch(&router, &prompt, GUARD, &[]).await?;
    guard.send(cut(RESTARTED_GUARD, "2", &NATIVE_IDS[..2]))?;
    wait_for_fetch(&router, &prompt, RESTARTED_GUARD, &NATIVE_IDS[..2]).await?;
    wait_for_fetch(&late_router, &prompt, RESTARTED_GUARD, &NATIVE_IDS[..2]).await?;

    writer.abort();
    endpoint.drt().shutdown();
    tokio::time::timeout(Duration::from_secs(10), producer).await??
}

// TEMPORARY: a 16,384-block feed with the router already running.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn router_hints_every_block_of_a_full_guard() -> Result<()> {
    dynamo_runtime::logging::init();
    const BLOCKS: usize = 16_384;
    let mut policy = tempfile::NamedTempFile::new()?;
    let (endpoint, config) = serving_endpoint(&mut policy).await?;
    let (_workers_tx, workers) = watch::channel(one_worker()?);
    let prompt: Vec<u32> = (1000..1000 + (BLOCKS as u32) * BLOCK_SIZE + 1).collect();
    let ids: Vec<u64> = (101..101 + BLOCKS as u64).collect();
    let directory = tempfile::tempdir()?;
    let feed = directory.path().join("feed.json");

    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let worker = WorkerWithDpRank::new(WORKER_ID, 0);
    let mut events = Vec::new();
    for (index, hash) in ids.iter().copied().enumerate() {
        let start = index * BLOCK_SIZE as usize;
        let raw: RawKvEvent = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [hash],
            "parent_block_hash": index.checked_sub(1).map(|parent| ids[parent]),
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
        let mut owned =
            RouterEvent::with_cache_owner(0, event.event, StorageTier::HostPinned, owner_id(5));
        owned.block_id_mapping = event.block_id_mapping;
        events.push(owned);
    }

    let producer = tokio::spawn(run_guard_producer(
        endpoint.component().endpoint("guard"),
        serde_json::from_value(serde_json::json!({
            "copy_feed": &feed,
            "kv_state_endpoint": endpoint.id().to_string(),
            "owner_id": owner_id(4).to_string(),
            "block_size": BLOCK_SIZE,
        }))?,
    ));
    let router = start_router(&endpoint, workers, config).await?;
    let engine =
        EventPublisher::for_endpoint_id(endpoint.drt(), &endpoint.id(), KV_STATE_EVENT_TOPIC_V2)
            .await?;
    for _ in 0..3 {
        tokio::time::sleep(Duration::from_secs(1)).await;
        for chunk in events.chunks(512) {
            engine.publish(&chunk.to_vec()).await?;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    tokio::time::sleep(Duration::from_secs(2)).await;

    let list = serde_json::json!({
        "guard_endpoint": GUARD, "guard_incarnation": "1", "complete_native_ids": ids,
    })
    .to_string();
    let temporary = feed.with_extension("tmp");
    let writer_feed = feed.clone();
    let writer = tokio::spawn(async move {
        loop {
            std::fs::write(&temporary, &list).unwrap();
            std::fs::rename(&temporary, &writer_feed).unwrap();
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });

    let started = std::time::Instant::now();
    let mut hinted = 0;
    let mut reported = usize::MAX;
    while hinted < BLOCKS && started.elapsed() < Duration::from_secs(90) {
        let decision = router
            .find_best_match_details_with_policy_class(
                Some("guard-fetch"),
                &prompt,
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
        hinted = kv_hint.map_or(0, |hint| {
            hint.actions[0].payload["block_hashes"]
                .as_array()
                .map_or(0, Vec::len)
        });
        if hinted != reported {
            eprintln!("LARGE t={:?} hinted={hinted}", started.elapsed());
            reported = hinted;
        }
        if producer.is_finished() {
            eprintln!("LARGE producer ended by t={:?}", started.elapsed());
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    eprintln!("LARGE end t={:?} hinted={hinted} of {BLOCKS}", started.elapsed());

    writer.abort();
    endpoint.drt().shutdown();
    tokio::time::timeout(Duration::from_secs(10), producer).await???;
    anyhow::ensure!(hinted == BLOCKS, "only {hinted} of {BLOCKS} blocks are hinted");
    Ok(())
}
