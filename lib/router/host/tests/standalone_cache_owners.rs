// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, io::Write, time::Duration};

use anyhow::{Context, Result};
use dynamo_kv_events::{
    event::{BlockIdMappingUpdate, KvCacheEvent, KvCacheEventData, KvCacheRemoveData, RouterEvent},
    residency::StorageTier,
    zmq_wire::{RawKvEvent, ZmqEventNormalizer},
};
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, KvSourceLocationsPayload,
};
use dynamo_kv_indexer::RouterHintSourceMetadata;
use dynamo_kv_router::{config::KvRouterConfig, plugins::RouterPluginRegistry};
use dynamo_kv_state_agent::{KvStateAgentSlotConfig, StandaloneCacheOwner};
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
    traits::DistributedRuntimeProvider,
};
use dynamo_state_sync::membership::{
    KvSourceMembershipCoordinator, kv_state_agent::RouterHintAdvertisement,
};
use tokio::sync::watch;

const BLOCK_SIZE: u32 = 64;
const WORKER_ID: u64 = 7;
const GUARD_INCARNATION: &str = "guard-test-incarnation";
const GUARD_A: &str = "tcp://guard-a:9000";
const PREFILL_OWNER: &str = "tcp://prefill-owner:9000";
const SOURCE_NATIVE_HASHES: [u64; 4] = [
    8498126366148878364,
    320462051779686362,
    6673584948444819451,
    10944118617442981928,
];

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

async fn start_owner(
    serving: &Endpoint,
    name: &str,
    cache_owner_id: CacheOwnerId,
    control: &str,
    worker_type: WorkerType,
    incarnation: Option<&str>,
) -> Result<StandaloneCacheOwner> {
    StandaloneCacheOwner::start(
        serving
            .component()
            .namespace()
            .component(name)?
            .endpoint("owner"),
        serving.id(),
        KvStateAgentSlotConfig {
            cache_owner_id,
            global_dp_rank: 0,
            router_hint_source: RouterHintAdvertisement::new(
                Some(RouterHintSourceMetadata {
                    source_control_endpoint: control.to_owned(),
                    source_incarnation: incarnation.map(str::to_owned),
                    worker_type: worker_type.to_string(),
                    topology_domains: HashMap::new(),
                }),
                true,
            ),
        },
        BLOCK_SIZE,
    )
    .await
}

async fn wait_for_fetch(
    router: &KvRouter,
    prompt: &[u32],
    expected: &[u64],
    incarnation: &str,
) -> Result<()> {
    let mut last = String::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        for attempt in 0u64.. {
            let id = format!("standalone-fetch-{attempt}");
            let decision = router
                .find_best_match_details_with_policy_class(
                    Some(&id),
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
                .await;
            match decision {
                Ok(FindBestMatchOutcome::Routed {
                    worker, kv_hint, ..
                }) => {
                    router.free(&id).await?;
                    assert_eq!(worker, WorkerWithDpRank::new(WORKER_ID, 0));
                    last = format!("{kv_hint:?}");
                    if expected.is_empty() && kv_hint.is_none() {
                        return Ok(());
                    }
                    if let Some(hint) = kv_hint {
                        assert_eq!(hint.actions.len(), 1);
                        let action = &hint.actions[0];
                        assert_eq!(action.action_type, "kv.fetch");
                        assert_eq!(action.action_version, "1.0");
                        let payload: KvSourceLocationsPayload =
                            serde_json::from_value(serde_json::to_value(&action.payload)?)?;
                        if !expected.is_empty()
                            && payload.source_control_endpoint == GUARD_A
                            && payload
                                .block_hashes
                                .iter()
                                .map(|hash| hash.0)
                                .eq(expected.iter().copied())
                        {
                            if action.payload["source_incarnation"] == incarnation {
                                return Ok(());
                            }
                        }
                    }
                }
                Ok(FindBestMatchOutcome::QueueRejected { .. }) => {
                    anyhow::bail!("the test request was rejected")
                }
                Err(error) => last = error.to_string(),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        unreachable!()
    })
    .await
    .with_context(|| {
        format!("expected a fetch matching {expected:?} for {prompt:?}, observed {last}")
    })?
}

struct RouterFixture {
    router: KvRouter,
    _workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    _policy: tempfile::NamedTempFile,
}

async fn start_router(endpoint: &Endpoint) -> Result<RouterFixture> {
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry)?;
    // Every router in this binary installs the same built-in registry.
    install_router_plugin_registry(registry);
    let mut policy = tempfile::NamedTempFile::new()?;
    writeln!(
        policy,
        "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {{shared_cache_multiplier: 0.5}}"
    )?;

    let mut worker = ModelRuntimeConfig::default();
    worker.set_engine_specific(
        KV_HINT_TRANSFER_CAPABILITY_KEY,
        KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    )?;
    worker.set_engine_specific(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, "aggregated")?;
    let (_workers_tx, workers) = watch::channel(HashMap::from([(WORKER_ID, worker)]));
    let membership = KvSourceMembershipCoordinator::start(
        endpoint.id(),
        workers.clone(),
        endpoint.drt().discovery(),
    )
    .subscribe();
    let client = endpoint.client().await?;
    let router = KvRouter::new_with_worker_role(
        endpoint.clone(),
        client,
        workers,
        Some(membership),
        BLOCK_SIZE,
        SelectionPolicySource::Registry,
        Some(KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            router_event_threads: 1,
            skip_initial_worker_wait: true,
            ..Default::default()
        }),
        None,
        Some(WorkerType::Aggregated),
        "aggregated",
        None,
        0,
        None,
        None,
    )
    .await?;
    Ok(RouterFixture {
        router,
        _workers: _workers_tx,
        _policy: policy,
    })
}

#[tokio::test]
async fn standalone_guard_recovers_and_hints_only_its_current_inventory() -> Result<()> {
    let drt = DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
        .await?;
    let namespace = drt.namespace("guard-events")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let guard_id = owner_id(4);
    let source_id = owner_id(5);
    let prompt: Vec<u32> = (1000..1257).collect();
    let guard = start_owner(
        &endpoint,
        "guard",
        guard_id,
        GUARD_A,
        WorkerType::Aggregated,
        Some(GUARD_INCARNATION),
    )
    .await?;
    let original_publisher = guard.status().identity.publisher_id;
    let source = start_owner(
        &endpoint,
        "source",
        source_id,
        PREFILL_OWNER,
        WorkerType::Prefill,
        None,
    )
    .await?;
    let fixture = start_router(&endpoint).await?;
    for event in normalized_source_events(source_id, &prompt)? {
        source.publish(event).await?;
    }
    wait_for_source(&fixture.router, source_id, true).await?;
    wait_for_fetch(&fixture.router, &prompt, &[], GUARD_INCARNATION).await?;
    let wrong_owner = normalized_source_events(source_id, &prompt)?.remove(0);
    assert!(guard.publish(wrong_owner).await.is_err());
    let guard_stores = normalized_source_events(guard_id, &prompt)?;
    for event in guard_stores.iter().cloned() {
        guard.publish(event).await?;
    }
    wait_for_fetch(
        &fixture.router,
        &prompt,
        &SOURCE_NATIVE_HASHES,
        GUARD_INCARNATION,
    )
    .await?;

    source.shutdown().await?;
    wait_for_source(&fixture.router, source_id, false).await?;
    let recovered = start_router(&endpoint).await?;
    wait_for_fetch(
        &recovered.router,
        &prompt,
        &SOURCE_NATIVE_HASHES,
        GUARD_INCARNATION,
    )
    .await?;

    let alias = guard_stores[1]
        .block_id_mapping
        .as_ref()
        .context("expected native IDs")?
        .stored[0];
    let mut removed = RouterEvent::with_cache_owner(
        0,
        KvCacheEvent {
            event_id: 0,
            dp_rank: 0,
            data: KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![alias.routing],
            }),
        },
        StorageTier::HostPinned,
        guard_id,
    );
    removed.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
        stored: Vec::new(),
        removed: vec![ExternalSequenceBlockHash(SOURCE_NATIVE_HASHES[1])],
    }));
    guard.publish(removed).await?;
    wait_for_fetch(
        &recovered.router,
        &prompt,
        &SOURCE_NATIVE_HASHES[..1],
        GUARD_INCARNATION,
    )
    .await?;
    guard.shutdown().await?;
    wait_for_fetch(&recovered.router, &prompt, &[], GUARD_INCARNATION).await?;

    let restarted_incarnation = "restarted-guard";
    let restarted = start_owner(
        &endpoint,
        "restarted",
        guard_id,
        GUARD_A,
        WorkerType::Aggregated,
        Some(restarted_incarnation),
    )
    .await?;
    assert_ne!(restarted.status().identity.publisher_id, original_publisher);
    for event in guard_stores {
        restarted.publish(event).await?;
    }
    wait_for_fetch(
        &recovered.router,
        &prompt,
        &SOURCE_NATIVE_HASHES,
        restarted_incarnation,
    )
    .await?;
    restarted.shutdown().await?;
    Ok(())
}

/// Reconstruct the fields used by the normalizer from the four r24 Store rows.
fn normalized_source_events(id: CacheOwnerId, prompt: &[u32]) -> Result<Vec<RouterEvent>> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let worker = WorkerWithDpRank::new(WORKER_ID, 0);
    let mut events = Vec::new();
    for (index, hash) in SOURCE_NATIVE_HASHES.into_iter().enumerate() {
        let start = index * BLOCK_SIZE as usize;
        let raw: RawKvEvent = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [hash],
            "parent_block_hash": index.checked_sub(1).map(|parent| SOURCE_NATIVE_HASHES[parent]),
            "token_ids": &prompt[start..start + BLOCK_SIZE as usize],
            "block_size": BLOCK_SIZE, "medium": "CPU", "group_idx": 0,
            "kv_cache_spec_kind": "full_attention", "ownership": "kvcr",
        }))?;
        let event = normalizer
            .normalize(raw, index as u64, worker)
            .context("normalizer dropped r24 row")?;
        let mut owned = RouterEvent::with_cache_owner(0, event.event, StorageTier::HostPinned, id);
        owned.block_id_mapping = event.block_id_mapping;
        events.push(owned);
    }
    Ok(events)
}

async fn wait_for_source(router: &KvRouter, source: CacheOwnerId, present: bool) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if present
                == router
                    .dump_events()
                    .await?
                    .iter()
                    .any(|event| event.state_source == Some(source))
            {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("source owner presence never reached {present}"))?
}
