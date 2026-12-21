// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, io::Write, time::Duration};

use anyhow::{Context, Result};
use dynamo_kv_events::{
    event::{BlockIdMappingUpdate, KvCacheEventData, KvCacheRemoveData, RouterEvent},
    residency::StorageTier,
    zmq_wire::{RawKvEvent, ZmqEventNormalizer},
};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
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
const INCARNATION: &str = "guard-test-incarnation";
const GUARD_A: &str = "tcp://guard-a:9000";
const NATIVE_IDS: [u64; 4] = [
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
    cache_owner_id: CacheOwnerId,
    incarnation: &str,
) -> Result<StandaloneCacheOwner> {
    StandaloneCacheOwner::start(
        serving.component().endpoint("guard"),
        serving.id(),
        KvStateAgentSlotConfig {
            cache_owner_id,
            global_dp_rank: 0,
            router_hint_source: RouterHintAdvertisement::new(
                Some(RouterHintSourceMetadata {
                    source_control_endpoint: GUARD_A.into(),
                    source_incarnation: Some(incarnation.into()),
                    worker_type: WorkerType::Aggregated.to_string(),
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
            if expected.is_empty() && kv_hint.is_none() {
                return Ok(());
            }
            if let Some(hint) = kv_hint {
                let action = &hint.actions[0];
                if action.action_type == "kv.fetch"
                    && action.payload["source_control_endpoint"] == GUARD_A
                    && action.payload["source_incarnation"] == incarnation
                    && action.payload["block_hashes"] == serde_json::json!(expected)
                {
                    return Ok(());
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("expected Guard blocks {expected:?} from {incarnation}"))?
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
    Ok(KvRouter::new_with_worker_role(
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
    .await?)
}

#[tokio::test]
async fn standalone_guard_recovers_and_hints_only_its_current_inventory() -> Result<()> {
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry)?;
    install_router_plugin_registry(registry);
    let drt = DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
        .await?;
    let namespace = drt.namespace("guard-events")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let mut policy = tempfile::NamedTempFile::new()?;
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
    let mut worker = ModelRuntimeConfig::default();
    worker.set_engine_specific(
        KV_HINT_TRANSFER_CAPABILITY_KEY,
        KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    )?;
    worker.set_engine_specific(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, "aggregated")?;
    let (_workers_tx, workers) = watch::channel(HashMap::from([(WORKER_ID, worker)]));
    let guard_id = owner_id(4);
    let prompt: Vec<u32> = (1000..1257).collect();
    let guard = start_owner(&endpoint, guard_id, INCARNATION).await?;
    let original_publisher = guard.status().identity.publisher_id;
    let router = start_router(&endpoint, workers.clone(), config.clone()).await?;
    let guard_stores = normalized_source_events(guard_id, &prompt)?;
    let mut wrong_owner = guard_stores[0].clone();
    wrong_owner.state_source = Some(owner_id(5));
    assert!(guard.publish(wrong_owner).await.is_err());
    for event in guard_stores.iter().cloned() {
        guard.publish(event).await?;
    }
    wait_for_fetch(&router, &prompt, &NATIVE_IDS, INCARNATION).await?;

    let recovered = start_router(&endpoint, workers, config).await?;
    wait_for_fetch(&recovered, &prompt, &NATIVE_IDS, INCARNATION).await?;

    let mut removed = guard_stores[1].clone();
    let alias = removed
        .block_id_mapping
        .as_ref()
        .context("expected native IDs")?
        .stored[0];
    removed.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
        block_hashes: vec![alias.routing],
    });
    removed.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
        stored: Vec::new(),
        removed: vec![alias.native],
    }));
    guard.publish(removed).await?;
    wait_for_fetch(&recovered, &prompt, &NATIVE_IDS[..1], INCARNATION).await?;
    guard.shutdown().await?;
    wait_for_fetch(&recovered, &prompt, &[], INCARNATION).await?;

    let next_incarnation = "restarted-guard";
    let restarted = start_owner(&endpoint, guard_id, next_incarnation).await?;
    assert_ne!(restarted.status().identity.publisher_id, original_publisher);
    for event in guard_stores {
        restarted.publish(event).await?;
    }
    wait_for_fetch(&recovered, &prompt, &NATIVE_IDS, next_incarnation).await?;
    restarted.shutdown().await?;
    Ok(())
}

/// Reconstruct the fields used by the normalizer from the four r24 Store rows.
fn normalized_source_events(id: CacheOwnerId, prompt: &[u32]) -> Result<Vec<RouterEvent>> {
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
            .map_err(|reason| anyhow::anyhow!("normalizer rejected r24 row: {reason:?}"))?;
        let event = normalizer
            .normalize_preprocessed(raw, index as u64, worker)
            .context("normalizer dropped r24 row")?;
        let mut owned = RouterEvent::with_cache_owner(0, event.event, StorageTier::HostPinned, id);
        owned.block_id_mapping = event.block_id_mapping;
        events.push(owned);
    }
    Ok(events)
}
