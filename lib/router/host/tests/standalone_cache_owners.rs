// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, io::Write, time::Duration};

use anyhow::{Context, Result};
use dynamo_kv_events::{
    event::RouterEvent,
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
use dynamo_state_sync::{
    indexer::{GuardResidencyPrefix, GuardResidencySnapshot},
    membership::{KvSourceMembershipCoordinator, kv_state_agent::RouterHintAdvertisement},
};
use tokio::sync::watch;

const BLOCK_SIZE: u32 = 2;
const WORKER_ID: u64 = 7;
const GUARD_INCARNATION: &str = "guard-test-incarnation";
const GUARD_A: &str = "tcp://guard-a:9000";
const RESTARTED_A: &str = "tcp://guard-a-restarted:9000";
const PREFILL_OWNER: &str = "tcp://prefill-owner:9000";
const PROMPT_A: [u32; 5] = [11, 12, 13, 14, 15];
const SOURCE_NATIVE_HASHES: [u64; 2] = [1001, 1002];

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
                    source_incarnation: (worker_type == WorkerType::Aggregated)
                        .then(|| GUARD_INCARNATION.into()),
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

async fn wait_for_fetch(router: &KvRouter, prompt: &[u32], expected: &[u64]) -> Result<()> {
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
                            assert_eq!(action.payload["source_incarnation"], GUARD_INCARNATION);
                            return Ok(());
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
    verify_guard_snapshots(&drt).await
}

fn normalized_source_event(id: CacheOwnerId) -> Result<RouterEvent> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let raw: RawKvEvent = serde_json::from_value(serde_json::json!({
        "type": "BlockStored",
        "block_hashes": SOURCE_NATIVE_HASHES,
        "parent_block_hash": null,
        "token_ids": &PROMPT_A[..4],
        "block_size": BLOCK_SIZE,
        "medium": "CPU_PINNED",
    }))?;
    let worker = WorkerWithDpRank::new(WORKER_ID, 0);
    let event = normalizer
        .normalize(raw, 0, worker)
        .context("normalizer dropped source prefix")?
        .into_router_event()
        .context("expected worker ownership")?;
    let mut owned = RouterEvent::with_cache_owner(0, event.event, StorageTier::HostPinned, id);
    owned.block_id_mapping = event.block_id_mapping;
    Ok(owned)
}

async fn apply_when_ready(
    router: &KvRouter,
    owner: CacheOwnerId,
    publisher: u64,
    cut: impl Fn() -> GuardResidencySnapshot,
) -> Result<()> {
    let mut last = None;
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match router
                .apply_guard_residency_snapshot(owner, publisher, cut())
                .await
            {
                Ok(()) => return,
                Err(error) => last = Some(error),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("Guard was never ready for its receipt: {last:?}"))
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

async fn verify_guard_snapshots(drt: &DistributedRuntime) -> Result<()> {
    let namespace = drt.namespace("guard-snapshots")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let guard_id = owner_id(4);
    let source_id = owner_id(5);
    let guard = start_owner(
        &endpoint,
        "guard",
        guard_id,
        GUARD_A,
        WorkerType::Aggregated,
    )
    .await?;
    // Keep the source eligible for prefix resolution but ineligible to serve
    // the aggregated request's fetch hint, so the decision proves Guard use.
    let source = start_owner(
        &endpoint,
        "source",
        source_id,
        PREFILL_OWNER,
        WorkerType::Prefill,
    )
    .await?;
    let publisher = guard.status().identity.publisher_id;
    let source_publisher = source.status().identity.publisher_id;
    let cut = |sequence, blocks| GuardResidencySnapshot {
        guard_incarnation: GUARD_INCARNATION.to_string(),
        sequence,
        sources: vec![GuardResidencyPrefix {
            source_id: source_id.to_string(),
            source_incarnation: source_publisher.to_string(),
            hashes: SOURCE_NATIVE_HASHES[..blocks]
                .iter()
                .copied()
                .map(ExternalSequenceBlockHash)
                .collect(),
        }],
    };
    let fixture = start_router(&endpoint).await?;
    let router = &fixture.router;
    let apply = |sequence, blocks| {
        router.apply_guard_residency_snapshot(guard_id, publisher, cut(sequence, blocks))
    };
    let full = &SOURCE_NATIVE_HASHES;
    let root = &SOURCE_NATIVE_HASHES[..1];

    // The receipt can arrive before source metadata. The same sequence cannot
    // retry the unresolved addition once the source has recovered.
    apply_when_ready(router, guard_id, publisher, || cut(1, 2)).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    assert!(source.status().attachment.is_none());
    assert!(
        source
            .publish(normalized_source_event(guard_id)?)
            .await
            .is_err()
    );
    source.publish(normalized_source_event(source_id)?).await?;
    wait_for_source(router, source_id, true).await?;
    apply(1, 2).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    apply(2, 2).await?;
    wait_for_fetch(router, &PROMPT_A, full).await?;

    // An unchanged newer cut renews the lease. After expiry, only another
    // newer cut can repopulate the prefix.
    tokio::time::sleep(Duration::from_millis(2700)).await;
    apply(3, 2).await?;
    tokio::time::sleep(Duration::from_millis(2700)).await;
    wait_for_fetch(router, &PROMPT_A, full).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    apply(3, 2).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    apply(4, 2).await?;
    wait_for_fetch(router, &PROMPT_A, full).await?;

    source.shutdown().await?;
    wait_for_source(router, source_id, false).await?;
    wait_for_fetch(router, &PROMPT_A, full).await?;
    apply(7, 1).await?;
    apply(6, 2).await?;
    wait_for_fetch(router, &PROMPT_A, root).await?;

    let replacement = start_owner(
        &endpoint,
        "source-replacement",
        source_id,
        PREFILL_OWNER,
        WorkerType::Prefill,
    )
    .await?;
    assert_ne!(source_publisher, replacement.status().identity.publisher_id);
    replacement
        .publish(normalized_source_event(source_id)?)
        .await?;
    wait_for_source(router, source_id, true).await?;
    apply(8, 2).await?;
    wait_for_fetch(router, &PROMPT_A, root).await?;

    let recovered = start_router(&endpoint).await?;
    wait_for_source(&recovered.router, source_id, true).await?;
    replacement.shutdown().await?;
    let cold = start_router(&endpoint).await?;
    let cold = &cold.router;
    apply_when_ready(cold, guard_id, publisher, || cut(8, 2)).await?;
    wait_for_fetch(cold, &PROMPT_A, &[]).await?;

    guard.shutdown().await?;
    let restarted = start_owner(
        &endpoint,
        "restarted-guard",
        guard_id,
        RESTARTED_A,
        WorkerType::Aggregated,
    )
    .await?;
    let restarted_publisher = restarted.status().identity.publisher_id;
    assert_ne!(publisher, restarted_publisher);
    apply_when_ready(cold, guard_id, restarted_publisher, || {
        GuardResidencySnapshot {
            guard_incarnation: "restarted-guard".into(),
            sequence: 1,
            sources: vec![],
        }
    })
    .await?;
    assert!(
        cold.apply_guard_residency_snapshot(guard_id, publisher, cut(8, 2))
            .await
            .is_err()
    );
    restarted.shutdown().await?;
    Ok(())
}
