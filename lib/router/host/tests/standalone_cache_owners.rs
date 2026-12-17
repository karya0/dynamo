// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, ffi::OsStr, io::Write, process::Stdio, sync::Arc, time::Duration};

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use dynamo_kv_events::{
    event::{
        BlockIdMapping, BlockIdMappingUpdate, KV_EVENT_SUBJECT, KvCacheEvent, KvCacheEventData,
        KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
    },
    residency::{ResidencyOwner, StorageTier},
    zmq_wire::{RawKvEvent, ZmqEventNormalizer},
};
use dynamo_kv_hashing::{
    ExternalSequenceBlockHash, LocalBlockHash,
    routing::{BlockHashOptions, compute_block_hash_for_seq},
};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, KvSourceLocationsPayload,
};
use dynamo_kv_indexer::{
    KvIndexerMetrics, KvRouterError, KvTransferCandidateSource, LocalKvIndexer,
    LowerTierQueryOptions, ResidencyOwnerKeyExt, RouterHintSourceMetadata, WorkerKvQueryRequest,
};
use dynamo_kv_router::{config::KvRouterConfig, plugins::RouterPluginRegistry};
use dynamo_kv_state_agent::{
    KvStateAgentSlotConfig, StandaloneCacheOwner, StandaloneCacheOwnerConfig,
};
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
    component::{Endpoint, StartedEndpoint},
    discovery::{DiscoveryInstance, DiscoverySpec, EventScope},
    distributed::DistributedConfig,
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn,
        network::Ingress,
    },
    stream,
    transports::event_plane::EventPublisher,
};
use dynamo_state_sync::{
    indexer::{GuardResidencySnapshot, WorkerKvQueryReply},
    membership::{
        KvEventSource, KvSourceMembershipCoordinator, kv_state_agent::RouterHintAdvertisement,
    },
};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::watch,
};

const BLOCK_SIZE: u32 = 2;
const WORKER_ID: u64 = 7;
const GUARD_A: &str = "tcp://guard-a:9000";
const GUARD_B: &str = "tcp://guard-b:9000";
const RESTARTED_A: &str = "tcp://guard-a-restarted:9000";
const PREFILL_OWNER: &str = "tcp://prefill-owner:9000";
const PROMPT_A: [u32; 5] = [11, 12, 13, 14, 15];
const PROMPT_B: [u32; 5] = [11, 12, 21, 22, 23];
const PROMPT_RESTARTED_A: [u32; 5] = [31, 32, 33, 34, 35];

/// The test-only JSON exchanged with KVCR. The prototype accepts text-only
/// metadata. Extend the fixture schema before sending multimodal metadata.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GuardBlock {
    native_hash: u64,
    routing_hash: u64,
    tokens_hash: u64,
    parent_hash: Option<u64>,
    position: u32,
    mm_extra_info: Option<serde_json::Value>,
}

const BRIDGE_NATIVE_HASHES: [u64; 2] = [1001, 1002];

fn normalized_worker_events(worker: WorkerWithDpRank) -> Result<Vec<RouterEvent>> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let mut events = Vec::new();
    let mut native_parent = None;
    for (position, (tokens, native_hash)) in PROMPT_A
        .chunks_exact(BLOCK_SIZE as usize)
        .zip(BRIDGE_NATIVE_HASHES)
        .enumerate()
    {
        // Model two consecutive vLLM store notifications. The second event
        // starts at a native parent which the stock normalizer must translate.
        let raw: RawKvEvent = serde_json::from_value(serde_json::json!({
            "type": "BlockStored",
            "block_hashes": [native_hash],
            "parent_block_hash": native_parent,
            "token_ids": tokens,
            "block_size": BLOCK_SIZE,
            "medium": "CPU_PINNED",
        }))?;
        let event = normalizer
            .normalize(raw, position as u64, worker)
            .context("normalizer dropped a fixture store")?
            .into_router_event()
            .context("expected worker ownership")?;
        assert_eq!(event.storage_tier, StorageTier::HostPinned);
        events.push(event);
        native_parent = Some(native_hash);
    }
    Ok(events)
}

fn normalized_guard_blocks() -> Result<Vec<GuardBlock>> {
    let mut records = Vec::new();
    for (position, (event, native_hash)) in
        normalized_worker_events(WorkerWithDpRank::new(WORKER_ID, 0))?
            .into_iter()
            .zip(BRIDGE_NATIVE_HASHES)
            .enumerate()
    {
        let KvCacheEventData::Stored(store) = event.event.data else {
            anyhow::bail!("fixture event did not normalize to a store");
        };
        let [block] = store.blocks.as_slice() else {
            anyhow::bail!("expected one normalized block per fixture event");
        };
        let mapping = event.block_id_mapping.context("missing native alias")?;
        let [alias] = mapping.stored.as_slice() else {
            anyhow::bail!("expected one native alias per fixture event");
        };
        assert_eq!(alias.native.0, native_hash);
        assert_eq!(alias.routing, block.block_hash);
        assert_ne!(alias.routing, alias.native);
        ensure!(block.mm_extra_info.is_none(), "text-only fixture required");
        records.push(GuardBlock {
            native_hash: alias.native.0,
            routing_hash: block.block_hash.0,
            tokens_hash: block.tokens_hash.0,
            parent_hash: store.parent_hash.map(|hash| hash.0),
            position: position as u32,
            mm_extra_info: None,
        });
    }
    assert_eq!(records[0].parent_hash, None);
    assert_eq!(records[1].parent_hash, Some(records[0].routing_hash));
    Ok(records)
}

#[test]
#[ignore = "exports the cross-repository KVCR fixture on demand"]
fn export_normalized_guard_metadata() -> Result<()> {
    let path = std::env::var_os("DYNAMO_OWNER_METADATA_OUT")
        .context("set DYNAMO_OWNER_METADATA_OUT to the output JSON path")?;
    serde_json::to_writer_pretty(std::fs::File::create(path)?, &normalized_guard_blocks()?)?;
    Ok(())
}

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
    endpoint: Endpoint,
    serving: &Endpoint,
    cache_owner_id: CacheOwnerId,
    control: &str,
    worker_type: &str,
) -> Result<StandaloneCacheOwner> {
    StandaloneCacheOwner::start(StandaloneCacheOwnerConfig {
        endpoint,
        kv_state_endpoint: serving.id(),
        slot: KvStateAgentSlotConfig {
            cache_owner_id,
            global_dp_rank: 0,
            router_hint_source: RouterHintAdvertisement::new(
                Some(RouterHintSourceMetadata {
                    source_control_endpoint: control.to_owned(),
                    source_incarnation: None,
                    worker_type: worker_type.to_owned(),
                    topology_domains: HashMap::new(),
                }),
                true,
            ),
        },
        kv_block_size: BLOCK_SIZE,
    })
    .await
}

async fn wait_for_indexed_owner(
    router: &KvRouter,
    prompt: &[u32],
    owner: CacheOwnerId,
) -> Result<()> {
    wait_for_owner(router, prompt, owner, true).await
}

async fn wait_for_owner(
    router: &KvRouter,
    prompt: &[u32],
    owner: CacheOwnerId,
    expect_prefix: bool,
) -> Result<()> {
    let owner = ResidencyOwner::cache_owner(owner).compact_key();
    let hashes = compute_block_hash_for_seq(prompt, BLOCK_SIZE, BlockHashOptions::default());
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let matches = router
                .indexer()
                .find_matches_by_tier_ref_with_options(
                    &hashes,
                    LowerTierQueryOptions {
                        retain_kv_transfer_chain: true,
                    },
                )
                .await?;
            if matches.kv_transfer_candidates().is_some_and(|candidates| {
                (!expect_prefix
                    || candidates
                        .owner_prefix_blocks
                        .contains(&(KvTransferCandidateSource::CacheOwner(owner), hashes.len())))
                    && candidates
                        .routing_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.has_router_hint_source(owner))
            }) {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("owner recovery timed out (expect full prefix: {expect_prefix})"))?
}

fn owner_event(owner: CacheOwnerId, data: KvCacheEventData) -> RouterEvent {
    RouterEvent::with_cache_owner(
        0,
        KvCacheEvent {
            event_id: 0,
            dp_rank: 0,
            data,
        },
        StorageTier::HostPinned,
        owner,
    )
}

fn prefix_event(
    owner: CacheOwnerId,
    prompt: &[u32],
    routing: [u64; 2],
    native: [u64; 2],
) -> RouterEvent {
    let tokens_hashes = compute_block_hash_for_seq(prompt, BLOCK_SIZE, BlockHashOptions::default());
    let blocks = routing
        .into_iter()
        .zip(tokens_hashes)
        .map(|(block_hash, tokens_hash)| KvCacheStoredBlockData {
            block_hash: ExternalSequenceBlockHash(block_hash),
            tokens_hash,
            mm_extra_info: None,
        })
        .collect();
    let mut event = owner_event(
        owner,
        KvCacheEventData::Stored(KvCacheStoreData {
            parent_hash: None,
            start_position: None,
            blocks,
        }),
    );
    event.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
        stored: routing
            .into_iter()
            .zip(native)
            .map(|(routing, native)| BlockIdMapping {
                routing: ExternalSequenceBlockHash(routing),
                native: ExternalSequenceBlockHash(native),
            })
            .collect(),
        removed: Vec::new(),
    }));
    event
}

async fn wait_for_fetch(
    router: &KvRouter,
    prompt: &[u32],
    expected: &[(&str, &[u64])],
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
                        if expected.iter().any(|(endpoint, hashes)| {
                            payload.source_control_endpoint == *endpoint
                                && payload
                                    .block_hashes
                                    .iter()
                                    .map(|hash| hash.0)
                                    .eq(hashes.iter().copied())
                        }) {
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
    workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    _policy: tempfile::NamedTempFile,
}

async fn start_router(drt: &DistributedRuntime, endpoint: &Endpoint) -> Result<RouterFixture> {
    start_router_with_source(drt, endpoint, None).await
}

async fn start_router_with_source(
    drt: &DistributedRuntime,
    endpoint: &Endpoint,
    source_worker: Option<u64>,
) -> Result<RouterFixture> {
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
    let mut worker_configs = HashMap::from([(WORKER_ID, worker)]);
    if let Some(source) = source_worker {
        worker_configs.insert(
            source,
            ModelRuntimeConfig {
                enable_local_indexer: true,
                kv_event_publishing_enabled: Some(true),
                ..Default::default()
            },
        );
    }
    let (workers_tx, workers) = watch::channel(worker_configs);
    let membership =
        KvSourceMembershipCoordinator::start(endpoint.id(), workers.clone(), drt.discovery())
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
        workers: workers_tx,
        _policy: policy,
    })
}

#[tokio::test]
#[ignore = "requires confirmed metadata output from the KVCR transfer test"]
async fn fetch_after_guard_metadata_roundtrip() -> Result<()> {
    let path = std::env::var_os("DYNAMO_OWNER_METADATA_IN")
        .context("set DYNAMO_OWNER_METADATA_IN to the confirmed JSON path")?;
    let confirmed: Vec<GuardBlock> = serde_json::from_reader(std::fs::File::open(path)?)?;
    assert_eq!(confirmed, normalized_guard_blocks()?);

    let runtime = Runtime::from_current()?;
    let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local()).await?;
    let namespace = drt.namespace("guard-metadata-roundtrip")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let id = owner_id(4);
    let guard = start_owner(
        namespace.component("guard")?.endpoint("owner"),
        &endpoint,
        id,
        GUARD_A,
        "aggregated",
    )
    .await?;
    assert!(guard.status().attachment.is_none());
    for block in confirmed {
        let routing = ExternalSequenceBlockHash(block.routing_hash);
        let mut event = owner_event(
            id,
            KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: block.parent_hash.map(ExternalSequenceBlockHash),
                start_position: Some(block.position),
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: routing,
                    tokens_hash: LocalBlockHash(block.tokens_hash),
                    mm_extra_info: None,
                }],
            }),
        );
        event.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
            stored: vec![BlockIdMapping {
                native: ExternalSequenceBlockHash(block.native_hash),
                routing,
            }],
            removed: Vec::new(),
        }));
        guard.publish(event).await?;
    }
    let fixture = start_router(&drt, &endpoint).await?;
    wait_for_fetch(
        &fixture.router,
        &PROMPT_A,
        &[(GUARD_A, &BRIDGE_NATIVE_HASHES)],
    )
    .await?;
    wait_for_fetch(
        &fixture.router,
        &PROMPT_B,
        &[(GUARD_A, &BRIDGE_NATIVE_HASHES[..1])],
    )
    .await?;
    guard.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn standalone_owners_recover_and_fetch_independently() -> Result<()> {
    let runtime = Runtime::from_current()?;
    let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local()).await?;
    // The TCP server is process-wide and must outlive both scenarios.
    verify_standalone_owners(&drt)
        .await
        .context("full-metadata owner lifecycle")?;
    verify_residency_only(&drt)
        .await
        .context("native-hash-only owner lifecycle")?;
    if let Some(python) = std::env::var_os("DYNAMO_LIVE_GUARD_PYTHON") {
        verify_live_guard(&drt, &python)
            .await
            .context("live KVCR Guard residency lifecycle")?;
        eprintln!("verified live KVCR Guard residency snapshots against native fetch hints");
    }
    Ok(())
}

async fn verify_standalone_owners(drt: &DistributedRuntime) -> Result<()> {
    let namespace = drt.namespace("standalone-owner-test")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let a_id = owner_id(4);
    let b_id = owner_id(5);
    let a = start_owner(
        namespace.component("guard-a")?.endpoint("owner"),
        &endpoint,
        a_id,
        GUARD_A,
        "aggregated",
    )
    .await?;
    let b = start_owner(
        namespace.component("guard-b")?.endpoint("owner"),
        &endpoint,
        b_id,
        GUARD_B,
        "aggregated",
    )
    .await?;
    assert!(a.status().attachment.is_none());
    assert!(b.status().attachment.is_none());
    // Seed before the router starts so its first fetch requires native recovery.
    a.publish(prefix_event(a_id, &PROMPT_A, [101, 102], [1001, 1002]))
        .await?;
    b.publish(prefix_event(b_id, &PROMPT_B, [101, 103], [2001, 2003]))
        .await?;
    let fixture = start_router(drt, &endpoint).await?;
    let router = &fixture.router;

    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &[1001, 1002])]).await?;
    wait_for_fetch(router, &PROMPT_B, &[(GUARD_B, &[2001, 2003])]).await?;

    // One owner evicts its suffix. The other owner can still serve the shared root.
    let mut remove = owner_event(
        a_id,
        KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![ExternalSequenceBlockHash(102)],
        }),
    );
    remove.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
        stored: Vec::new(),
        removed: vec![ExternalSequenceBlockHash(1002)],
    }));
    a.publish(remove).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &[1001]), (GUARD_B, &[2001])]).await?;
    // Refill the longer prefix so falling back to B proves that A was withdrawn.
    a.publish(prefix_event(a_id, &PROMPT_A, [101, 102], [1001, 1002]))
        .await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &[1001, 1002])]).await?;
    a.shutdown().await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_B, &[2001])]).await?;
    wait_for_fetch(router, &PROMPT_B, &[(GUARD_B, &[2001, 2003])]).await?;

    let restarted = start_owner(
        namespace.component("guard-a-restarted")?.endpoint("owner"),
        &endpoint,
        a_id,
        RESTARTED_A,
        "aggregated",
    )
    .await?;
    assert_ne!(
        restarted.status().identity.publisher_id,
        a.status().identity.publisher_id
    );
    assert!(restarted.status().attachment.is_none());
    restarted
        .publish(prefix_event(
            a_id,
            &PROMPT_RESTARTED_A,
            [104, 105],
            [3004, 3005],
        ))
        .await?;
    wait_for_fetch(router, &PROMPT_RESTARTED_A, &[(RESTARTED_A, &[3004, 3005])]).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_B, &[2001])]).await?;

    let prefill_id = owner_id(6);
    let prefill = start_owner(
        namespace.component("prefill-owner")?.endpoint("owner"),
        &endpoint,
        prefill_id,
        PREFILL_OWNER,
        "prefill",
    )
    .await?;
    prefill
        .publish(prefix_event(
            prefill_id,
            &PROMPT_A,
            [101, 102],
            [4001, 4002],
        ))
        .await?;
    wait_for_indexed_owner(router, &PROMPT_A, prefill_id).await?;
    // This is a router booking with a mock worker config. It checks the hint,
    // without dispatching to an inference worker or performing the transfer.
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_B, &[2001])]).await?;
    prefill.shutdown().await?;
    restarted.shutdown().await?;
    b.shutdown().await?;
    Ok(())
}

const SOURCE_WORKER: WorkerWithDpRank = WorkerWithDpRank {
    worker_id: 8,
    dp_rank: 0,
};

struct WorkerRecovery(Arc<LocalKvIndexer>);

#[async_trait]
impl AsyncEngine<SingleIn<WorkerKvQueryRequest>, ManyOut<WorkerKvQueryReply>, anyhow::Error>
    for WorkerRecovery
{
    async fn generate(
        &self,
        request: SingleIn<WorkerKvQueryRequest>,
    ) -> Result<ManyOut<WorkerKvQueryReply>> {
        let (request, ctx) = request.into_parts();
        assert_eq!(request.worker_id, SOURCE_WORKER.worker_id);
        assert_eq!(request.dp_rank, SOURCE_WORKER.dp_rank);
        let response = self
            .0
            .get_events_in_id_range(request.start_event_id, request.end_event_id)
            .await;
        Ok(ResponseStream::new(
            Box::pin(stream::iter([WorkerKvQueryReply(response)])),
            ctx.context(),
        ))
    }
}

async fn start_source_worker(
    drt: &DistributedRuntime,
    serving: &Endpoint,
) -> Result<(StartedEndpoint, DiscoveryInstance, EventPublisher)> {
    let local = Arc::new(LocalKvIndexer::new(
        drt.child_token(),
        BLOCK_SIZE,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        16,
    ));
    // The source retains a real worker-local index and serves its recovery protocol.
    // The test supplies the source events as a vLLM publisher would.
    for event in normalized_worker_events(SOURCE_WORKER)? {
        local.apply_event_with_buffer(event).await?;
    }
    local.flush_and_wait().await?;
    let recovery = serving
        .component()
        .endpoint("residency_worker_recovery")
        .endpoint_builder()
        .handler(Ingress::for_engine(Arc::new(WorkerRecovery(local)))?)
        .graceful_shutdown(true)
        .start_with_registration()
        .await?;
    let publisher = EventPublisher::for_endpoint_id(drt, &serving.id(), KV_EVENT_SUBJECT).await?;
    let source = KvEventSource {
        kv_state_endpoint: serving.id(),
        worker: SOURCE_WORKER,
        publisher_id: publisher.publisher_id(),
        recovery_target: Some(recovery.instance().clone()),
    };
    let ad = drt
        .discovery()
        .register(DiscoverySpec::EventSource {
            scope: EventScope::Endpoint {
                endpoint: serving.id(),
            },
            topic: KV_EVENT_SUBJECT.to_owned(),
            publisher_id: source.publisher_id,
            metadata: serde_json::to_value(source)?,
        })
        .await?;
    Ok((recovery, ad, publisher))
}

async fn wait_for_source_worker(router: &KvRouter, present: bool) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let events = router.dump_events().await?;
            let source_events = events
                .iter()
                .filter(|event| event.worker_id == SOURCE_WORKER.worker_id);
            let expected = if present {
                BRIDGE_NATIVE_HASHES.into_iter().all(|hash| {
                    source_events.clone().any(|event| {
                        event.block_id_mapping.as_ref().is_some_and(|mapping| {
                            mapping.stored.iter().any(|alias| alias.native.0 == hash)
                        })
                    })
                })
            } else {
                source_events.count() == 0
            };
            if expected {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("source worker residency presence never reached {present}"))?
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GuardReceipt {
    added: Vec<ExternalSequenceBlockHash>,
    removed: Vec<ExternalSequenceBlockHash>,
}

async fn verify_residency_only(drt: &DistributedRuntime) -> Result<()> {
    let receipt = match std::env::var_os("DYNAMO_OWNER_RESIDENCY_IN") {
        Some(path) => serde_json::from_reader(std::fs::File::open(path)?)?,
        None => GuardReceipt {
            added: BRIDGE_NATIVE_HASHES.map(ExternalSequenceBlockHash).to_vec(),
            removed: vec![ExternalSequenceBlockHash(BRIDGE_NATIVE_HASHES[1])],
        },
    };
    let namespace = drt.namespace("residency-only")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let id = owner_id(4);
    let source = ResidencyOwner::worker(SOURCE_WORKER);
    let guard = start_owner(
        namespace.component("guard")?.endpoint("owner"),
        &endpoint,
        id,
        GUARD_A,
        "aggregated",
    )
    .await?;
    let (recovery, ad, publisher) = start_source_worker(drt, &endpoint).await?;

    // Only the source recovery service knows the prefix metadata. The Guard
    // receipt carries just the native hashes. Reannouncement is explicit here;
    // the source metadata is recovered by each new router through Dynamo.
    let first = start_router_with_source(drt, &endpoint, Some(SOURCE_WORKER.worker_id)).await?;
    wait_for_source_worker(&first.router, true).await?;
    wait_for_owner(&first.router, &PROMPT_A, id, false).await?;
    first
        .router
        .indexer()
        .add_cache_owner_residency(source, id, &receipt.added)
        .await?;
    wait_for_indexed_owner(&first.router, &PROMPT_A, id).await?;
    drop(first);

    let fresh = start_router_with_source(drt, &endpoint, Some(SOURCE_WORKER.worker_id)).await?;
    wait_for_source_worker(&fresh.router, true).await?;
    wait_for_owner(&fresh.router, &PROMPT_A, id, false).await?;
    assert!(
        fresh
            .router
            .dump_events()
            .await?
            .iter()
            .all(|event| event.state_source != Some(id))
    );
    // Completion hashes are a set. Reconstruct the chain from the source even
    // when settlement presents the suffix first.
    let reannounced = receipt.added.iter().rev().copied().collect::<Vec<_>>();
    fresh
        .router
        .indexer()
        .add_cache_owner_residency(source, id, &reannounced)
        .await?;
    wait_for_indexed_owner(&fresh.router, &PROMPT_A, id).await?;

    fresh.workers.send_modify(|workers| {
        workers.remove(&SOURCE_WORKER.worker_id);
    });
    drt.discovery().unregister(ad).await?;
    recovery.shutdown().await?;
    drop(publisher);
    wait_for_source_worker(&fresh.router, false).await?;
    wait_for_fetch(
        &fresh.router,
        &PROMPT_A,
        &[(GUARD_A, &BRIDGE_NATIVE_HASHES)],
    )
    .await?;
    fresh
        .router
        .indexer()
        .remove_cache_owner_residency(id, &receipt.removed)
        .await?;
    wait_for_fetch(
        &fresh.router,
        &PROMPT_A,
        &[(GUARD_A, &BRIDGE_NATIVE_HASHES[..1])],
    )
    .await?;
    drop(fresh);

    let cold = start_router(drt, &endpoint).await?;
    let still_resident = receipt
        .added
        .into_iter()
        .filter(|hash| !receipt.removed.contains(hash))
        .collect::<Vec<_>>();
    assert_eq!(
        still_resident,
        [ExternalSequenceBlockHash(BRIDGE_NATIVE_HASHES[0])]
    );
    assert!(matches!(
        cold.router
            .indexer()
            .add_cache_owner_residency(source, id, &still_resident)
            .await,
        Err(KvRouterError::BlockNotFound)
    ));
    wait_for_fetch(&cold.router, &PROMPT_A, &[]).await?;
    guard.shutdown().await?;
    Ok(())
}

struct GuardProcess {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl GuardProcess {
    fn start(
        python: &OsStr,
        guard: &StandaloneCacheOwner,
        source: &StandaloneCacheOwner,
        source_id: CacheOwnerId,
    ) -> Result<Self> {
        let worktree = std::env::var_os("DYNAMO_LIVE_GUARD_KVCR")
            .context("set DYNAMO_LIVE_GUARD_KVCR to the KVCR worktree")?;
        let mut child = Command::new(python)
            .current_dir(&worktree)
            .env("GAAS_LIVE_GUARD", "1")
            .env(
                "GAAS_GUARD_INCARNATION",
                guard.status().identity.publisher_id.to_string(),
            )
            .env("GAAS_SOURCE_ID", source_id.to_string())
            .env(
                "GAAS_SOURCE_INCARNATION",
                source.status().identity.publisher_id.to_string(),
            )
            .args([
                "-m",
                "pytest",
                "-q",
                "-s",
                "tests/unit/test_capacity_guard.py::test_live_residency_snapshots",
            ])
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take().context("missing Guard stdin")?;
        let output = BufReader::new(child.stdout.take().context("missing Guard stdout")?);
        Ok(Self {
            child,
            input,
            output,
        })
    }

    async fn snapshot(&mut self, command: &str) -> Result<String> {
        self.input
            .write_all(format!("{command}\n").as_bytes())
            .await?;
        let mut ignored = Vec::new();
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut line = String::new();
            loop {
                if self.output.read_line(&mut line).await? == 0 {
                    anyhow::bail!("KVCR fixture exited before {command}: {}", ignored.join(""));
                }
                if let Some(snapshot) = line.strip_prefix("GUARD_SNAPSHOT ") {
                    return Ok(snapshot.to_owned());
                }
                ignored.push(std::mem::take(&mut line));
            }
        })
        .await
        .with_context(|| format!("KVCR fixture timed out on {command}: {}", ignored.join("")))?
    }

    async fn stop(mut self) -> Result<()> {
        self.input.write_all(b"stop\n").await?;
        let status = tokio::time::timeout(Duration::from_secs(10), self.child.wait()).await??;
        ensure!(status.success(), "KVCR fixture failed: {status}");
        Ok(())
    }
}

async fn publish_normalized_source(owner: &StandaloneCacheOwner, id: CacheOwnerId) -> Result<()> {
    // A cache owner represents the worker-backed KVCR tier. Its index gets
    // canonical metadata from Dynamo normalization, while the Guard's process
    // receives only the two identities and performs the native-hash copy.
    for event in normalized_worker_events(SOURCE_WORKER)? {
        let mut owned = owner_event(id, event.event.data);
        owned.block_id_mapping = event.block_id_mapping;
        owner.publish(owned).await?;
    }
    Ok(())
}

async fn apply_when_ready(router: &KvRouter, id: CacheOwnerId, snapshot: &str) -> Result<()> {
    let mut last = None;
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match apply_snapshot(router, id, snapshot).await {
                Ok(()) => return Ok(()),
                Err(error) => last = Some(error),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("Guard was never ready for its receipt: {last:?}"))?
}

async fn apply_snapshot(router: &KvRouter, id: CacheOwnerId, snapshot: &str) -> Result<()> {
    let snapshot: GuardResidencySnapshot = serde_json::from_str(snapshot)?;
    router.apply_guard_residency_snapshot(id, snapshot).await
}

async fn wait_for_source_withdrawal(router: &KvRouter, source: CacheOwnerId) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if router
                .dump_events()
                .await?
                .iter()
                .all(|event| event.state_source != Some(source))
            {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .context("source owner was never withdrawn")?
}

async fn verify_live_guard(drt: &DistributedRuntime, python: &OsStr) -> Result<()> {
    let namespace = drt.namespace("live-guard-residency")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let guard_id = owner_id(4);
    let source_id = owner_id(5);
    let guard = start_owner(
        namespace.component("guard")?.endpoint("owner"),
        &endpoint,
        guard_id,
        GUARD_A,
        "aggregated",
    )
    .await?;
    // Keep the source eligible for prefix resolution but ineligible to serve
    // the aggregated request's fetch hint, so the decision proves Guard use.
    let source = start_owner(
        namespace.component("source")?.endpoint("owner"),
        &endpoint,
        source_id,
        PREFILL_OWNER,
        "prefill",
    )
    .await?;
    let mut process = GuardProcess::start(python, &guard, &source, source_id)?;
    // Actual Guard settlement arrives before the router has recovered either
    // owner. Accept the cut when the Guard is ready. Source metadata can
    // arrive later, and the next cut retries the unresolved addition.
    let early = process.snapshot("copy").await?;
    let fixture = start_router(drt, &endpoint).await?;
    let router = &fixture.router;
    apply_when_ready(router, guard_id, &early).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    publish_normalized_source(&source, source_id).await?;
    wait_for_indexed_owner(router, &PROMPT_A, source_id).await?;
    apply_snapshot(router, guard_id, &early).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    let full = process.snapshot("snapshot").await?;
    apply_snapshot(router, guard_id, &full).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &BRIDGE_NATIVE_HASHES)]).await?;

    // Poll an unchanged Guard before the five-second lease ends. It should
    // remain usable beyond the original deadline, then expire if polling stops.
    tokio::time::sleep(Duration::from_millis(2700)).await;
    let full = process.snapshot("snapshot").await?;
    apply_snapshot(router, guard_id, &full).await?;
    tokio::time::sleep(Duration::from_millis(2700)).await;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &BRIDGE_NATIVE_HASHES)]).await?;
    // The original source remains recoverable. The expired sequence still
    // cannot repopulate resident blocks, but a fresh cut can.
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    apply_snapshot(router, guard_id, &full).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    let full = process.snapshot("snapshot").await?;
    apply_snapshot(router, guard_id, &full).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &BRIDGE_NATIVE_HASHES)]).await?;

    source.shutdown().await?;
    wait_for_source_withdrawal(router, source_id).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &BRIDGE_NATIVE_HASHES)]).await?;
    // Deliver a later full snapshot after losing an eviction and a refill. Its
    // retained root must still resolve after the source publisher has departed.
    process.snapshot("remove").await?;
    let skipped = process.snapshot("copy").await?;
    let short = process.snapshot("remove").await?;
    apply_snapshot(router, guard_id, &short).await?;
    apply_snapshot(router, guard_id, &skipped).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &BRIDGE_NATIVE_HASHES[..1])]).await?;

    let replacement = start_owner(
        namespace.component("source-replacement")?.endpoint("owner"),
        &endpoint,
        source_id,
        PREFILL_OWNER,
        "prefill",
    )
    .await?;
    assert_ne!(
        source.status().identity.publisher_id,
        replacement.status().identity.publisher_id
    );
    publish_normalized_source(&replacement, source_id).await?;
    wait_for_indexed_owner(router, &PROMPT_A, source_id).await?;
    let old_source = process.snapshot("copy").await?;
    apply_snapshot(router, guard_id, &old_source).await?;
    wait_for_fetch(router, &PROMPT_A, &[(GUARD_A, &BRIDGE_NATIVE_HASHES[..1])]).await?;

    replacement.shutdown().await?;
    drop(fixture);
    let cold = start_router(drt, &endpoint).await?;
    apply_when_ready(&cold.router, guard_id, &old_source).await?;
    wait_for_fetch(&cold.router, &PROMPT_A, &[]).await?;

    guard.shutdown().await?;
    let restarted = start_owner(
        namespace.component("restarted-guard")?.endpoint("owner"),
        &endpoint,
        guard_id,
        RESTARTED_A,
        "aggregated",
    )
    .await?;
    assert_ne!(
        guard.status().identity.publisher_id,
        restarted.status().identity.publisher_id
    );
    let mut restarted_process = GuardProcess::start(python, &restarted, &replacement, source_id)?;
    let empty = restarted_process.snapshot("snapshot").await?;
    apply_when_ready(&cold.router, guard_id, &empty).await?;
    assert!(
        apply_snapshot(&cold.router, guard_id, &old_source)
            .await
            .is_err()
    );
    restarted.shutdown().await?;
    restarted_process.stop().await?;
    process.stop().await?;
    Ok(())
}
