// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, io::Write, sync::Arc, time::Duration};

use anyhow::{Context, Result};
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
    ExternalSequenceBlockHash,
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
    traits::DistributedRuntimeProvider,
    transports::event_plane::EventPublisher,
};
use dynamo_state_sync::{
    indexer::{GuardResidencyPrefix, GuardResidencySnapshot, WorkerKvQueryReply},
    membership::{
        KvEventSource, KvSourceMembershipCoordinator, kv_state_agent::RouterHintAdvertisement,
    },
};
use tokio::sync::watch;

const BLOCK_SIZE: u32 = 2;
const WORKER_ID: u64 = 7;
const GUARD_A: &str = "tcp://guard-a:9000";
const GUARD_B: &str = "tcp://guard-b:9000";
const RESTARTED_A: &str = "tcp://guard-a-restarted:9000";
const PREFILL_OWNER: &str = "tcp://prefill-owner:9000";
const PROMPT_A: [u32; 5] = [11, 12, 13, 14, 15];
const PROMPT_B: [u32; 5] = [11, 12, 21, 22, 23];
const PROMPT_RESTARTED_A: [u32; 5] = [31, 32, 33, 34, 35];

const SOURCE_NATIVE_HASHES: [u64; 2] = [1001, 1002];

fn normalized_worker_events(worker: WorkerWithDpRank) -> Result<Vec<RouterEvent>> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let mut events = Vec::new();
    let mut native_parent = None;
    for (position, (tokens, native_hash)) in PROMPT_A
        .chunks_exact(BLOCK_SIZE as usize)
        .zip(SOURCE_NATIVE_HASHES)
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
    StandaloneCacheOwner::start(StandaloneCacheOwnerConfig {
        endpoint: serving
            .component()
            .namespace()
            .component(name)?
            .endpoint("owner"),
        kv_state_endpoint: serving.id(),
        slot: KvStateAgentSlotConfig {
            cache_owner_id,
            global_dp_rank: 0,
            router_hint_source: RouterHintAdvertisement::new(
                Some(RouterHintSourceMetadata {
                    source_control_endpoint: control.to_owned(),
                    source_incarnation: None,
                    worker_type: worker_type.to_string(),
                    topology_domains: HashMap::new(),
                }),
                true,
            ),
        },
        kv_block_size: BLOCK_SIZE,
    })
    .await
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

async fn start_router(endpoint: &Endpoint, with_source_worker: bool) -> Result<RouterFixture> {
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
    if with_source_worker {
        worker_configs.insert(
            SOURCE_WORKER.worker_id,
            ModelRuntimeConfig {
                enable_local_indexer: true,
                kv_event_publishing_enabled: Some(true),
                ..Default::default()
            },
        );
    }
    let (workers_tx, workers) = watch::channel(worker_configs);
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
        workers: workers_tx,
        _policy: policy,
    })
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
    verify_guard_snapshots(&drt)
        .await
        .context("Guard snapshot lifecycle")
}

async fn verify_standalone_owners(drt: &DistributedRuntime) -> Result<()> {
    let namespace = drt.namespace("standalone-owner-test")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let a_id = owner_id(4);
    let b_id = owner_id(5);
    let a = start_owner(&endpoint, "guard-a", a_id, GUARD_A, WorkerType::Aggregated).await?;
    let b = start_owner(&endpoint, "guard-b", b_id, GUARD_B, WorkerType::Aggregated).await?;
    assert!(a.status().attachment.is_none());
    assert!(b.status().attachment.is_none());
    // Seed before the router starts so its first fetch requires native recovery.
    a.publish(prefix_event(a_id, &PROMPT_A, [101, 102], [1001, 1002]))
        .await?;
    b.publish(prefix_event(b_id, &PROMPT_B, [101, 103], [2001, 2003]))
        .await?;
    let fixture = start_router(&endpoint, false).await?;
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
        &endpoint,
        "guard-a-restarted",
        a_id,
        RESTARTED_A,
        WorkerType::Aggregated,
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
        &endpoint,
        "prefill-owner",
        prefill_id,
        PREFILL_OWNER,
        WorkerType::Prefill,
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
    wait_for_owner(router, &PROMPT_A, prefill_id, true).await?;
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
    serving: &Endpoint,
) -> Result<(StartedEndpoint, DiscoveryInstance, EventPublisher)> {
    let drt = serving.drt();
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
                SOURCE_NATIVE_HASHES.into_iter().all(|hash| {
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

async fn verify_residency_only(drt: &DistributedRuntime) -> Result<()> {
    let [root, suffix] = SOURCE_NATIVE_HASHES.map(ExternalSequenceBlockHash);
    let namespace = drt.namespace("residency-only")?;
    let endpoint = namespace.component("worker")?.endpoint("generate");
    let id = owner_id(4);
    let source = ResidencyOwner::worker(SOURCE_WORKER);
    let guard = start_owner(&endpoint, "guard", id, GUARD_A, WorkerType::Aggregated).await?;
    let (recovery, ad, publisher) = start_source_worker(&endpoint).await?;

    // Only the source recovery service knows the prefix metadata. The Guard
    // receipt carries just the native hashes. Reannouncement is explicit here;
    // the source metadata is recovered by each new router through Dynamo.
    let first = start_router(&endpoint, true).await?;
    wait_for_source_worker(&first.router, true).await?;
    wait_for_owner(&first.router, &PROMPT_A, id, false).await?;
    first
        .router
        .indexer()
        .add_cache_owner_residency(source, id, &[root, suffix])
        .await?;
    wait_for_owner(&first.router, &PROMPT_A, id, true).await?;
    drop(first);

    let fresh = start_router(&endpoint, true).await?;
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
    fresh
        .router
        .indexer()
        .add_cache_owner_residency(source, id, &[suffix, root])
        .await?;
    wait_for_owner(&fresh.router, &PROMPT_A, id, true).await?;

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
        &[(GUARD_A, &SOURCE_NATIVE_HASHES)],
    )
    .await?;
    fresh
        .router
        .indexer()
        .remove_cache_owner_residency(id, &[suffix])
        .await?;
    wait_for_fetch(
        &fresh.router,
        &PROMPT_A,
        &[(GUARD_A, &SOURCE_NATIVE_HASHES[..1])],
    )
    .await?;
    drop(fresh);

    let cold = start_router(&endpoint, false).await?;
    assert!(matches!(
        cold.router
            .indexer()
            .add_cache_owner_residency(source, id, &[root])
            .await,
        Err(KvRouterError::BlockNotFound)
    ));
    wait_for_fetch(&cold.router, &PROMPT_A, &[]).await?;
    guard.shutdown().await?;
    Ok(())
}

async fn publish_normalized_source(owner: &StandaloneCacheOwner) -> Result<()> {
    let id = owner.status().identity.cache_owner_id;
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

async fn apply_when_ready(
    router: &KvRouter,
    owner: CacheOwnerId,
    cut: impl Fn() -> GuardResidencySnapshot,
) -> Result<()> {
    let mut last = None;
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match router.apply_guard_residency_snapshot(owner, cut()).await {
                Ok(()) => return,
                Err(error) => last = Some(error),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .with_context(|| format!("Guard was never ready for its receipt: {last:?}"))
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
        guard_incarnation: publisher.to_string(),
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
    let fixture = start_router(&endpoint, false).await?;
    let router = &fixture.router;
    let apply =
        |sequence, blocks| router.apply_guard_residency_snapshot(guard_id, cut(sequence, blocks));
    let full = &[(GUARD_A, SOURCE_NATIVE_HASHES.as_slice())];
    let root = &[(GUARD_A, &SOURCE_NATIVE_HASHES[..1])];

    // The receipt can arrive before source metadata. The same sequence cannot
    // retry the unresolved addition once the source has recovered.
    apply_when_ready(router, guard_id, || cut(1, 2)).await?;
    wait_for_fetch(router, &PROMPT_A, &[]).await?;
    publish_normalized_source(&source).await?;
    wait_for_owner(router, &PROMPT_A, source_id, true).await?;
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
    wait_for_source_withdrawal(router, source_id).await?;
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
    publish_normalized_source(&replacement).await?;
    wait_for_owner(router, &PROMPT_A, source_id, true).await?;
    apply(8, 2).await?;
    wait_for_fetch(router, &PROMPT_A, root).await?;

    replacement.shutdown().await?;
    drop(fixture);
    let cold = start_router(&endpoint, false).await?;
    apply_when_ready(&cold.router, guard_id, || cut(8, 2)).await?;
    wait_for_fetch(&cold.router, &PROMPT_A, &[]).await?;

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
    apply_when_ready(&cold.router, guard_id, || GuardResidencySnapshot {
        guard_incarnation: restarted_publisher.to_string(),
        sequence: 1,
        sources: vec![],
    })
    .await?;
    assert!(
        cold.router
            .apply_guard_residency_snapshot(guard_id, cut(8, 2))
            .await
            .is_err()
    );
    restarted.shutdown().await?;
    Ok(())
}
