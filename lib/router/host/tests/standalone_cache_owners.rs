// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, io::Write, time::Duration};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::{
    event::{
        BlockIdMapping, BlockIdMappingUpdate, KvCacheEvent, KvCacheEventData, KvCacheRemoveData,
        KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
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
    KvTransferCandidateSource, LowerTierQueryOptions, ResidencyOwnerKeyExt,
    RouterHintSourceMetadata,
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
    DistributedRuntime, Runtime, component::Endpoint, distributed::DistributedConfig,
};
use dynamo_state_sync::membership::{
    KvSourceMembershipCoordinator, kv_state_agent::RouterHintAdvertisement,
};
use serde::{Deserialize, Serialize};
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

fn normalized_guard_blocks() -> Result<Vec<GuardBlock>> {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK_SIZE);
    normalizer.translate_native_block_ids();
    let worker = WorkerWithDpRank::new(WORKER_ID, 0);
    let mut records = Vec::new();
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
        }))?;
        let event = normalizer
            .normalize(raw, position as u64, worker)
            .context("normalizer dropped a fixture store")?;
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
        native_parent = Some(native_hash);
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
                candidates
                    .owner_prefix_blocks
                    .contains(&(KvTransferCandidateSource::CacheOwner(owner), hashes.len()))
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
    .context("owner never recovered its full prefix")?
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
    _workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    _policy: tempfile::NamedTempFile,
}

async fn start_router(drt: &DistributedRuntime, endpoint: &Endpoint) -> Result<RouterFixture> {
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry)?;
    // Both tests in this binary install the same built-in registry.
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
    let (workers_tx, workers) = watch::channel(HashMap::from([(WORKER_ID, worker)]));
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
        _workers: workers_tx,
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
    let fixture = start_router(&drt, &endpoint).await?;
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
