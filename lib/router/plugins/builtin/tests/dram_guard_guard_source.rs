// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Does a prefill booking get `kv.fetch` from the DRAM Guard once the workers that held its
//! prefix are gone?
//!
//! The policy config mirrors the P/D smoke graph (dram-guard r3): prefill runs `kvcr` with
//! `dram_guard`, decode runs `dynamo-default-cost-fn` with `dram_guard` and `prefetch_only`, and
//! no `guard_endpoint` parameter: the endpoint comes from the registrar's events. As in the
//! frontend, each role has its own selection service (and KV index), and both share the
//! process-wide Guard inventory of the routing partition. Each test uses its own model name, since
//! that inventory is a process global keyed by partition.

use std::collections::HashMap;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::experimental::dram_guard::guard_inventory;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_kv_router::services::indexer::backend::test_util::flush;
use dynamo_kv_router::services::selection::{SelectionService, SelectionServiceBuilder};
use dynamo_router_policies::{default_registry, register};
use dynamo_scheduler::host::RoutingConstraints;
use dynamo_scheduler::host::{PromptRequest, SelectAndReserveRequest, WorkerRequest};
use dynamo_scheduler::test_utils::{
    BlockHashOptions, compute_block_hash_for_seq, make_store_event_full,
};

const BLOCK_SIZE: u32 = 4;
/// Blocks in the shared prefix.
const BLOCKS: usize = 21;
const GUARD: &str = "tcp://guard:23380";

/// The router policy of the r3 P/D smoke frontend, verbatim.
const POLICY: &str = r#"worker_selection:
  prefill:
    type: kvcr
    hints:
      - type: dram_guard
  decode:
    type: dynamo-default-cost-fn
    hints:
      - type: dram_guard
        parameters:
          prefetch_only: true
"#;

/// The prompt: exactly `BLOCKS` full blocks.
fn prompt_tokens() -> Vec<u32> {
    (1..=(BLOCKS as u32 * BLOCK_SIZE)).collect()
}

fn worker(model: &str, worker_id: u64, role: &str) -> WorkerRequest {
    WorkerRequest {
        worker_id,
        model_name: model.to_string(),
        routing_group: "default".to_string(),
        endpoint: Some(format!("http://worker-{worker_id}:8000")),
        kv_events_endpoint: Some("tcp://127.0.0.1:5557".to_string()),
        block_size: Some(BLOCK_SIZE),
        max_num_batched_tokens: Some(1024),
        router_hint_worker_type: Some(role.to_string()),
        router_hint_source_control_endpoints: HashMap::from([(
            0,
            format!("tcp://worker-{worker_id}:9000"),
        )]),
        ..Default::default()
    }
}

/// One role's selection service, built from the shipped registry as the frontend builds it.
async fn role_service(role: WorkerType) -> (SelectionService, tempfile::NamedTempFile) {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(policy_file.path(), POLICY).unwrap();
    let config = KvRouterConfig {
        use_kv_events: true,
        router_queue_threshold: None,
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };
    let mut registry = default_registry();
    register(&mut registry).unwrap();
    let service = SelectionServiceBuilder::new(config, role, registry)
        .indexer_threads(1)
        .build()
        .await
        .unwrap();
    (service, policy_file)
}

/// Index `worker_id` as holding the whole prompt, as its KV events would.
async fn store_prefix(service: &SelectionService, model: &str, worker_id: u64) {
    let local: Vec<u64> =
        compute_block_hash_for_seq(&prompt_tokens(), BLOCK_SIZE, BlockHashOptions::default())
            .into_iter()
            .map(|hash| hash.0)
            .collect();
    let partition = service
        .core()
        .partition(&RoutingPartitionId::new(model, "default"))
        .unwrap();
    partition
        .indexer()
        .apply_event_routed(make_store_event_full(worker_id, &local, 0, None, None))
        .await
        .unwrap();
    flush(partition.indexer()).await;
}

type Actions = Vec<(String, serde_json::Value)>;

/// Upsert a worker and require it schedulable, so a setup failure (say, the role's policy config
/// failing to resolve) is not mistaken for the result.
async fn upsert(service: &SelectionService, request: WorkerRequest) {
    let worker_id = request.worker_id;
    let record = service.upsert_worker(request).await.unwrap();
    assert!(
        record.not_schedulable_reasons.is_empty(),
        "worker {worker_id} not schedulable: {:?}",
        record.not_schedulable_reasons
    );
}

/// Book the prompt on `worker_id` and return the hint's actions as (type, payload).
async fn book(
    service: &SelectionService,
    model: &str,
    request_id: &str,
    worker_id: u64,
) -> Actions {
    try_book(service, model, request_id, worker_id)
        .await
        .unwrap()
}

async fn try_book(
    service: &SelectionService,
    model: &str,
    request_id: &str,
    worker_id: u64,
) -> Result<Actions, String> {
    let request = SelectAndReserveRequest {
        model_name: model.to_string(),
        routing_group: "default".to_string(),
        selection_id: Some(request_id.to_string()),
        prompt: PromptRequest {
            token_ids: Some(prompt_tokens()),
            ..Default::default()
        },
        router_config_override: None,
        expected_output_tokens: None,
        priority_jump: None,
        strict_priority: None,
        session_id: None,
        session_context: None,
        affinity_target: None,
        pinned_worker: Some(WorkerWithDpRank::new(worker_id, 0)),
        allowed_worker_ids: None,
        routing_constraints: RoutingConstraints::default(),
    };
    let response = service
        .select_and_reserve(request)
        .await
        .map_err(|error| format!("{request_id}: {error}"))?;
    assert_eq!(response.worker_id, worker_id, "{request_id}: pinned worker");
    Ok(response
        .kv_hint
        .map(|hint| {
            hint.actions
                .iter()
                .map(|action| {
                    (
                        action.action_type.clone(),
                        serde_json::to_value(&action.payload).unwrap(),
                    )
                })
                .collect()
        })
        .unwrap_or_default())
}

fn block_hashes(payload: &serde_json::Value) -> Vec<u64> {
    payload["block_hashes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|hash| hash.as_u64().unwrap())
        .collect()
}

/// Remove `worker_id` from `service` and let its index drop the worker's blocks.
async fn remove(service: &SelectionService, model: &str, worker_id: u64) {
    service.delete_worker(worker_id).await.unwrap();
    if let Some(partition) = service
        .core()
        .partition(&RoutingPartitionId::new(model, "default"))
    {
        flush(partition.indexer()).await;
    }
}

struct Graph {
    prefill: SelectionService,
    decode: SelectionService,
    _files: [tempfile::NamedTempFile; 2],
    /// The engine hashes W1 copied to the Guard and the registrar then reported stored.
    registered: Vec<u64>,
}

/// Prefill worker W1 (id 1) and decode worker W2 (id 2) both hold the prompt. The Guard announces
/// its endpoint, W1's booking copies its prefix to the Guard, the registrar reports those blocks
/// stored, and W2's decode booking runs as in P/D.
async fn guard_holds_w1_prefix(model: &str) -> Graph {
    let inventory = guard_inventory(RoutingPartitionRef::new(model, "default"));
    inventory.apply_keys(
        &[format!("endpoint={GUARD}"), "instance=guard-1".to_string()],
        &[],
    );

    let (prefill, prefill_file) = role_service(WorkerType::Prefill).await;
    let (decode, decode_file) = role_service(WorkerType::Decode).await;
    upsert(&prefill, worker(model, 1, "prefill")).await;
    upsert(&decode, worker(model, 2, "decode")).await;
    store_prefix(&prefill, model, 1).await;
    store_prefix(&decode, model, 2).await;

    let w1 = book(&prefill, model, "w1-prefill", 1).await;
    let prefetch = w1
        .iter()
        .find(|(action_type, payload)| {
            action_type == "kv.prefetch" && payload["destination_control_endpoint"] == GUARD
        })
        .unwrap_or_else(|| panic!("W1's prefill booking copies its prefix to the Guard: {w1:?}"));
    let registered = block_hashes(&prefetch.1);
    assert_eq!(registered.len(), BLOCKS, "W1's copy to the Guard: {w1:?}");

    // The registrar reports the copied blocks stored.
    let added: Vec<String> = registered.iter().map(u64::to_string).collect();
    inventory.apply_keys(&added, &[]);
    assert_eq!(inventory.held_blocks(), BLOCKS);

    let w2 = book(&decode, model, "w2-decode", 2).await;
    assert!(
        w2.iter().all(|(action_type, _)| action_type != "kv.fetch"),
        "a prefetch_only decode booking never fetches: {w2:?}"
    );

    Graph {
        prefill,
        decode,
        _files: [prefill_file, decode_file],
        registered,
    }
}

/// T1. W1 and W2 are removed. A fresh prefill worker W3 with no local blocks books the prompt and
/// gets one `kv.fetch` naming the Guard as source, for all 21 blocks.
#[tokio::test]
async fn t1_prefill_fetches_from_the_guard_after_every_holder_is_gone() {
    let model = "dram-guard-t1";
    let graph = guard_holds_w1_prefix(model).await;
    remove(&graph.prefill, model, 1).await;
    remove(&graph.decode, model, 2).await;
    assert!(graph.prefill.list_workers(Some(model), None).is_empty());
    assert!(graph.decode.list_workers(Some(model), None).is_empty());

    upsert(&graph.prefill, worker(model, 3, "prefill")).await;
    let w3 = book(&graph.prefill, model, "w3-prefill", 3).await;
    let fetches: Vec<_> = w3
        .iter()
        .filter(|(action_type, _)| action_type == "kv.fetch")
        .collect();
    assert_eq!(fetches.len(), 1, "one kv.fetch for W3's booking: {w3:?}");
    let fetch = &fetches[0].1;
    assert_eq!(
        fetch["source_control_endpoint"], GUARD,
        "the fetch names the Guard as its source: {w3:?}"
    );
    assert_eq!(
        block_hashes(fetch),
        graph.registered,
        "the fetch covers all {BLOCKS} blocks the Guard holds: {w3:?}"
    );
}

/// T2 (documents current behaviour, asserts no winner). W1 is removed; decode worker W2 still
/// holds the prompt. Prints which source W3's prefill booking fetches from:
/// (a) with W2 in the decode service only, as the frontend runs P/D;
/// (b) with a decode-typed worker W4 also in the prefill service's index, to see whether a
///     decode worker can be a prefill booking's source when the index holds it.
/// Run with `--nocapture` to read the `T2 RESULT` lines.
#[tokio::test]
async fn t2_which_source_wins_while_a_decode_worker_holds_the_prefix() {
    let model = "dram-guard-t2";
    let graph = guard_holds_w1_prefix(model).await;
    remove(&graph.prefill, model, 1).await;
    assert_eq!(graph.decode.list_workers(Some(model), None).len(), 1);

    upsert(&graph.prefill, worker(model, 3, "prefill")).await;
    let separate = book(&graph.prefill, model, "w3-prefill-a", 3).await;
    eprintln!("T2 RESULT (a) decode W2 in its own service only: {separate:?}");

    // Recorded, not asserted: a refusal here is part of the answer.
    let shared = match graph.prefill.upsert_worker(worker(model, 4, "decode")).await {
        Ok(record) if record.not_schedulable_reasons.is_empty() => {
            store_prefix(&graph.prefill, model, 4).await;
            try_book(&graph.prefill, model, "w3-prefill-b", 3)
                .await
                .map(|actions| format!("{actions:?}"))
                .unwrap_or_else(|error| format!("booking failed: {error}"))
        }
        Ok(record) => format!("W4 not schedulable: {:?}", record.not_schedulable_reasons),
        Err(error) => format!("W4 upsert failed: {error}"),
    };
    eprintln!("T2 RESULT (b) decode-typed W4 also in the prefill index: {shared}");
}

/// T3. The Guard inventory survives the removal of every worker: with zero workers in either
/// role, the partition's inventory still holds the 21 blocks and the Guard's endpoint.
#[tokio::test]
async fn t3_guard_inventory_survives_with_zero_workers() {
    let model = "dram-guard-t3";
    let graph = guard_holds_w1_prefix(model).await;
    remove(&graph.prefill, model, 1).await;
    remove(&graph.decode, model, 2).await;
    assert!(graph.prefill.list_workers(None, None).is_empty());
    assert!(graph.decode.list_workers(None, None).is_empty());

    let inventory = guard_inventory(RoutingPartitionRef::new(model, "default"));
    assert_eq!(inventory.held_blocks(), BLOCKS);
    assert_eq!(inventory.endpoint().as_deref(), Some(GUARD));
    eprintln!(
        "T3 RESULT prefill partition entry after the last worker left: {}",
        if graph
            .prefill
            .core()
            .partition(&RoutingPartitionId::new(model, "default"))
            .is_some()
        {
            "kept"
        } else {
            "dropped"
        }
    );
}
