// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A router hints blocks held by a cache owner that has no engine, such as a KVCR Guard.

use std::{
    collections::{HashMap, HashSet},
    io::Write,
    sync::{Arc, LazyLock},
    time::Duration,
};

use anyhow::{Context, Result};
use dynamo_http_server::{lifecycle::ServiceObserver, server::HttpServer};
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
        Discovery, DiscoveryInstance, DiscoveryQuery, DiscoverySpec, DiscoveryStream,
        EventChannelQuery, EventSourceQuery, EventTransport,
    },
    distributed::{DiscoveryBackend, DistributedConfig},
    storage::kv,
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
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::{Notify, watch},
    time::Instant,
};
use tokio_util::sync::CancellationToken;

/// Runs all tests. A process has one TCP request server, which ends with the runtime of the first
/// test that needs it.
static RUNTIME: LazyLock<tokio::runtime::Runtime> =
    LazyLock::new(|| tokio::runtime::Runtime::new().unwrap());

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
        let mut owned =
            RouterEvent::with_cache_owner(WORKER_ID, event.event, StorageTier::HostPinned, id);
        owned.block_id_mapping = event.block_id_mapping;
        events.push(owned);
    }
    Ok(events)
}

/// A worker endpoint in its own runtime, and a router configuration that sends fetch hints.
async fn serving_endpoint(
    policy: &mut tempfile::NamedTempFile,
    config: DistributedConfig,
) -> Result<(Endpoint, KvRouterConfig)> {
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry)?;
    install_router_plugin_registry(registry);
    let drt = DistributedRuntime::new(Runtime::from_current()?, config).await?;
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
    events: watch::Receiver<Vec<RouterEvent>>,
    address: String,
    lists: watch::Receiver<Option<serde_json::Value>>,
) -> Result<()> {
    let engine =
        EventPublisher::for_endpoint_id(endpoint.drt(), &endpoint.id(), KV_STATE_EVENT_TOPIC_V2)
            .await?;
    let guard = bind_pub_socket(&address).await?;
    loop {
        let batch = events.borrow().clone();
        engine.publish(&batch).await?;
        let list = lists.borrow().clone();
        if let Some(list) = list {
            send_multipart(&guard, vec![rmp_serde::to_vec(&list)?]).await?;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Put a relay between the published Guard's cache owner and the routers. It loses as many of the
/// owner's next messages as the returned channel says, and counts down.
async fn relay_guard_events(endpoint: &Endpoint) -> Result<watch::Sender<usize>> {
    let discovery = endpoint.drt().discovery();
    let sources = DiscoveryQuery::EventSources(EventSourceQuery::all());
    let sources = discovery.list(sources).await?;
    let [DiscoveryInstance::EventSource { publisher_id, .. }] = &sources[..] else {
        anyhow::bail!("expected one cache owner, got {sources:?}");
    };
    let query = EventChannelQuery::endpoint_topic(endpoint.id(), KV_STATE_EVENT_TOPIC_V2);
    let channels = discovery.list(DiscoveryQuery::EventChannels(query)).await?;
    let mut channel = channels
        .into_iter()
        .find(|channel| channel.instance_id() == *publisher_id)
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
    let to_lose = watch::Sender::new(0_usize);
    let lose = to_lose.clone();
    tokio::spawn(async move {
        while let Some(Ok(message)) = from_owner.next().await {
            let lost = lose.send_if_modified(|left| {
                let lost = *left > 0;
                *left = left.saturating_sub(1);
                lost
            });
            if !lost {
                let _ = send_multipart(&to_routers, multipart_message(message)).await;
            }
        }
    });
    Ok(to_lose)
}

async fn follow_the_list_of_a_guard() -> Result<()> {
    let mut policy = tempfile::NamedTempFile::new()?;
    let (endpoint, config) =
        serving_endpoint(&mut policy, DistributedConfig::process_local()).await?;
    let (_workers_tx, workers) = watch::channel(one_worker()?);
    let prompt: Vec<u32> = (1000..1257).collect();

    // The producer starts before the Guard.
    let address = free_address()?;
    let producer = tokio::spawn(run_guard_producer(
        endpoint.component().endpoint("guard"),
        serde_json::from_value(serde_json::json!({
            "address": &address,
            "kv_state_endpoint": endpoint.id().to_string(),
            "block_size": BLOCK_SIZE,
        }))?,
    ));
    let (guard, lists) = watch::channel(None);
    let (_events, events) = watch::channel(engine_stores(owner_id(5), &prompt)?);
    let sender = tokio::spawn(feed_producer(endpoint.clone(), events, address, lists));
    let router = start_router(&endpoint, workers.clone(), config.clone()).await?;
    wait_for_fetch(&router, &prompt, GUARD, &[]).await?;

    guard.send(list(GUARD, "1", &NATIVE_IDS))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;

    let to_lose = relay_guard_events(&endpoint).await?;

    // A later router recovers the same inventory and then follows it too.
    let late_router = start_router(&endpoint, workers, config).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS).await?;
    let [first, _, third, fourth] = NATIVE_IDS;
    guard.send(list(GUARD, "1", &[first, third, fourth]))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS[..1]).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS[..1]).await?;

    guard.send(list(GUARD, "1", &NATIVE_IDS))?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS).await?;

    // Both routers miss the last change, and still learn about it while nothing else changes.
    to_lose.send_replace(1);
    guard.send(list(GUARD, "1", &NATIVE_IDS[..3]))?;
    tokio::time::timeout(
        Duration::from_secs(10),
        to_lose.subscribe().wait_for(|left| *left == 0),
    )
    .await??;
    let lost = Instant::now();
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS).await?;
    wait_for_fetch(&router, &prompt, GUARD, &NATIVE_IDS[..3]).await?;
    wait_for_fetch(&late_router, &prompt, GUARD, &NATIVE_IDS[..3]).await?;
    assert!(
        lost.elapsed() < Duration::from_secs(8),
        "{:?}",
        lost.elapsed()
    );

    // A restarted Guard's blocks are published again under its new address.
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

/// The IDs of the cache owners that routers can find.
async fn owner_ids(endpoint: &Endpoint) -> Result<HashSet<String>> {
    let sources = DiscoveryQuery::EventSources(EventSourceQuery::all());
    let sources = endpoint.drt().discovery().list(sources).await?;
    let id = |source: &DiscoveryInstance| match source {
        DiscoveryInstance::EventSource { metadata, .. } => metadata["cache_owner_id"].to_string(),
        other => panic!("not an event source: {other:?}"),
    };
    let ids: HashSet<String> = sources.iter().map(id).collect();
    assert_eq!(ids.len(), sources.len(), "two cache owners share an ID");
    Ok(ids)
}

async fn wait_for_owners(endpoint: &Endpoint, expected: usize) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(10), async {
        while owner_ids(endpoint).await?.len() != expected {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        Ok(())
    })
    .await
    .with_context(|| format!("expected {expected} cache owners"))?
}

/// A router, an engine and a Guard. Publishers of the Guard run in runtimes of their own, as in
/// several frontends, and share the discovery.
struct Cluster {
    discovery: tempfile::TempDir,
    _policy: tempfile::NamedTempFile,
    _workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    endpoint: Endpoint,
    prompt: Vec<u32>,
    router: KvRouter,
    address: String,
    guard: watch::Sender<Option<serde_json::Value>>,
    engine: watch::Sender<Vec<RouterEvent>>,
}

type Publisher = (DistributedRuntime, tokio::task::JoinHandle<Result<()>>);

impl Cluster {
    async fn start(ids: &[u64]) -> Result<Self> {
        let discovery = tempfile::tempdir()?;
        let mut policy = tempfile::NamedTempFile::new()?;
        let (endpoint, config) = serving_endpoint(&mut policy, shared(&discovery)).await?;
        let (workers, workers_rx) = watch::channel(one_worker()?);
        let prompt: Vec<u32> = (1000..1257).collect();
        let address = free_address()?;
        let (guard, lists) = watch::channel(list(GUARD, "1", ids));
        let (engine, events) = watch::channel(engine_stores(owner_id(5), &prompt)?);
        let feed = feed_producer(endpoint.clone(), events, address.clone(), lists);
        tokio::spawn(feed);
        let router = start_router(&endpoint, workers_rx, config).await?;
        Ok(Self {
            discovery,
            _policy: policy,
            _workers: workers,
            endpoint,
            prompt,
            router,
            address,
            guard,
            engine,
        })
    }

    async fn publisher(&self) -> Result<Publisher> {
        let config = shared(&self.discovery);
        self.publisher_in(DistributedRuntime::new(Runtime::from_current()?, config).await?)
    }

    fn publisher_in(&self, drt: DistributedRuntime) -> Result<Publisher> {
        let endpoint = drt
            .namespace(self.endpoint.id().namespace)?
            .component("frontend")?
            .endpoint("guard");
        let config = serde_json::from_value(serde_json::json!({
            "address": &self.address,
            "kv_state_endpoint": self.endpoint.id().to_string(),
            "block_size": BLOCK_SIZE,
        }))?;
        Ok((drt, tokio::spawn(run_guard_producer(endpoint, config))))
    }

    async fn wait_for_fetch(&self, expected: &[u64]) -> Result<()> {
        wait_for_fetch(&self.router, &self.prompt, GUARD, expected).await
    }
}

fn shared(discovery: &tempfile::TempDir) -> DistributedConfig {
    DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(discovery.path().into())),
        ..DistributedConfig::process_local()
    }
}

async fn stop((drt, publisher): Publisher) -> Result<()> {
    drt.shutdown();
    tokio::time::timeout(Duration::from_secs(10), publisher).await??
}

async fn lose_one_of_two_publishers_of_a_guard() -> Result<()> {
    let cluster = Cluster::start(&NATIVE_IDS).await?;
    let first = cluster.publisher().await?;
    let second = cluster.publisher().await?;
    wait_for_owners(&cluster.endpoint, 2).await?;
    cluster.wait_for_fetch(&NATIVE_IDS).await?;

    stop(first).await?;
    wait_for_owners(&cluster.endpoint, 1).await?;
    cluster.wait_for_fetch(&NATIVE_IDS).await?;

    // The other one still follows the Guard.
    cluster.guard.send(list(GUARD, "1", &NATIVE_IDS[..2]))?;
    cluster.wait_for_fetch(&NATIVE_IDS[..2]).await?;
    stop(second).await?;
    cluster.wait_for_fetch(&[]).await
}

async fn learn_from_another_publisher_of_a_guard() -> Result<()> {
    let cluster = Cluster::start(&NATIVE_IDS).await?;
    let first = cluster.publisher().await?;
    cluster.wait_for_fetch(&NATIVE_IDS).await?;

    // No worker stores a block again after the second publisher starts.
    cluster.engine.send(Vec::new())?;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let second = cluster.publisher().await?;
    // The first one publishes again each time the Guard restarts.
    tokio::time::timeout(Duration::from_secs(20), async {
        for incarnation in 2.. {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if owner_ids(&cluster.endpoint).await?.len() == 2 {
                break;
            }
            let incarnation = incarnation.to_string();
            cluster.guard.send(list(GUARD, &incarnation, &NATIVE_IDS))?;
        }
        anyhow::Ok(())
    })
    .await??;

    stop(first).await?;
    wait_for_owners(&cluster.endpoint, 1).await?;
    cluster.wait_for_fetch(&NATIVE_IDS).await?;
    stop(second).await
}

async fn publish_beside_the_record_of_a_crash() -> Result<()> {
    let cluster = Cluster::start(&NATIVE_IDS[..2]).await?;
    let (_crashed_runtime, crashed) = cluster.publisher().await?;
    cluster.wait_for_fetch(&NATIVE_IDS[..2]).await?;
    let old = owner_ids(&cluster.endpoint).await?;
    crashed.abort();

    let next = cluster.publisher().await?;
    wait_for_owners(&cluster.endpoint, 2).await?;
    assert!(owner_ids(&cluster.endpoint).await?.is_superset(&old));
    // Only the new publisher can know about the longer list.
    cluster.guard.send(list(GUARD, "1", &NATIVE_IDS))?;
    cluster.wait_for_fetch(&NATIVE_IDS).await?;
    stop(next).await
}

/// Discovery that can no longer be reached when a record is removed.
struct HangingDiscovery(Arc<dyn Discovery>);

#[async_trait::async_trait]
impl Discovery for HangingDiscovery {
    fn instance_id(&self) -> u64 {
        self.0.instance_id()
    }

    async fn register_internal(&self, spec: DiscoverySpec) -> Result<DiscoveryInstance> {
        self.0.register_internal(spec).await
    }

    async fn unregister(&self, _: DiscoveryInstance) -> Result<()> {
        std::future::pending().await
    }

    async fn list(&self, query: DiscoveryQuery) -> Result<Vec<DiscoveryInstance>> {
        self.0.list(query).await
    }

    async fn list_and_watch(
        &self,
        query: DiscoveryQuery,
        cancel: Option<CancellationToken>,
    ) -> Result<DiscoveryStream> {
        self.0.list_and_watch(query, cancel).await
    }
}

async fn finish_a_request_while_the_withdrawal_hangs() -> Result<()> {
    let cluster = Cluster::start(&NATIVE_IDS).await?;
    let config = shared(&cluster.discovery);
    let drt = DistributedRuntime::new(Runtime::from_current()?, config).await?;
    let discovery = Arc::new(HangingDiscovery(drt.discovery()));
    let (drt, publisher) = cluster.publisher_in(drt.with_discovery(discovery))?;
    cluster.wait_for_fetch(&NATIVE_IDS).await?;

    // A frontend's HTTP server, with a request that still runs when the server starts to drain.
    let running = Arc::new(Notify::new());
    let (started, drain) = (running.clone(), drt.primary_token());
    let answer = || async move {
        started.notify_one();
        drain.cancelled().await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        "finished"
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let mut request = tokio::net::TcpStream::connect(listener.local_addr()?).await?;
    let routes = axum::Router::new().route("/", axum::routing::get(answer));
    let server = HttpServer::prepare_with_tls(routes, "127.0.0.1", 0, None, Some(listener)).await?;
    let observer = Arc::new(ServiceObserver::default());
    let server =
        tokio::spawn(server.serve(observer, CancellationToken::new(), drt.primary_token()));
    request
        .write_all(b"GET / HTTP/1.1\r\nHost: frontend\r\nConnection: close\r\n\r\n")
        .await?;
    running.notified().await;

    let signal = Instant::now();
    drt.shutdown();
    let mut response = String::new();
    tokio::time::timeout(Duration::from_secs(8), async {
        request.read_to_string(&mut response).await?;
        server.await??;
        publisher.await?
    })
    .await
    .context("the hanging withdrawal holds up the server")??;
    assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
    assert!(response.ends_with("finished"), "{response}");
    // The withdrawal did hang.
    assert!(signal.elapsed() > Duration::from_secs(4));
    Ok(())
}

#[test]
fn router_hints_follow_the_list_of_a_guard() -> Result<()> {
    RUNTIME.block_on(follow_the_list_of_a_guard())
}

#[test]
fn hints_survive_one_of_two_publishers_of_a_guard() -> Result<()> {
    RUNTIME.block_on(lose_one_of_two_publishers_of_a_guard())
}

#[test]
fn a_late_publisher_learns_from_another_one() -> Result<()> {
    RUNTIME.block_on(learn_from_another_publisher_of_a_guard())
}

#[test]
fn a_publisher_works_beside_the_record_of_a_crashed_one() -> Result<()> {
    RUNTIME.block_on(publish_beside_the_record_of_a_crash())
}

#[test]
fn a_hanging_withdrawal_does_not_stop_a_running_request() -> Result<()> {
    RUNTIME.block_on(finish_a_request_while_the_withdrawal_hangs())
}
