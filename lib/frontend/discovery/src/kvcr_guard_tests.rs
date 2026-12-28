// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Frontend whose router listens to a KVCR Guard, while Workers come and go.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc::RecvTimeoutError,
    },
    time::Duration,
};

use anyhow::{Context as _, Error, Result, ensure};
use dynamo_env_names::router::DYN_ROUTER_KVCR_GUARD_ADDRESS;
use dynamo_frontend_protocols::worker::{
    llm_backend::LLMEngineOutput,
    preprocessor::{PreprocessedRequest, RoutingHints},
};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, KvHint,
};
use dynamo_kv_router::{config::KvRouterConfig, plugins::RouterPluginRegistry};
use dynamo_kv_state_agent::{
    KvStateAgent, KvStateAgentAttachmentConfig, KvStateAgentConfig, KvStateAgentSlotConfig,
    KvStateAgentVllmSource,
};
use dynamo_metrics::request::Metrics;
use dynamo_model_card::{
    local_model::runtime_config::VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
    model_card::ModelDeploymentCard,
    model_type::{ModelInput, ModelType},
    router_config::RouterConfig,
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
    component::StartedEndpoint,
    discovery::{DiscoveryInstance, DiscoveryQuery, DiscoverySpec, EventTransportKind},
    distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
    engine::AsyncEngineContextProvider,
    namespace::NamespaceFilter,
    pipeline::{AsyncEngine, ManyOut, ResponseStream, RouterMode, SingleIn, network::Ingress},
    protocols::annotated::Annotated,
    storage::kv,
    transports::zmq::sockets::{SharedPubSocket, bind_pub_socket, send_multipart},
};
use dynamo_state_sync::membership::kv_state_agent::{
    KvStateIngressProtocol, RouterHintAdvertisement,
};
use futures::StreamExt;
use tmq::AsZmqSocket;
use tokio::{
    sync::mpsc,
    time::{Instant, sleep, timeout},
};
use tokio_util::{sync::CancellationToken, task::AbortOnDropHandle};

use crate::{ModelManager, ModelWatcher};

const MODEL: &str = "guarded-model";
const GUARD: &str = "tcp://guard:9000";
const BLOCK_SIZE: u32 = 16;
/// Long enough for several of the Guard's signs of life, and for the router to notice a deleted Worker.
const SETTLED: Duration = Duration::from_secs(2);
const SIGN_OF_LIFE: Duration = Duration::from_millis(100);
const DEADLINE: Duration = Duration::from_secs(10);

/// A prompt of four blocks. Their IDs are plain numbers, because the router must not care how an
/// engine computes them.
#[derive(Clone, Copy)]
struct Prompt(u32);

impl Prompt {
    fn ids(self) -> [u64; 4] {
        std::array::from_fn(|block| u64::from(self.0) * 10 + block as u64)
    }

    /// The engine always computes the last token, so one more follows the last block.
    fn tokens(self) -> Vec<u32> {
        let first = self.0 * 1000;
        (first..=first + 4 * BLOCK_SIZE).collect()
    }
}

/// Runs the named test in a process of its own: the router reads the Guard's address from the
/// environment, and the TCP server is process-global. Returns the address in that process.
async fn guard_address(test: &str) -> Option<String> {
    if let Ok(address) = std::env::var(DYN_ROUTER_KVCR_GUARD_ADDRESS) {
        return Some(address);
    }
    let directory = tempfile::tempdir().unwrap();
    let address = format!("ipc://{}", directory.path().join("guard").display());
    let mut command = crate::test_utils::isolated_command(&format!("kvcr_guard_tests::{test}"));
    command
        .env(DYN_ROUTER_KVCR_GUARD_ADDRESS, address)
        .env("DYN_TCP_RPC_HOST", "127.0.0.1")
        .env("DYN_TCP_RPC_PORT", "0")
        .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
        .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
        // The debug routing future exceeds libtest's default 2 MiB stack.
        .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string());
    let mut command = command.into_tokio();
    command.kill_on_drop(true);
    let output = timeout(Duration::from_secs(90), command.output())
        .await
        .expect("the subprocess must finish within its deadline")
        .unwrap();
    crate::test_utils::assert_isolated_success(&output);
    None
}

/// Reports the hint of each request it serves.
struct HintEngine(mpsc::UnboundedSender<Option<KvHint>>);

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for HintEngine
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        self.0.send(request.kv_hint.clone())?;
        let output = Annotated::from_data(LLMEngineOutput::stop());
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([output])),
            request.context(),
        ))
    }
}

/// A Guard as routers see it. It sends its full list whenever a router subscribes, each change at
/// once, and a message without a change as its sign of life.
struct Guard {
    changes: std::sync::mpsc::Sender<(Vec<u64>, Vec<u64>)>,
    lists_sent: Arc<AtomicUsize>,
}

impl Guard {
    fn start(address: &str) -> Result<Self> {
        let socket = zmq::Context::new().socket(zmq::XPUB)?;
        // Without this, ZMQ reports only the first of several subscribers.
        socket.set_xpub_verbose(true)?;
        socket.bind(address)?;
        let (changes, changed) = std::sync::mpsc::channel::<(Vec<u64>, Vec<u64>)>();
        let lists_sent = Arc::new(AtomicUsize::new(0));
        let sent = lists_sent.clone();
        std::thread::spawn(move || {
            let mut held = BTreeSet::new();
            let send = |ids: serde_json::Value| {
                let mut message = serde_json::json!({
                    "guard_endpoint": GUARD, "guard_incarnation": "1",
                });
                let ids = ids.as_object().unwrap().clone();
                message.as_object_mut().unwrap().extend(ids);
                socket
                    .send(rmp_serde::to_vec(&message).unwrap(), 0)
                    .unwrap();
            };
            loop {
                while let Ok(subscription) = socket.recv_bytes(zmq::DONTWAIT) {
                    if subscription == [1] {
                        send(serde_json::json!({"complete_native_ids": held}));
                        sent.fetch_add(1, Ordering::SeqCst);
                    }
                }
                let (added, removed) = match changed.recv_timeout(SIGN_OF_LIFE) {
                    Ok(change) => change,
                    Err(RecvTimeoutError::Timeout) => Default::default(),
                    Err(RecvTimeoutError::Disconnected) => return,
                };
                held.extend(&added);
                held.retain(|id| !removed.contains(id));
                send(serde_json::json!({
                    "added_native_ids": added, "removed_native_ids": removed,
                }));
            }
        });
        Ok(Self {
            changes,
            lists_sent,
        })
    }

    fn change(&self, added: &[u64], removed: &[u64]) {
        let change = (added.to_vec(), removed.to_vec());
        self.changes.send(change).unwrap();
    }

    fn lists_sent(&self) -> usize {
        self.lists_sent.load(Ordering::SeqCst)
    }
}

/// Where Frontends find Workers.
struct Cluster {
    runtime: Runtime,
    store: tempfile::TempDir,
}

struct Frontend {
    manager: Arc<ModelManager>,
    _watcher: AbortOnDropHandle<()>,
}

struct Worker {
    drt: DistributedRuntime,
    serving: StartedEndpoint,
    registration: DiscoveryInstance,
    hints: mpsc::UnboundedReceiver<Option<KvHint>>,
    agent: KvStateAgent,
    /// Where the engine publishes its KV events, and how many batches it has sent.
    engine: (SharedPubSocket, u64),
}

impl Cluster {
    fn new() -> Result<Self> {
        let mut registry = RouterPluginRegistry::default();
        dynamo_router_policies::register(&mut registry)?;
        dynamo_router_host::plugins::install_router_plugin_registry(registry);
        Ok(Self {
            runtime: Runtime::from_current()?,
            store: tempfile::tempdir()?,
        })
    }

    async fn runtime(&self) -> Result<DistributedRuntime> {
        let store = self.store.path().join("discovery");
        let config = DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store)),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        DistributedRuntime::new(self.runtime.clone(), config).await
    }

    async fn start_frontend(&self) -> Result<Frontend> {
        let policy = self.store.path().join("policy.yaml");
        std::fs::write(
            &policy,
            "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {shared_cache_multiplier: 0.5}\n",
        )?;
        let kv_router_config = KvRouterConfig {
            router_policy_config: Some(policy.display().to_string()),
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let drt = self.runtime().await?;
        let manager = Arc::new(ModelManager::new());
        let stream = drt
            .discovery()
            .list_and_watch(DiscoveryQuery::AllModels, Some(CancellationToken::new()))
            .await?;
        let mut watcher = ModelWatcher::new(
            drt,
            manager.clone(),
            RouterConfig::new(RouterMode::KV, kv_router_config),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        watcher.set_generate_engine_enabled(true);
        let watcher = Arc::new(watcher).watch(stream, NamespaceFilter::Global);
        Ok(Frontend {
            manager,
            _watcher: AbortOnDropHandle::new(tokio::spawn(watcher)),
        })
    }

    /// Start a Worker. `slot` tells its cache from others.
    async fn start_worker(&self, slot: u8) -> Result<Worker> {
        let drt = self.runtime().await?;
        let endpoint = drt
            .namespace("guarded")?
            .component("workers")?
            .endpoint("generate");
        let (served, hints) = mpsc::unbounded_channel();
        let serving = endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(HintEngine(served)))?)
            .start_with_registration()
            .await?;

        // The Worker offers no hint source, so every hint in these tests names the Guard.
        let explicit = IdentitySource::Explicit;
        let domain = IndexerDomainId::new(
            CacheSemanticsId::new([1; 16], explicit),
            RoutingScopeId::new([2; 16], explicit),
        );
        let agent = KvStateAgent::start(KvStateAgentConfig {
            endpoint: endpoint.clone(),
            kv_state_endpoint: endpoint.id(),
            slot: KvStateAgentSlotConfig {
                cache_owner_id: CacheOwnerId::new(
                    PoolId::new(domain, ClusterId::new(3)),
                    StableDpSlotId::new([slot; 16], explicit),
                ),
                global_dp_rank: 0,
                router_hint_source: RouterHintAdvertisement::new(None, true),
            },
            kv_block_size: BLOCK_SIZE,
            ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
            process_local_inventory: true,
            sockets: Default::default(),
        })
        .await?;
        let engine = bind_pub_socket("tcp://127.0.0.1:*").await?;
        let engine_address = engine.lock().await.get_socket().get_last_endpoint()?;
        agent
            .attach(KvStateAgentAttachmentConfig {
                producer_instance: serving.instance().clone(),
                intent_incarnation: 1,
                worker: WorkerWithDpRank::new(serving.instance().id(), 0),
                vllm_source: KvStateAgentVllmSource {
                    endpoint: engine_address.expect("a TCP endpoint is text"),
                    topic: "kv-events".into(),
                    image_token_id: None,
                    video_token_id: None,
                    engine_owned_mm_identity: false,
                    mm_request_cache_scope: false,
                    ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
                },
            })
            .await?;

        let mut card = ModelDeploymentCard::with_name_only(MODEL);
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Chat;
        card.worker_type = Some(WorkerType::Aggregated);
        card.kv_cache_block_size = BLOCK_SIZE;
        let runtime_config = &mut card.runtime_config;
        runtime_config.kv_event_source_mode = Some("state_agent_v2".into());
        runtime_config.set_engine_specific(VLLM_INFERENCE_V1_GENERATE_CAPABILITY, true)?;
        runtime_config.set_engine_specific(
            KV_HINT_TRANSFER_CAPABILITY_KEY,
            KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
        )?;
        runtime_config
            .set_engine_specific(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, "aggregated")?;
        let registration = drt
            .discovery()
            .register(DiscoverySpec::from_model(
                "guarded".into(),
                "workers".into(),
                "generate".into(),
                &card,
            )?)
            .await?;
        Ok(Worker {
            drt,
            serving,
            registration,
            hints,
            agent,
            engine: (engine, 0),
        })
    }
}

impl Frontend {
    /// Wait until requests reach `worker`.
    async fn find(&self, worker: &mut Worker) -> Result<()> {
        timeout(DEADLINE, async {
            while self.serve(worker, Prompt(0)).await.is_err() {
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .context("the Frontend must find the Worker")
    }

    /// Send `prompt` to `worker`. Returns the IDs it is told to fetch from the Guard.
    async fn serve(&self, worker: &mut Worker, prompt: Prompt) -> Result<Vec<u64>> {
        let request = PreprocessedRequest::builder()
            .model(MODEL.into())
            .token_ids(prompt.tokens())
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .routing(Some(RoutingHints {
                backend_instance_id: Some(worker.serving.instance().id()),
                ..Default::default()
            }))
            .build()?;
        let hint = timeout(Duration::from_secs(5), async {
            let engine = self.manager.get_generate_engine(MODEL)?;
            let mut response = engine.generate(SingleIn::new(request)).await?;
            while let Some(output) = response.next().await {
                ensure!(!output.is_error(), "{output:?}");
            }
            worker.hints.recv().await.context("the Worker is gone")
        })
        .await??;
        let Some(hint) = hint else {
            return Ok(Vec::new());
        };
        let action = &hint.actions[0];
        assert_eq!(action.action_type, "kv.fetch");
        assert_eq!(action.payload["source_control_endpoint"], GUARD);
        Ok(serde_json::from_value(
            action.payload["block_hashes"].clone(),
        )?)
    }

    /// Serve `prompt` until the hint is `expected`. `storing` stores the prompt over and over: its
    /// events are lost until the state agent's subscription reaches the engine.
    async fn wait_for_hint(
        &self,
        worker: &mut Worker,
        mut storing: Option<&mut Worker>,
        prompt: Prompt,
        expected: &[u64],
    ) -> Result<()> {
        timeout(DEADLINE, async {
            loop {
                if let Some(storing) = &mut storing {
                    storing.store(prompt).await?;
                }
                if self.serve(worker, prompt).await? == expected {
                    return Ok(());
                }
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .with_context(|| format!("no hint for {expected:?}"))?
    }

    /// Every request for `prompt` must get exactly the hint `expected` from now on.
    async fn assert_hint_stays(
        &self,
        worker: &mut Worker,
        prompt: Prompt,
        expected: &[u64],
    ) -> Result<()> {
        let end = Instant::now() + SETTLED;
        while Instant::now() < end {
            assert_eq!(self.serve(worker, prompt).await?, expected);
            sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    }
}

impl Worker {
    /// Publish that the engine's KVCR has stored `prompt` in host memory.
    async fn store(&mut self, prompt: Prompt) -> Result<()> {
        let mut token_ids = prompt.tokens();
        token_ids.pop();
        let event = BTreeMap::from([
            ("type", serde_json::json!("BlockStored")),
            ("block_hashes", serde_json::json!(prompt.ids())),
            ("parent_block_hash", serde_json::Value::Null),
            ("token_ids", serde_json::json!(token_ids)),
            ("block_size", serde_json::json!(BLOCK_SIZE)),
            ("medium", serde_json::json!("CPU")),
            ("group_idx", serde_json::json!(0)),
            ("kv_cache_spec_kind", serde_json::json!("full_attention")),
            ("ownership", serde_json::json!("kvcr")),
        ]);
        self.publish(event).await
    }

    /// Publish that the engine's KVCR has dropped `ids` from host memory.
    async fn remove(&mut self, ids: &[u64]) -> Result<()> {
        let event = BTreeMap::from([
            ("type", serde_json::json!("BlockRemoved")),
            ("block_hashes", serde_json::json!(ids)),
            ("medium", serde_json::json!("CPU")),
            ("group_idx", serde_json::json!(0)),
            ("ownership", serde_json::json!("kvcr")),
        ]);
        self.publish(event).await
    }

    async fn publish(&mut self, event: BTreeMap<&str, serde_json::Value>) -> Result<()> {
        let batch = rmp_serde::to_vec(&(0.0, [event], Some(0)))?;
        let (socket, sent) = &mut self.engine;
        *sent += 1;
        let frames = vec![b"kv-events".to_vec(), sent.to_be_bytes().to_vec(), batch];
        send_multipart(socket, frames).await
    }

    /// Delete the Worker, and with it the blocks its engine holds.
    async fn delete(self) -> Result<()> {
        self.drt.discovery().unregister(self.registration).await?;
        self.agent.shutdown().await?;
        self.serving.shutdown().await
    }
}

/// A Guard, a Frontend that listens to it, and two Workers.
async fn start(address: &str) -> Result<(Guard, Cluster, Frontend, Worker, Worker)> {
    let guard = Guard::start(address)?;
    let cluster = Cluster::new()?;
    let frontend = cluster.start_frontend().await?;
    let mut storing = cluster.start_worker(1).await?;
    let mut other = cluster.start_worker(2).await?;
    frontend.find(&mut storing).await?;
    frontend.find(&mut other).await?;
    Ok((guard, cluster, frontend, storing, other))
}

#[tokio::test]
async fn a_guard_is_hinted_after_the_worker_that_stored_its_blocks_is_deleted() -> Result<()> {
    let test = "a_guard_is_hinted_after_the_worker_that_stored_its_blocks_is_deleted";
    let Some(address) = guard_address(test).await else {
        return Ok(());
    };
    let (guard, _cluster, frontend, mut storing, mut other) = start(&address).await?;
    let prompt = Prompt(1);
    // No Worker has stored the last block.
    guard.change(&[&prompt.ids()[..], &[7]].concat(), &[]);
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), prompt, &prompt.ids())
        .await?;

    storing.delete().await?;
    frontend
        .assert_hint_stays(&mut other, prompt, &prompt.ids())
        .await
}

#[tokio::test]
async fn the_next_worker_after_the_last_one_starts_without_the_guards_old_blocks() -> Result<()> {
    let test = "the_next_worker_after_the_last_one_starts_without_the_guards_old_blocks";
    let Some(address) = guard_address(test).await else {
        return Ok(());
    };
    let (guard, cluster, frontend, mut storing, mut other) = start(&address).await?;
    let (old, new) = (Prompt(1), Prompt(2));
    guard.change(&old.ids(), &[]);
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), old, &old.ids())
        .await?;
    let lists_sent = guard.lists_sent();

    storing.delete().await?;
    other.delete().await?;
    timeout(DEADLINE, async {
        while frontend.manager.get_committed_model(MODEL).is_some() {
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .context("the model must leave with its last Worker")?;

    // The new router gets the list, but no Worker can describe the old blocks to it.
    let mut storing = cluster.start_worker(3).await?;
    let mut other = cluster.start_worker(4).await?;
    frontend.find(&mut storing).await?;
    frontend.find(&mut other).await?;
    frontend.assert_hint_stays(&mut other, old, &[]).await?;
    assert_eq!(guard.lists_sent(), lists_sent + 1);

    guard.change(&new.ids(), &[]);
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), new, &new.ids())
        .await?;
    // The Guard has not named the old blocks again since the list.
    frontend.assert_hint_stays(&mut other, old, &[]).await?;
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), old, &old.ids())
        .await
}

#[tokio::test]
async fn blocks_listed_after_their_worker_is_deleted_are_not_hinted() -> Result<()> {
    let test = "blocks_listed_after_their_worker_is_deleted_are_not_hinted";
    let Some(address) = guard_address(test).await else {
        return Ok(());
    };
    let (guard, _cluster, frontend, mut storing, mut other) = start(&address).await?;
    let prompt = Prompt(1);
    let ids = prompt.ids();
    let (first, rest) = ids.split_at(1);
    // The first block shows that the router knows the prompt.
    guard.change(first, &[]);
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), prompt, first)
        .await?;

    storing.delete().await?;
    sleep(SETTLED).await;
    guard.change(rest, &[]);
    frontend
        .assert_hint_stays(&mut other, prompt, first)
        .await?;

    guard.change(&[], &prompt.ids());
    frontend
        .wait_for_hint(&mut other, None, prompt, &[])
        .await?;
    frontend.assert_hint_stays(&mut other, prompt, &[]).await
}

#[tokio::test]
async fn a_frontend_that_starts_later_gets_the_full_list() -> Result<()> {
    let test = "a_frontend_that_starts_later_gets_the_full_list";
    let Some(address) = guard_address(test).await else {
        return Ok(());
    };
    let (guard, cluster, first, mut storing, mut other) = start(&address).await?;
    let prompt = Prompt(1);
    guard.change(&prompt.ids(), &[]);
    first
        .wait_for_hint(&mut other, Some(&mut storing), prompt, &prompt.ids())
        .await?;
    let lists_sent = guard.lists_sent();

    let second = cluster.start_frontend().await?;
    second.find(&mut other).await?;
    second
        .wait_for_hint(&mut other, None, prompt, &prompt.ids())
        .await?;
    assert_eq!(guard.lists_sent(), lists_sent + 1);
    // The first one got that list too.
    first
        .assert_hint_stays(&mut other, prompt, &prompt.ids())
        .await
}

#[tokio::test]
async fn blocks_listed_before_a_worker_stores_them_are_hinted_afterwards() -> Result<()> {
    let test = "blocks_listed_before_a_worker_stores_them_are_hinted_afterwards";
    let Some(address) = guard_address(test).await else {
        return Ok(());
    };
    let (guard, _cluster, frontend, mut storing, mut other) = start(&address).await?;
    let prompt = Prompt(1);
    guard.change(&prompt.ids(), &[]);
    frontend.assert_hint_stays(&mut other, prompt, &[]).await?;
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), prompt, &prompt.ids())
        .await
}

/// A Worker that lives on evicts single blocks. Its "removed" and the Guard's "added" reach the
/// router on two connections, so either can come first.
#[tokio::test]
async fn an_evicted_block_is_hinted_only_if_the_guard_added_it_first() -> Result<()> {
    let test = "an_evicted_block_is_hinted_only_if_the_guard_added_it_first";
    let Some(address) = guard_address(test).await else {
        return Ok(());
    };
    let (guard, cluster, frontend, mut storing, mut other) = start(&address).await?;
    // The Worker evicts the last block of the first two prompts.
    let (added_first, removed_first, marker) = (Prompt(1), Prompt(2), Prompt(3));
    let (added_first_ids, removed_first_ids) = (added_first.ids(), removed_first.ids());
    let (kept, evicted) = removed_first_ids.split_at(3);
    guard.change(&[&added_first_ids[..], kept, &marker.ids()].concat(), &[]);
    frontend
        .wait_for_hint(
            &mut other,
            Some(&mut storing),
            added_first,
            &added_first_ids,
        )
        .await?;
    // The hint for the other blocks shows that the router got the whole prompt.
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), removed_first, kept)
        .await?;

    storing.remove(&[added_first_ids[3], evicted[0]]).await?;
    // The router applies a Worker's events in order: once it knows the marker, the blocks are gone.
    frontend
        .wait_for_hint(&mut other, Some(&mut storing), marker, &marker.ids())
        .await?;

    // "Added" came first: the Guard keeps the block.
    frontend
        .assert_hint_stays(&mut other, added_first, &added_first_ids)
        .await?;

    // "Removed" came first: nobody can describe the block, and signs of life do not change that.
    guard.change(evicted, &[]);
    frontend
        .assert_hint_stays(&mut other, removed_first, kept)
        .await?;

    // Once a Worker stores the block again, the Guard's next sign of life is enough.
    frontend
        .wait_for_hint(
            &mut other,
            Some(&mut storing),
            removed_first,
            &removed_first_ids,
        )
        .await?;

    // KNOWN GAP, not the wanted result: a router that starts after the eviction gets the block's
    // ID in the full list, but no Worker describes it, so the Guard's copy cannot be used.
    let lists_sent = guard.lists_sent();
    let late = cluster.start_frontend().await?;
    late.find(&mut other).await?;
    let known = &added_first_ids[..3];
    late.wait_for_hint(&mut other, None, added_first, known)
        .await?;
    assert_eq!(guard.lists_sent(), lists_sent + 1);
    late.assert_hint_stays(&mut other, added_first, known)
        .await?;
    // The first router still has it.
    frontend
        .assert_hint_stays(&mut other, added_first, &added_first_ids)
        .await
}
