// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spike: one state-agent host publishes a KVCR Guard's blocks beside the engine slots it hosts.
//!
//! Real: the `python -m dynamo.kv_state_agent` process, workers' attachment intents, slots,
//! Guard producer, event plane, file discovery, router recovery and index. Fake: the Guard (a PUB
//! socket in this process) and the engine (a process that attaches like a worker and publishes raw
//! KV events). This process also plays worker discovery for the router.
//!
//! Needs `GUARD_TEST_PYTHON`, a Python with Dynamo installed. Run every test in its own process.

use std::{
    collections::HashMap,
    io::{BufRead, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::{event::RouterEvent, residency::StorageTier};
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
};
use dynamo_kv_indexer::host::{
    KvTransferCandidateSource, LowerTierQueryOptions, RouterHintSourceMetadata,
};
use dynamo_kv_router::{config::KvRouterConfig, plugins::RouterPluginRegistry};
use dynamo_kv_state_agent::{KvStateAttachmentDescriptor, KvStateAttachmentOwner};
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
    distributed::{DiscoveryBackend, DistributedConfig},
    storage::kv,
    traits::DistributedRuntimeProvider,
    transports::{
        event_plane::EventSubscriber,
        zmq::sockets::{bind_pub_socket, send_multipart},
    },
};
use dynamo_state_sync::membership::{
    KvSourceMembershipCoordinator,
    kv_state_agent::{KV_STATE_EVENT_TOPIC_V2, KvStateIngressProtocol},
};
use tokio::sync::watch;

const NAMESPACE: &str = "guard-spike";
const BLOCK_SIZE: u32 = 64;
const GUARD: &str = "tcp://guard:9000";
const RESTARTED_GUARD: &str = "tcp://restarted-guard:9000";
const GUARD_SLOT: u8 = 4;
const WORKER_SLOT: u8 = 5;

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

/// A chain of `blocks` blocks: its prompt and native IDs, which use all 64 bits.
#[derive(Clone, Copy)]
struct Chain {
    base: u32,
    blocks: u32,
}

/// Stays with the worker.
const ENGINE: Chain = Chain { base: 1, blocks: 4 };
/// The worker stores and evicts it, and the Guard holds it.
const HELD: Chain = Chain { base: 2, blocks: 4 };
/// As `HELD`, for lists that name it later.
const LATER: Chain = Chain { base: 3, blocks: 4 };

impl Chain {
    fn prompt(self) -> Vec<u32> {
        let first = self.base * 10_000;
        (first..=first + self.blocks * BLOCK_SIZE).collect()
    }

    fn ids(self) -> Vec<u64> {
        let first = (0xF << 60) + u64::from(self.base) * 10_000;
        (first..first + u64::from(self.blocks)).collect()
    }
}

async fn runtime(discovery: &Path) -> Result<Endpoint> {
    let config = DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(discovery.into())),
        ..DistributedConfig::process_local()
    };
    let drt = DistributedRuntime::new(Runtime::from_current()?, config).await?;
    Ok(drt
        .namespace(NAMESPACE)?
        .component("worker")?
        .endpoint("generate"))
}

fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?
        .local_addr()?
        .port())
}

// ---- The fake engine: its own process, so that it can be killed.

#[derive(serde::Serialize, serde::Deserialize)]
struct EngineCommand {
    store: bool,
    base: u32,
    blocks: u32,
}

/// Entry point of the engine process, not a test.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "entry point of the fake engine process"]
async fn engine_process() -> Result<()> {
    let Ok(ready) = std::env::var("GUARD_TEST_ENGINE") else {
        return Ok(());
    };
    let endpoint = runtime(Path::new(&std::env::var("DYN_FILE_KV")?)).await?;
    let worker_id = endpoint.drt().connection_id();
    let address = format!("tcp://127.0.0.1:{}", free_port()?);
    let raw = bind_pub_socket(&address).await?;
    let owner = KvStateAttachmentOwner::start(
        endpoint.clone(),
        worker_id,
        vec![KvStateAttachmentDescriptor {
            cache_owner_id: owner_id(WORKER_SLOT),
            worker: WorkerWithDpRank::new(worker_id, 0),
            kv_state_endpoint: endpoint.id(),
            indexer_domain_id: owner_id(WORKER_SLOT).pool().indexer_domain(),
            kv_block_size: BLOCK_SIZE,
            ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
            raw_zmq_endpoint: address,
            raw_topic: "kv".to_string(),
            image_token_id: None,
            video_token_id: None,
            engine_owned_mm_identity: false,
            mm_request_cache_scope: false,
            process_local_inventory: std::env::var("GUARD_TEST_PROCESS_LOCAL")? == "1",
            router_hint_source: Some(RouterHintSourceMetadata {
                source_control_endpoint: "tcp://worker:7000".to_string(),
                worker_type: "aggregated".to_string(),
                topology_domains: Default::default(),
            }),
        }],
    )
    .await?;
    std::fs::write(format!("{ready}.tmp"), worker_id.to_string())?;
    std::fs::rename(format!("{ready}.tmp"), &ready)?;

    let (lines, mut commands) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            let _ = lines.send(line);
        }
    });
    let mut sequence = 0u64;
    // The end of the commands is an orderly stop.
    while let Some(line) = commands.recv().await {
        let EngineCommand {
            store,
            base,
            blocks,
        } = serde_json::from_str(&line)?;
        let chain = Chain { base, blocks };
        let common = serde_json::json!({
            "medium": "CPU", "group_idx": 0, "kv_cache_spec_kind": "full_attention",
            "ownership": "kvcr", "block_hashes": chain.ids(),
        });
        let mut event = common.as_object().unwrap().clone();
        if store {
            let mut tokens = chain.prompt();
            tokens.pop();
            event.insert("type".into(), "BlockStored".into());
            event.insert("parent_block_hash".into(), serde_json::Value::Null);
            event.insert("token_ids".into(), tokens.into());
            event.insert("block_size".into(), BLOCK_SIZE.into());
        } else {
            event.insert("type".into(), "BlockRemoved".into());
        }
        let batch = rmp_serde::to_vec(&(0.0, [event], Some(0)))?;
        let frames = vec![b"kv".to_vec(), sequence.to_be_bytes().to_vec(), batch];
        send_multipart(&raw, frames).await?;
        sequence += 1;
    }
    owner.close().await
}

/// A child process that dies with its handle.
struct Process(Child);

impl Process {
    fn signal(&mut self, signal: &str) -> Result<()> {
        let pid = self.0.id().to_string();
        ensure!(
            Command::new("kill")
                .args([signal, &pid])
                .status()?
                .success()
        );
        let start = Instant::now();
        while self.0.try_wait()?.is_none() {
            ensure!(start.elapsed() < Duration::from_secs(20), "still running");
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Engine {
    process: Process,
    worker: WorkerWithDpRank,
}

impl Engine {
    fn send(&mut self, store: bool, chain: Chain) -> Result<()> {
        let command = EngineCommand {
            store,
            base: chain.base,
            blocks: chain.blocks,
        };
        let stdin = self.process.0.stdin.as_mut().context("engine stopped")?;
        writeln!(stdin, "{}", serde_json::to_string(&command)?)?;
        Ok(stdin.flush()?)
    }

    fn store(&mut self, chain: Chain) -> Result<()> {
        self.send(true, chain)
    }

    fn evict(&mut self, chain: Chain) -> Result<()> {
        self.send(false, chain)
    }

    /// Withdraw the attachment and exit.
    fn detach(mut self) -> Result<()> {
        drop(self.process.0.stdin.take());
        ensure!(self.process.0.wait()?.success());
        Ok(())
    }

    fn kill(mut self) -> Result<()> {
        self.process.signal("-KILL")
    }
}

// ---- The fake Guard.

/// Sends the current message every second. `None` keeps the socket open and says nothing.
struct Guard {
    message: watch::Sender<Option<Vec<u8>>>,
    task: tokio::task::JoinHandle<()>,
}

fn list(endpoint: &str, incarnation: &str, ids: &[u64]) -> Option<Vec<u8>> {
    #[derive(serde::Serialize)]
    struct List<'a> {
        guard_endpoint: &'a str,
        guard_incarnation: &'a str,
        complete_native_ids: &'a [u64],
    }
    Some(
        rmp_serde::to_vec_named(&List {
            guard_endpoint: endpoint,
            guard_incarnation: incarnation,
            complete_native_ids: ids,
        })
        .unwrap(),
    )
}

impl Guard {
    async fn bind(port: u16, first: Option<Vec<u8>>) -> Result<Self> {
        let socket = bind_pub_socket(&format!("tcp://127.0.0.1:{port}")).await?;
        let (message, messages) = watch::channel(first);
        let task = tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            loop {
                tick.tick().await;
                let message = messages.borrow().clone();
                if let Some(message) = message {
                    send_multipart(&socket, vec![message]).await.unwrap();
                }
            }
        });
        Ok(Self { message, task })
    }

    fn set(&self, message: Option<Vec<u8>>) {
        self.message.send_replace(message);
    }

    /// Close the socket.
    async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
    }
}

// ---- The router side.

struct Cluster {
    directory: tempfile::TempDir,
    _policy: tempfile::NamedTempFile,
    endpoint: Endpoint,
    config: KvRouterConfig,
    workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    router: Arc<KvRouter>,
    guard_port: u16,
    engines: AtomicUsize,
}

impl Cluster {
    async fn new() -> Result<Self> {
        let _ = tracing_subscriber::fmt().with_env_filter("warn").try_init();
        let mut registry = RouterPluginRegistry::default();
        dynamo_router_policies::register(&mut registry)?;
        install_router_plugin_registry(registry);
        let mut policy = tempfile::NamedTempFile::new()?;
        writeln!(
            policy,
            "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {{shared_cache_multiplier: 0.5}}"
        )?;
        let directory = tempfile::tempdir()?;
        let endpoint = runtime(directory.path()).await?;
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            router_event_threads: 1,
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let (workers, receiver) = watch::channel(HashMap::new());
        let router = Arc::new(start_router(&endpoint, receiver, config.clone()).await?);
        Ok(Self {
            directory,
            _policy: policy,
            endpoint,
            config,
            workers,
            router,
            guard_port: free_port()?,
            engines: AtomicUsize::new(0),
        })
    }

    fn guard_config(&self, kv_state_endpoint: &str) -> serde_json::Value {
        serde_json::json!({
            "address": format!("tcp://127.0.0.1:{}", self.guard_port),
            "kv_state_endpoint": kv_state_endpoint,
            "owner_id": owner_id(GUARD_SLOT).to_string(),
            "block_size": BLOCK_SIZE,
        })
    }

    fn python(&self, log: &str) -> Result<Command> {
        let log = std::fs::File::options()
            .append(true)
            .create(true)
            .open(self.directory.path().with_extension(log))?;
        let mut command = Command::new(std::env::var("GUARD_TEST_PYTHON")?);
        command
            .env("DYN_NAMESPACE", NAMESPACE)
            .env("DYN_DISCOVERY_BACKEND", "file")
            .env("DYN_FILE_KV", self.directory.path())
            .stdout(log.try_clone()?)
            .stderr(log);
        Ok(command)
    }

    /// The real state-agent host, with or without a Guard.
    fn agent(&self, guard: Option<serde_json::Value>) -> Result<Process> {
        let mut command = self.python("agent.log")?;
        command.args(["-m", "dynamo.kv_state_agent"]);
        if let Ok(slots) = std::env::var("GUARD_TEST_SLOTS_PER_SOCKET") {
            command.args(["--slots-per-socket", &slots]);
        }
        if let Some(guard) = guard {
            for (flag, field) in [
                ("--guard-address", "address"),
                ("--guard-kv-state-endpoint", "kv_state_endpoint"),
                ("--guard-owner-id", "owner_id"),
                ("--guard-block-size", "block_size"),
            ] {
                let value = &guard[field];
                command.arg(flag).arg(
                    value
                        .as_str()
                        .map_or_else(|| value.to_string(), str::to_string),
                );
            }
        }
        Ok(Process(command.spawn()?))
    }

    fn agent_with_guard(&self) -> Result<Process> {
        self.agent(Some(self.guard_config(&self.endpoint.id().to_string())))
    }

    /// The same producer in a process of its own.
    fn producer(&self) -> Result<Process> {
        const SCRIPT: &str = "
import asyncio, signal, sys
from dynamo.llm import KvStateAgentHost
from dynamo.runtime import dynamo_worker

@dynamo_worker()
async def main(runtime):
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, runtime.shutdown)
    await KvStateAgentHost.run_guard(runtime.endpoint(sys.argv[1]), sys.argv[2])

asyncio.run(main())
";
        let guard = self.guard_config(&self.endpoint.id().to_string());
        let mut command = self.python("producer.log")?;
        command
            .args(["-c", SCRIPT])
            .arg(format!("{NAMESPACE}.kv_state_agent.guard"))
            .arg(guard.to_string());
        Ok(Process(command.spawn()?))
    }

    /// Start a worker, attach it to the running host and tell the router about it, instead of all
    /// workers before it.
    async fn engine(&self, process_local: bool) -> Result<Engine> {
        let number = self.engines.fetch_add(1, Ordering::Relaxed);
        let ready = self
            .directory
            .path()
            .with_extension(format!("engine{number}"));
        let log = std::fs::File::create(ready.with_extension(format!("engine{number}.log")))?;
        let mut command = Command::new(std::env::current_exe()?);
        command
            .args(["engine_process", "--exact", "--ignored", "--nocapture"])
            .env("GUARD_TEST_ENGINE", &ready)
            .env(
                "GUARD_TEST_PROCESS_LOCAL",
                if process_local { "1" } else { "0" },
            )
            .env("DYN_FILE_KV", self.directory.path())
            .stdin(Stdio::piped())
            .stdout(log.try_clone()?)
            .stderr(log);
        let process = Process(command.spawn()?);
        eventually("engine attached its intent", 40, async || ready.exists()).await?;
        let id = std::fs::read_to_string(&ready)?.parse()?;
        self.workers
            .send_replace(HashMap::from([(id, worker_config()?)]));
        Ok(Engine {
            process,
            worker: WorkerWithDpRank::new(id, 0),
        })
    }

    /// Wait until the router sees what `engine` stores, storing a new chain every time.
    async fn wait_attached(&self, engine: &mut Engine, seconds: u64) -> Result<Duration> {
        let mut base = 100 + 100 * self.engines.load(Ordering::Relaxed) as u32;
        eventually("router sees the engine's new blocks", seconds, async || {
            base += 1;
            let probe = Chain { base, blocks: 1 };
            engine.store(probe).unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
            view(&self.router, probe).await.held_by(engine) == 1
        })
        .await
    }

    /// A host with a Guard producer, and a worker that stored each chain exactly once. The Guard
    /// is not up yet.
    async fn with_engine(process_local: bool) -> Result<(Self, Process, Engine)> {
        let cluster = Self::new().await?;
        let agent = cluster.agent_with_guard()?;
        let engine = cluster.populated_engine(process_local).await?;
        Ok((cluster, agent, engine))
    }

    async fn populated_engine(&self, process_local: bool) -> Result<Engine> {
        let mut engine = self.engine(process_local).await?;
        self.wait_attached(&mut engine, 30).await?;
        for chain in [ENGINE, HELD, LATER] {
            engine.store(chain)?;
        }
        for chain in [HELD, LATER] {
            engine.evict(chain)?;
        }
        eventually("router sees the engine's blocks", 10, async || {
            view(&self.router, ENGINE).await.held_by(&engine) == 4
        })
        .await?;
        eventually("router sees the engine's evictions", 10, async || {
            view(&self.router, LATER).await.held_by(&engine) == 0
        })
        .await?;
        Ok(engine)
    }

    async fn wait_guard(
        &self,
        label: &str,
        seconds: u64,
        chain: Chain,
        expected: Seen,
    ) -> Result<Duration> {
        wait_guard(&self.router, label, seconds, chain, expected).await
    }

    async fn wait_hint(
        &self,
        label: &str,
        seconds: u64,
        chain: Chain,
        expected: Hint,
    ) -> Result<Duration> {
        eventually(label, seconds, async || {
            // Routing fails until the scheduler knows the worker.
            matches!(hint(&self.router, chain).await, Ok(hint) if hint == expected)
        })
        .await
    }

    /// Assert that nothing brings `chain` back for `seconds`.
    async fn never(&self, label: &str, seconds: u64, chain: Chain) -> Result<()> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(seconds) {
            ensure!(view(&self.router, chain).await.guard.is_none(), "{label}");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        println!("  {label}: for {seconds} s");
        Ok(())
    }

    /// Watch `chain` until [`Watch::finish`].
    fn watch(&self, chain: Chain, ok: impl Fn(View) -> bool + Send + Sync + 'static) -> Watch {
        let router = self.router.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let task = tokio::spawn(async move {
            let (mut samples, mut bad) = (0, 0);
            while !stopped.load(Ordering::Relaxed) {
                samples += 1;
                bad += usize::from(!ok(view(&router, chain).await));
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            (samples, bad)
        });
        Watch { stop, task }
    }

    /// Count the events of the Guard's source on the event plane.
    async fn count_guard_events(&self) -> Result<Arc<AtomicUsize>> {
        let mut events = EventSubscriber::for_endpoint_id(
            self.endpoint.drt(),
            &self.endpoint.id(),
            KV_STATE_EVENT_TOPIC_V2,
        )
        .await?
        .typed::<Vec<RouterEvent>>();
        let count = Arc::new(AtomicUsize::new(0));
        let counted = count.clone();
        tokio::spawn(async move {
            while let Some(Ok((_, batch))) = events.next().await {
                let guard = |event: &&RouterEvent| event.state_source == Some(owner_id(GUARD_SLOT));
                counted.fetch_add(batch.iter().filter(guard).count(), Ordering::Relaxed);
            }
        });
        Ok(count)
    }

    fn watch_engine(&self, engine: &Engine) -> Watch {
        let worker = engine.worker;
        self.watch(ENGINE, move |view| view.hits.get(&worker) == Some(&4))
    }
}

struct Watch {
    stop: Arc<AtomicBool>,
    task: tokio::task::JoinHandle<(usize, usize)>,
}

impl Watch {
    async fn finish(self, label: &str) -> Result<()> {
        self.stop.store(true, Ordering::Relaxed);
        let (samples, bad) = self.task.await?;
        println!("  {label}: {bad} bad of {samples} samples");
        ensure!(bad == 0 && samples > 10, "{label}");
        Ok(())
    }
}

fn worker_config() -> Result<ModelRuntimeConfig> {
    let mut worker = ModelRuntimeConfig::default();
    worker.set_engine_specific(
        KV_HINT_TRANSFER_CAPABILITY_KEY,
        KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    )?;
    worker.set_engine_specific(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, "aggregated")?;
    Ok(worker)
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

/// What the router's index holds of one chain.
struct View {
    /// Host-pinned prefix by worker.
    hits: HashMap<WorkerWithDpRank, usize>,
    /// The Guard's address and prefix.
    guard: Seen,
}

type Seen = Option<(String, usize)>;

impl View {
    fn held_by(&self, engine: &Engine) -> usize {
        self.hits.get(&engine.worker).copied().unwrap_or(0)
    }
}

async fn view(router: &KvRouter, chain: Chain) -> View {
    let hashes =
        compute_block_hash_for_seq(&chain.prompt(), BLOCK_SIZE, BlockHashOptions::default());
    let options = LowerTierQueryOptions {
        retain_kv_transfer_chain: true,
    };
    let matches = router
        .indexer()
        .find_matches_by_tier_with_options(hashes, options)
        .await
        .unwrap();
    let hits = matches
        .lower_tier
        .get(&StorageTier::HostPinned)
        .map(|tier| tier.hits.iter().map(|(worker, hits)| (*worker, *hits)));
    let guard = matches.kv_transfer_candidates().and_then(|candidates| {
        let snapshot = candidates.routing_snapshot.as_ref()?;
        candidates
            .owner_prefix_blocks
            .iter()
            .find_map(|(source, blocks)| {
                let KvTransferCandidateSource::CacheOwner(owner) = source else {
                    return None;
                };
                let source = snapshot.router_hint_source(*owner)?;
                let address = &source.metadata.source_control_endpoint;
                address
                    .contains("guard")
                    .then(|| (address.clone(), *blocks))
            })
    });
    View {
        hits: hits.into_iter().flatten().collect(),
        guard,
    }
}

type Hint = Option<(String, Vec<u64>)>;

/// The fetch hint of a routed request.
async fn hint(router: &KvRouter, chain: Chain) -> Result<Hint> {
    let decision = router
        .find_best_match_details_with_policy_class(
            Some("guard-fetch"),
            &chain.prompt(),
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
    Ok(kv_hint.map(|hint| {
        let payload = &hint.actions[0].payload;
        (
            payload["source_control_endpoint"]
                .as_str()
                .unwrap()
                .to_string(),
            serde_json::from_value(payload["block_hashes"].clone()).unwrap(),
        )
    }))
}

fn held(address: &str, blocks: usize) -> Seen {
    Some((address.to_string(), blocks))
}

fn fetch(address: &str, chain: Chain) -> Hint {
    Some((address.to_string(), chain.ids()))
}

async fn eventually(
    label: &str,
    seconds: u64,
    mut done: impl AsyncFnMut() -> bool,
) -> Result<Duration> {
    let start = Instant::now();
    while !done().await {
        ensure!(
            start.elapsed() < Duration::from_secs(seconds),
            "{label}: not within {seconds} s"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    println!("  {label}: {:.2} s", start.elapsed().as_secs_f64());
    Ok(start.elapsed())
}

async fn wait_guard(
    router: &KvRouter,
    label: &str,
    seconds: u64,
    chain: Chain,
    expected: Seen,
) -> Result<Duration> {
    eventually(label, seconds, async || {
        view(router, chain).await.guard == expected
    })
    .await
}

// ---- The cases.

/// Also covers a host that starts before its Guard.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_1_guard_beside_an_engine_slot() -> Result<()> {
    let (cluster, _agent, engine) = Cluster::with_engine(true).await?;
    ensure!(hint(&cluster.router, HELD).await?.is_none());
    let steady = cluster.watch_engine(&engine);
    let _guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard(
            "Guard bound to its blocks visible",
            15,
            HELD,
            held(GUARD, 4),
        )
        .await?;
    ensure!(hint(&cluster.router, HELD).await? == fetch(GUARD, HELD));
    ensure!(view(&cluster.router, HELD).await.held_by(&engine) == 0);
    let kept = view(&cluster.router, ENGINE).await;
    ensure!(kept.held_by(&engine) == 4 && kept.guard.is_none());
    ensure!(hint(&cluster.router, ENGINE).await?.is_none());
    steady.finish("engine slot during the Guard's start").await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_2_guard_restart() -> Result<()> {
    let (cluster, _agent, engine) = Cluster::with_engine(true).await?;
    let steady = cluster.watch_engine(&engine);
    let guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("first list visible", 15, HELD, held(GUARD, 4))
        .await?;

    guard.stop().await;
    let guard = Guard::bind(cluster.guard_port, list(RESTARTED_GUARD, "2", &LATER.ids())).await?;
    cluster
        .wait_guard(
            "quick restart to new list visible",
            15,
            LATER,
            held(RESTARTED_GUARD, 4),
        )
        .await?;
    ensure!(view(&cluster.router, HELD).await.guard.is_none());

    guard.stop().await;
    let guard = Guard::bind(cluster.guard_port, list(GUARD, "3", &[])).await?;
    cluster
        .wait_guard(
            "quick restart with an empty list to old blocks gone",
            15,
            LATER,
            None,
        )
        .await?;
    guard.set(list(GUARD, "3", &HELD.ids()));
    cluster
        .wait_guard("its first blocks visible", 15, HELD, held(GUARD, 4))
        .await?;
    steady.finish("engine slot during Guard restarts").await
}

/// The whole host restarts while the worker and the Guard stay up.
async fn host_restart(signal: &str) -> Result<()> {
    let (cluster, mut agent, mut engine) = Cluster::with_engine(true).await?;
    let _guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("before the restart", 15, HELD, held(GUARD, 4))
        .await?;

    agent.signal(signal)?;
    println!("  host stopped with {signal}, new host started");
    let _agent = cluster.agent_with_guard()?;
    cluster
        .wait_guard("Guard's blocks withdrawn", 30, HELD, None)
        .await?;
    eventually("engine's blocks withdrawn", 30, async || {
        view(&cluster.router, ENGINE).await.held_by(&engine) == 0
    })
    .await?;
    // The worker stays up, and keeps storing and evicting everything.
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(60) {
        for chain in [ENGINE, HELD] {
            engine.evict(chain)?;
            engine.store(chain)?;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        ensure!(
            view(&cluster.router, HELD).await.guard.is_none(),
            "Guard is back"
        );
        ensure!(
            view(&cluster.router, ENGINE).await.held_by(&engine) == 0,
            "worker is back"
        );
    }
    println!("  worker stores all the time: neither slot nor Guard is back within 60 s");

    println!("  worker restarted");
    engine.detach()?;
    let mut engine = cluster.engine(true).await?;
    cluster.wait_attached(&mut engine, 30).await?;
    cluster
        .never(
            "the new worker is attached, Guard's blocks not back",
            10,
            HELD,
        )
        .await?;
    engine.store(HELD)?;
    cluster
        .wait_guard(
            "the new worker stored them once to Guard's blocks back",
            15,
            HELD,
            held(GUARD, 4),
        )
        .await?;
    engine.evict(HELD)?;
    cluster
        .wait_hint("and hinted", 5, HELD, fetch(GUARD, HELD))
        .await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_3_host_restart_after_sigterm() -> Result<()> {
    host_restart("-TERM").await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_3_host_restart_after_sigkill() -> Result<()> {
    host_restart("-KILL").await
}

/// Only the producer restarts, as a process of its own like in 26edb17b.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_3_producer_restart_only() -> Result<()> {
    let cluster = Cluster::new().await?;
    let _agent = cluster.agent(None)?;
    let mut producer = cluster.producer()?;
    let mut engine = cluster.populated_engine(true).await?;
    let steady = cluster.watch_engine(&engine);
    let _guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("before the restart", 15, HELD, held(GUARD, 4))
        .await?;

    producer.signal("-TERM")?;
    let _producer = cluster.producer()?;
    cluster
        .wait_guard("blocks withdrawn", 15, HELD, None)
        .await?;
    cluster
        .never("worker silent, Guard's blocks not back", 15, HELD)
        .await?;
    engine.store(HELD)?;
    cluster
        .wait_guard(
            "worker stored them once to Guard's blocks back",
            15,
            HELD,
            held(GUARD, 4),
        )
        .await?;
    steady
        .finish("engine slot during the producer's restart")
        .await
}

/// For comparison: the host restarts while the producer runs in a process of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_3_host_restart_with_a_separate_producer() -> Result<()> {
    let cluster = Cluster::new().await?;
    let mut agent = cluster.agent(None)?;
    let _producer = cluster.producer()?;
    let engine = cluster.populated_engine(true).await?;
    let _guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("before the restart", 15, HELD, held(GUARD, 4))
        .await?;
    let steady = cluster.watch(HELD, |view| view.guard == held(GUARD, 4));
    agent.signal("-TERM")?;
    let _agent = cluster.agent(None)?;
    eventually("engine's blocks withdrawn", 30, async || {
        view(&cluster.router, ENGINE).await.held_by(&engine) == 0
    })
    .await?;
    tokio::time::sleep(Duration::from_secs(20)).await;
    steady
        .finish("Guard's blocks during the host's restart")
        .await?;
    ensure!(hint(&cluster.router, HELD).await? == fetch(GUARD, HELD));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_4_silent_and_unreachable_guard() -> Result<()> {
    let (cluster, _agent, engine) = Cluster::with_engine(true).await?;
    let steady = cluster.watch_engine(&engine);
    let blocks = list(GUARD, "1", &HELD.ids());
    let guard = Guard::bind(cluster.guard_port, blocks.clone()).await?;
    cluster
        .wait_guard("visible", 15, HELD, held(GUARD, 4))
        .await?;

    guard.set(None);
    cluster
        .wait_guard("silent to withdrawn", 6, HELD, None)
        .await?;
    guard.set(blocks.clone());
    cluster
        .wait_guard("speaks again to visible", 15, HELD, held(GUARD, 4))
        .await?;

    guard.stop().await;
    cluster
        .wait_guard("socket closed to withdrawn", 6, HELD, None)
        .await?;
    tokio::time::sleep(Duration::from_secs(20)).await;
    let _guard = Guard::bind(cluster.guard_port, blocks).await?;
    cluster
        .wait_guard(
            "bound again after 20 s to visible",
            15,
            HELD,
            held(GUARD, 4),
        )
        .await?;
    steady
        .finish("engine slot during the Guard's silence")
        .await
}

/// The Guard's host disappears without closing the connection, and comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_4_guard_vanishes_without_closing() -> Result<()> {
    let (cluster, _agent, _engine) = Cluster::with_engine(true).await?;
    // A wire between the two. It forwards connections of its current period, and never closes one.
    let (period, periods) = watch::channel((0, true));
    let wire = tokio::net::TcpListener::bind(("127.0.0.1", cluster.guard_port)).await?;
    let guard_port = free_port()?;
    tokio::spawn(async move {
        while let Ok((mut agent, _)) = wire.accept().await {
            let mut periods = periods.clone();
            tokio::spawn(async move {
                let current = *periods.borrow_and_update();
                let mut guard = None;
                if current.1 {
                    guard = tokio::net::TcpStream::connect(("127.0.0.1", guard_port))
                        .await
                        .ok();
                }
                if let Some(guard) = &mut guard {
                    tokio::select! {
                        _ = tokio::io::copy_bidirectional(&mut agent, guard) => {}
                        _ = periods.changed() => {}
                    }
                }
                std::future::pending::<()>().await;
                drop((agent, guard));
            });
        }
    });
    let _guard = Guard::bind(guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("visible", 15, HELD, held(GUARD, 4))
        .await?;
    period.send_replace((1, false));
    cluster
        .wait_guard("vanished to withdrawn", 6, HELD, None)
        .await?;
    tokio::time::sleep(Duration::from_secs(10)).await;
    period.send_replace((2, true));
    cluster
        .wait_guard(
            "same address answers again to visible",
            60,
            HELD,
            held(GUARD, 4),
        )
        .await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_5_and_6_unchanged_and_shorter_list() -> Result<()> {
    let (cluster, _agent, engine) = Cluster::with_engine(true).await?;
    let count = cluster.count_guard_events().await?;
    let steady = cluster.watch_engine(&engine);
    let ids = HELD.ids();
    let guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &ids)).await?;
    cluster
        .wait_guard("visible", 15, HELD, held(GUARD, 4))
        .await?;
    // The counter may have missed the first events of the Guard's new source. A change proves
    // that it hears the source now.
    guard.set(list(GUARD, "1", &ids[..3]));
    cluster
        .wait_guard(
            "one block dropped from the list to gone",
            5,
            HELD,
            held(GUARD, 3),
        )
        .await?;
    guard.set(list(GUARD, "1", &ids));
    cluster
        .wait_guard("listed again to visible", 5, HELD, held(GUARD, 4))
        .await?;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let before = count.load(Ordering::Relaxed);
    ensure!(before >= 2, "the counter hears nothing");

    let unchanged = cluster.watch(HELD, |view| view.guard == held(GUARD, 4));
    tokio::time::sleep(Duration::from_secs(20)).await;
    unchanged
        .finish("Guard's blocks during 20 unchanged lists")
        .await?;
    let after = count.load(Ordering::Relaxed);
    println!("  Guard events before: {before}, after: {after}");
    ensure!(after == before);
    steady.finish("engine slot").await
}

/// 16,384 blocks, with one router following from the start and one that joins during the publish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn case_7_late_router_with_a_full_list() -> Result<()> {
    let (cluster, _agent, mut engine) = Cluster::with_engine(true).await?;
    let chains: Vec<Chain> = (0..256)
        .map(|index| Chain {
            base: 1000 + index,
            blocks: 64,
        })
        .collect();
    for chain in &chains {
        engine.store(*chain)?;
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let last = chains[255];
    eventually("router sees the engine's 16,384 blocks", 60, async || {
        view(&cluster.router, last).await.held_by(&engine) == 64
    })
    .await?;
    let ids: Vec<u64> = chains.iter().flat_map(|chain| chain.ids()).collect();
    let message = list(GUARD, "1", &ids);
    println!(
        "  message: {} blocks, {} bytes",
        ids.len(),
        message.as_ref().unwrap().len()
    );
    let complete = async |router: &KvRouter| {
        for chain in &chains {
            if view(router, *chain).await.guard != held(GUARD, 64) {
                return false;
            }
        }
        true
    };
    let count = cluster.count_guard_events().await?;
    let start = Instant::now();
    let _guard = Guard::bind(cluster.guard_port, message).await?;
    eventually("Guard's owner is publishing", 30, async || {
        count.load(Ordering::Relaxed) >= 4000
    })
    .await?;
    let during = start_router(
        &cluster.endpoint,
        cluster.workers.subscribe(),
        cluster.config.clone(),
    )
    .await?;
    let published = count.load(Ordering::Relaxed);
    println!("  second router started after {published} of 16384 events");
    ensure!(
        published < 12_000,
        "too late to be a router that joins during the publish"
    );
    eventually("first router has all blocks", 120, async || {
        complete(&cluster.router).await
    })
    .await?;
    println!(
        "  Guard bound to all visible: {:.2} s",
        start.elapsed().as_secs_f64()
    );
    eventually("second router has all blocks", 120, async || {
        complete(&during).await
    })
    .await?;
    println!("  events in the end: {}", count.load(Ordering::Relaxed));
    let start = Instant::now();
    let late = start_router(
        &cluster.endpoint,
        cluster.workers.subscribe(),
        cluster.config.clone(),
    )
    .await?;
    eventually("router that joined later has all blocks", 120, async || {
        complete(&late).await
    })
    .await?;
    println!(
        "  later router started to all visible: {:.2} s",
        start.elapsed().as_secs_f64()
    );
    ensure!(view(&late, ENGINE).await.held_by(&engine) == 4);
    Ok(())
}

/// How long 16,384 blocks take, and when a list that arrives meanwhile is published.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn newer_list_during_a_long_publish() -> Result<()> {
    let (cluster, _agent, mut engine) = Cluster::with_engine(true).await?;
    let chains: Vec<Chain> = (0..256)
        .map(|index| Chain {
            base: 1000 + index,
            blocks: 64,
        })
        .collect();
    for chain in &chains {
        engine.store(*chain)?;
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    eventually("router sees the engine's 16,384 blocks", 60, async || {
        view(&cluster.router, chains[255]).await.held_by(&engine) == 64
    })
    .await?;
    let mut events = EventSubscriber::for_endpoint_id(
        cluster.endpoint.drt(),
        &cluster.endpoint.id(),
        KV_STATE_EVENT_TOPIC_V2,
    )
    .await?
    .typed::<Vec<RouterEvent>>();
    let ids: Vec<u64> = chains.iter().flat_map(|chain| chain.ids()).collect();
    let guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &ids)).await?;
    // The newer list drops the first chain and adds another one.
    let mut newer = list(GUARD, "1", &[&ids[64..], &LATER.ids()].concat());
    let (mut heard, mut first, mut sent, mut replaced) = (0, None, None, None);
    let deadline = tokio::time::sleep(Duration::from_secs(60));
    tokio::pin!(deadline);
    // The first list, 64 removals and 4 more blocks. The first events can go unheard.
    while replaced.is_none_or(|(_, at): (usize, Instant)| at.elapsed() < Duration::from_secs(2)) {
        let batch = tokio::select! {
            _ = &mut deadline => anyhow::bail!("the newer list was not published"),
            _ = tokio::time::sleep(Duration::from_millis(100)) => continue,
            batch = events.next() => batch.context("the event stream ended")??.1,
        };
        for event in batch {
            if event.state_source != Some(owner_id(GUARD_SLOT)) {
                continue;
            }
            first.get_or_insert_with(Instant::now);
            let removal = matches!(
                event.event.data,
                dynamo_kv_events::event::KvCacheEventData::Removed(_)
            );
            if removal && replaced.is_none() {
                replaced = Some((heard, Instant::now()));
            }
            heard += 1;
            if heard == 1000 {
                guard.set(newer.take());
                sent = Some(Instant::now());
            }
        }
    }
    let (first, sent) = (first.unwrap(), sent.unwrap());
    let (before, at) = replaced.unwrap();
    println!(
        "  first event to the newer list's first event: {:.2} s, after {before} events",
        (at - first).as_secs_f64()
    );
    println!(
        "  newer list set to its first event: {:.2} s; events in all: {heard}",
        (at - sent).as_secs_f64()
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn producer_failures_leave_the_engine_slot_alone() -> Result<()> {
    let (cluster, agent, engine) = Cluster::with_engine(true).await?;
    let steady = cluster.watch_engine(&engine);
    let guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("visible", 15, HELD, held(GUARD, 4))
        .await?;
    guard.set(Some(b"not a list".to_vec()));
    cluster
        .wait_guard("only unreadable messages to withdrawn", 6, HELD, None)
        .await?;
    tokio::time::sleep(Duration::from_secs(3)).await;
    guard.set(list(GUARD, "1", &HELD.ids()));
    cluster
        .wait_guard("readable again to visible", 15, HELD, held(GUARD, 4))
        .await?;
    steady
        .finish("engine slot during unreadable messages")
        .await?;
    engine.detach()?;
    drop(agent);

    // A producer that fails outright.
    let cluster = Cluster::new().await?;
    let _agent = cluster.agent(Some(cluster.guard_config("elsewhere/worker/generate")))?;
    let engine = cluster.populated_engine(true).await?;
    let steady = cluster.watch_engine(&engine);
    tokio::time::sleep(Duration::from_secs(10)).await;
    steady
        .finish("engine slot after the producer failed")
        .await?;
    let log = std::fs::read_to_string(cluster.directory.path().with_extension("agent.log"))?;
    ensure!(
        log.contains("Stopped publishing KVCR Guard blocks"),
        "the producer did not fail"
    );
    Ok(())
}

/// The worker that stored the Guard's blocks goes away, and a new one attaches.
async fn worker_replacement(kill: bool, process_local: bool) -> Result<()> {
    let (cluster, _agent, engine) = Cluster::with_engine(process_local).await?;
    let guard = Guard::bind(cluster.guard_port, list(GUARD, "1", &HELD.ids())).await?;
    cluster
        .wait_guard("before the replacement", 15, HELD, held(GUARD, 4))
        .await?;
    let steady = cluster.watch(HELD, |view| view.guard == held(GUARD, 4));
    let old = engine.worker;
    if kill {
        engine.kill()?;
    } else {
        engine.detach()?;
    }
    println!("  old worker gone (kill: {kill}, process-local inventory: {process_local})");
    cluster.workers.send_replace(HashMap::new());
    tokio::time::sleep(Duration::from_secs(15)).await;

    let mut engine = cluster.engine(process_local).await?;
    ensure!(engine.worker != old);
    cluster
        .wait_hint(
            "new worker known to the router to hint for the Guard's blocks",
            10,
            HELD,
            fetch(GUARD, HELD),
        )
        .await?;
    cluster.wait_attached(&mut engine, 30).await?;
    steady
        .finish("Guard's blocks during the replacement")
        .await?;

    // Blocks that only the old worker described, and that the Guard lists only now.
    guard.set(list(GUARD, "1", &[HELD.ids(), LATER.ids()].concat()));
    cluster
        .wait_hint(
            "first listed after the old worker was gone",
            10,
            LATER,
            fetch(GUARD, LATER),
        )
        .await?;
    // The Guard's owner is rebuilt from the join data alone.
    guard.set(None);
    cluster
        .wait_guard("Guard silent to withdrawn", 6, HELD, None)
        .await?;
    guard.set(list(GUARD, "1", &[HELD.ids(), LATER.ids()].concat()));
    cluster
        .wait_hint("Guard back to hint", 15, HELD, fetch(GUARD, HELD))
        .await?;
    // Longer than any lease in this setup.
    let steady = cluster.watch(HELD, |view| view.guard == held(GUARD, 4));
    tokio::time::sleep(Duration::from_secs(45)).await;
    steady.finish("Guard's blocks for 45 s more").await?;
    ensure!(hint(&cluster.router, HELD).await? == fetch(GUARD, HELD));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn worker_replacement_after_detach() -> Result<()> {
    worker_replacement(false, true).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn worker_replacement_after_kill() -> Result<()> {
    worker_replacement(true, true).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs GUARD_TEST_PYTHON and its own process"]
async fn worker_replacement_after_kill_with_durable_inventory() -> Result<()> {
    worker_replacement(true, false).await
}
