// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evidence, not a CI test: a real KVCR Guard, the real `python -m dynamo.kv_state_agent` that
//! listens to it, the real router, and real KVCR Workers that fill the Guard and pull from it.
//!
//! Stand-ins: the engine (a process that attaches like a worker and publishes the raw KV events
//! that the KVCR Worker core reported), the sender of the `kv.move` hint, and worker discovery
//! and the request path, which this process plays for the router.
//!
//! Needs `GUARD_E2E_DYNAMO_PYTHON` and `GUARD_E2E_KVCR_PYTHON`, Pythons with Dynamo and with KVCR,
//! and `GUARD_E2E_LOGS`, an empty directory.

use std::{
    collections::{BTreeSet, HashMap},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
};
use dynamo_kv_indexer::host::{LowerTierQueryOptions, RouterHintSourceMetadata};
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
    transports::zmq::sockets::{bind_pub_socket, connect_sub_socket, send_multipart},
};
use dynamo_state_sync::membership::{
    KvSourceMembershipCoordinator, kv_state_agent::KvStateIngressProtocol,
};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::watch;

const NAMESPACE: &str = "guard-e2e";
const BLOCK_SIZE: u32 = 64;
const GUARD_SLOT: u8 = 4;
const DIGEST: &str = "guard-e2e-digest";
const BLOCK_BYTES: usize = 1 << 20;
/// 16 blocks.
const GUARD_POOL_GB: &str = "0.015625";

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

/// The blocks of prompt `base`, `count` of them.
fn chain(base: u32, count: u32) -> Vec<Vec<u32>> {
    let first = base * 10_000;
    (0..count)
        .map(|block| (first + block * BLOCK_SIZE..first + (block + 1) * BLOCK_SIZE).collect())
        .collect()
}

// ---- The stand-in for the engine: it publishes the events it is given, one per line.

/// Entry point of the engine process, not a test.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "entry point of the engine process"]
async fn engine_process() -> Result<()> {
    let Ok(config) = std::env::var("GUARD_E2E_ENGINE") else {
        return Ok(());
    };
    let config: Value = serde_json::from_str(&config)?;
    let endpoint = runtime(Path::new(&std::env::var("DYN_FILE_KV")?)).await?;
    let worker_id = endpoint.drt().connection_id();
    let address = format!("tcp://127.0.0.1:{}", free_port()?);
    let raw = bind_pub_socket(&address).await?;
    let owner = owner_id(serde_json::from_value(config["slot"].clone())?);
    let _attachment = KvStateAttachmentOwner::start(
        endpoint.clone(),
        worker_id,
        vec![KvStateAttachmentDescriptor {
            cache_owner_id: owner,
            worker: WorkerWithDpRank::new(worker_id, 0),
            kv_state_endpoint: endpoint.id(),
            indexer_domain_id: owner.pool().indexer_domain(),
            kv_block_size: BLOCK_SIZE,
            ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
            raw_zmq_endpoint: address,
            raw_topic: "kv".to_string(),
            image_token_id: None,
            video_token_id: None,
            engine_owned_mm_identity: false,
            mm_request_cache_scope: false,
            process_local_inventory: true,
            router_hint_source: Some(RouterHintSourceMetadata {
                source_control_endpoint: config["control"].as_str().unwrap().to_string(),
                worker_type: "aggregated".to_string(),
                topology_domains: Default::default(),
            }),
        }],
    )
    .await?;
    let ready = config["ready"].as_str().unwrap();
    std::fs::write(format!("{ready}.tmp"), worker_id.to_string())?;
    std::fs::rename(format!("{ready}.tmp"), ready)?;

    let (lines, mut events) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            let _ = lines.send(line);
        }
    });
    let mut sequence = 0u64;
    while let Some(line) = events.recv().await {
        let event: Value = serde_json::from_str(&line)?;
        let batch = rmp_serde::to_vec(&(0.0, [event], Some(0)))?;
        let frames = vec![b"kv".to_vec(), sequence.to_be_bytes().to_vec(), batch];
        send_multipart(&raw, frames).await?;
        sequence += 1;
    }
    Ok(())
}

/// A child process that dies with its handle.
struct Process(Child);

impl Process {
    fn kill(&mut self) -> Result<()> {
        self.0.kill()?;
        self.0.wait()?;
        Ok(())
    }

    fn write(&mut self, line: &Value) -> Result<()> {
        let stdin = self.0.stdin.as_mut().context("no stdin")?;
        writeln!(stdin, "{line}")?;
        Ok(stdin.flush()?)
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A real KVCR Worker core in one process, and the engine that publishes its events in another.
struct Worker {
    kvcr: Process,
    answers: BufReader<ChildStdout>,
    control: String,
    engine: Process,
    id: WorkerWithDpRank,
}

impl Worker {
    fn answer(&mut self) -> Result<Value> {
        let mut line = String::new();
        ensure!(self.answers.read_line(&mut line)? > 0, "the Worker exited");
        Ok(serde_json::from_str(&line)?)
    }

    /// Run a command in the KVCR Worker and publish the events that KVCR reported.
    fn call(&mut self, op: &str, mut command: Value) -> Result<Value> {
        command["op"] = op.into();
        self.kvcr.write(&command)?;
        let answer = self.answer()?;
        for event in answer["events"].as_array().context("no events")? {
            self.engine.write(event)?;
        }
        ensure!(answer["error"].is_null(), "{op}: {}", answer["error"]);
        Ok(answer)
    }

    fn store(&mut self, chain: &[Vec<u32>]) -> Result<Vec<u64>> {
        let answer = self.call("store", json!({"chain": chain}))?;
        let hashes: Vec<u64> = serde_json::from_value(answer["hashes"].clone())?;
        // The events name the blocks in the order KVCR finished them.
        let stored: BTreeSet<u64> = answer["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| event["type"] == "BlockStored")
            .map(|event| event["block_hashes"][0].as_u64().unwrap())
            .collect();
        ensure!(stored == hashes.iter().copied().collect(), "{answer}");
        Ok(hashes)
    }

    fn pull(&mut self, chain: &[Vec<u32>], hint: &Value) -> Result<()> {
        let answer = self.call("pull", json!({"chain": chain, "hint": hint}))?;
        println!(
            "    pull of {} blocks in {} ms, right bytes {}, status with the hint {}",
            chain.len(),
            answer["ms"],
            answer["right_bytes"],
            answer["query"][0]
        );
        let right: Vec<bool> = serde_json::from_value(answer["right_bytes"].clone())?;
        ensure!(right == vec![true; chain.len()], "wrong bytes");
        Ok(())
    }

    fn kill(mut self) -> Result<()> {
        self.kvcr.kill()?;
        self.engine.kill()
    }
}

struct Cluster {
    logs: PathBuf,
    discovery: PathBuf,
    _policy: tempfile::NamedTempFile,
    workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    router: KvRouter,
    endpoint: Endpoint,
    control_port: u16,
    feed_port: u16,
}

/// One list of the Guard, read from its port with no Dynamo code involved.
#[derive(serde::Deserialize, Debug)]
struct Feed {
    guard_endpoint: String,
    guard_incarnation: String,
    complete_native_ids: BTreeSet<u64>,
}

impl Cluster {
    async fn new() -> Result<Self> {
        let logs = PathBuf::from(std::env::var("GUARD_E2E_LOGS")?);
        let discovery = logs.join("discovery");
        std::fs::create_dir(&discovery)?;
        let _ = tracing_subscriber::fmt().with_env_filter("warn").try_init();
        let mut registry = RouterPluginRegistry::default();
        dynamo_router_policies::register(&mut registry)?;
        install_router_plugin_registry(registry);
        let mut policy = tempfile::NamedTempFile::new()?;
        writeln!(
            policy,
            "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {{shared_cache_multiplier: 0.5}}"
        )?;
        let endpoint = runtime(&discovery).await?;
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            router_event_threads: 1,
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let (workers, receiver) = watch::channel(HashMap::new());
        let membership = KvSourceMembershipCoordinator::start(
            endpoint.id(),
            receiver.clone(),
            endpoint.drt().discovery(),
        )
        .subscribe();
        let router = KvRouter::new_with_worker_role(
            endpoint.clone(),
            endpoint.client().await?,
            receiver,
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
        .await?;
        Ok(Self {
            logs,
            discovery,
            _policy: policy,
            workers,
            router,
            endpoint,
            control_port: free_port()?,
            feed_port: free_port()?,
        })
    }

    fn command(&self, python: &str, log: &str) -> Result<Command> {
        let log = std::fs::File::options()
            .append(true)
            .create(true)
            .open(self.logs.join(log))?;
        let mut command = Command::new(python);
        command
            .env("DYN_NAMESPACE", NAMESPACE)
            .env("DYN_DISCOVERY_BACKEND", "file")
            .env("DYN_FILE_KV", &self.discovery)
            .env("DYN_EVENT_PLANE", "zmq")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        Ok(command)
    }

    fn spawn(&self, mut command: Command) -> Result<Process> {
        let arguments: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy())
            .collect();
        println!("    $ python {}", arguments.join(" "));
        Ok(Process(command.spawn()?))
    }

    /// The state agent that hosts the engines' slots.
    fn agent(&self) -> Result<Process> {
        let python = std::env::var("GUARD_E2E_DYNAMO_PYTHON")?;
        let mut command = self.command(&python, "agent.log")?;
        command.args(["-m", "dynamo.kv_state_agent"]);
        self.spawn(command)
    }

    fn listener(&self) -> Result<Process> {
        let python = std::env::var("GUARD_E2E_DYNAMO_PYTHON")?;
        let mut command = self.command(&python, "listener.log")?;
        command
            .args(["-m", "dynamo.kv_state_agent", "--guard-address"])
            .arg(format!("tcp://127.0.0.1:{}", self.feed_port))
            .arg("--guard-kv-state-endpoint")
            .arg(self.endpoint.id().to_string())
            .arg("--guard-owner-id")
            .arg(owner_id(GUARD_SLOT).to_string())
            .arg("--guard-block-size")
            .arg(BLOCK_SIZE.to_string());
        self.spawn(command)
    }

    /// The Guard, on the same ports and paths each time.
    fn guard(&self) -> Result<Process> {
        let python = std::env::var("GUARD_E2E_KVCR_PYTHON")?;
        let pool = self.logs.join("pool");
        std::fs::create_dir_all(&pool)?;
        let mut command = self.command(&python, "guard.log")?;
        command
            .args(["-m", "kvcr.service.server", "--guard-count", "1"])
            .args(["--pool-sizes-gb", GUARD_POOL_GB])
            .args(["--compatibility-digest", DIGEST])
            .args(["--control-advertise-host", "127.0.0.1"])
            .args(["--vllm-group-count", "1", "--socket-path"])
            .arg(self.logs.join("s"))
            .arg("--pool-dir")
            .arg(pool)
            .arg("--control-port")
            .arg(self.control_port.to_string())
            .arg("--residency-port")
            .arg(self.feed_port.to_string());
        self.spawn(command)
    }

    fn guard_address(&self) -> String {
        format!("tcp://127.0.0.1:{}", self.control_port)
    }

    /// Start a Worker and make it the only one the router knows.
    async fn worker(&self, name: &str, slot: u8) -> Result<Worker> {
        let python = std::env::var("GUARD_E2E_KVCR_PYTHON")?;
        let mut command = self.command(&python, &format!("{name}.log"))?;
        command
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/guard_e2e_worker.py"))
            .args(["--name", name, "--digest", DIGEST, "--block-bytes"])
            .arg(BLOCK_BYTES.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let mut kvcr = self.spawn(command)?;
        let mut answers = BufReader::new(kvcr.0.stdout.take().unwrap());
        let mut line = String::new();
        answers.read_line(&mut line)?;
        let hello: Value = serde_json::from_str(&line).context("the Worker did not start")?;
        let control = hello["endpoint"].as_str().unwrap().to_string();

        let ready = self.logs.join(format!("{name}.ready"));
        let log = std::fs::File::create(self.logs.join(format!("{name}-engine.log")))?;
        let engine = Command::new(std::env::current_exe()?)
            .args(["engine_process", "--exact", "--ignored", "--nocapture"])
            .env(
                "GUARD_E2E_ENGINE",
                json!({"slot": slot, "control": control, "ready": ready}).to_string(),
            )
            .env("DYN_FILE_KV", &self.discovery)
            .stdin(Stdio::piped())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()?;
        let engine = Process(engine);
        eventually("engine attached", 40, async || ready.exists()).await?;
        let id = std::fs::read_to_string(&ready)?.parse()?;
        let mut config = ModelRuntimeConfig::default();
        config.set_engine_specific(
            KV_HINT_TRANSFER_CAPABILITY_KEY,
            KV_HINT_TRANSFER_NATIVE_BLOCK_IDS_V1,
        )?;
        config.set_engine_specific(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, "aggregated")?;
        self.workers.send_replace(HashMap::from([(id, config)]));
        println!("    {name}: worker ID {id:x}, KVCR control endpoint {control}");
        Ok(Worker {
            kvcr,
            answers,
            control,
            engine,
            id: WorkerWithDpRank::new(id, 0),
        })
    }

    /// The hint of a request for `chain`, as it goes to the selected worker.
    async fn hint(&self, chain: &[Vec<u32>]) -> Result<Option<Value>> {
        let mut prompt = chain.concat();
        prompt.push(1);
        let decision = self
            .router
            .find_best_match_details_with_policy_class(
                Some("guard-fetch"),
                &prompt,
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
        self.router.free("guard-fetch").await?;
        Ok(kv_hint.map(serde_json::to_value).transpose()?)
    }

    /// Wait until a request for `chain` is told to fetch exactly `hashes` from the Guard.
    async fn wait_hint(
        &self,
        label: &str,
        seconds: u64,
        chain: &[Vec<u32>],
        hashes: &[u64],
    ) -> Result<Value> {
        let mut last = json!(null);
        let result = eventually(label, seconds, async || {
            // Routing fails until the scheduler knows the worker.
            last = match self.hint(chain).await {
                Ok(hint) => hint.unwrap_or_default(),
                Err(error) => json!(error.to_string()),
            };
            last["actions"].as_array().is_some_and(|actions| {
                actions.len() == 1
                    && actions[0]["action_type"] == "kv.fetch"
                    && actions[0]["payload"]["source_control_endpoint"] == self.guard_address()
                    && actions[0]["payload"]["block_hashes"] == json!(hashes)
            })
        })
        .await;
        result.with_context(|| format!("expected {hashes:?}; last hint: {last}"))?;
        Ok(last)
    }

    async fn wait_no_hint(
        &self,
        label: &str,
        seconds: u64,
        chain: &[Vec<u32>],
    ) -> Result<Duration> {
        eventually(label, seconds, async || {
            matches!(self.hint(chain).await, Ok(None))
        })
        .await
    }

    /// How many blocks of `chain` the router's index gives to `worker` in host memory.
    async fn held_by(&self, worker: &Worker, chain: &[Vec<u32>]) -> usize {
        let hashes =
            compute_block_hash_for_seq(&chain.concat(), BLOCK_SIZE, BlockHashOptions::default());
        let options = LowerTierQueryOptions {
            retain_kv_transfer_chain: true,
        };
        let matches = self
            .router
            .indexer()
            .find_matches_by_tier_with_options(hashes, options)
            .await
            .unwrap();
        matches
            .lower_tier
            .get(&StorageTier::HostPinned)
            .and_then(|tier| tier.hits.get(&worker.id).copied())
            .unwrap_or(0)
    }

    /// Store new one-block chains until the router sees one: the whole event path is up.
    async fn wait_attached(&self, worker: &mut Worker, base: u32) -> Result<()> {
        let mut base = base;
        eventually("router sees the Worker's new blocks", 30, async || {
            base += 1;
            let probe = chain(base, 1);
            worker.store(&probe).unwrap();
            tokio::time::sleep(Duration::from_millis(300)).await;
            let seen = self.held_by(worker, &probe).await == 1;
            worker.call("drop", json!({"chain": probe})).unwrap();
            seen
        })
        .await?;
        Ok(())
    }

    async fn feed(&self) -> Result<Feed> {
        let address = format!("tcp://127.0.0.1:{}", self.feed_port);
        let mut socket = connect_sub_socket(&address, None).await?;
        let message = tokio::time::timeout(Duration::from_secs(20), socket.next())
            .await
            .context("the Guard sent no list")?
            .context("closed")??;
        ensure!(message.len() == 1, "{} frames", message.len());
        Ok(rmp_serde::from_slice(&message[0])?)
    }

    /// Store `chain` in the Worker, let the router see it there, and move it into the Guard.
    async fn fill(&self, worker: &mut Worker, chain: &[Vec<u32>]) -> Result<Vec<u64>> {
        let hashes = worker.store(chain)?;
        eventually("router sees the chain in the Worker", 10, async || {
            self.held_by(worker, chain).await == chain.len()
        })
        .await?;
        let to = self.guard_address();
        let answer = worker.call("move", json!({"chain": chain, "to": to}))?;
        println!("    kv.move of {} blocks: {} ms", chain.len(), answer["ms"]);
        Ok(hashes)
    }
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs real KVCR and Dynamo installations"]
async fn real_guard_listener_and_router() -> Result<()> {
    println!("STEP 1: router, listener, Guard");
    let cluster = Cluster::new().await?;
    let _agent = cluster.agent()?;
    let _listener = cluster.listener()?;
    let mut guard = cluster.guard()?;
    let guard_log = cluster.logs.join("guard.log");
    let ready =
        || std::fs::read_to_string(&guard_log).is_ok_and(|log| log.contains("KVCR service ready"));
    eventually("Guard ready", 60, async || ready()).await?;

    println!("STEP 2: a Worker fills the Guard");
    let mut worker = cluster.worker("worker-1", 5).await?;
    cluster.wait_attached(&mut worker, 100).await?;
    // The listener cannot replay events: prove that it follows them before the measured chain.
    let mut probes = BTreeSet::new();
    for attempt in 1.. {
        ensure!(attempt <= 5, "the listener never published a probe block");
        let probe = chain(200 + attempt, 1);
        let hashes = cluster.fill(&mut worker, &probe).await?;
        probes.extend(&hashes);
        let label = format!("probe {attempt}: move done to hint");
        if cluster.wait_hint(&label, 10, &probe, &hashes).await.is_ok() {
            break;
        }
    }

    // The prompt is two blocks longer than what the Worker stores.
    let prompt = chain(1, 6);
    let held = &prompt[..4];
    cluster
        .wait_no_hint("no hint before the chain is stored", 5, &prompt)
        .await?;
    let hashes = cluster.fill(&mut worker, held).await?;
    println!("    hashes from KVCR: {hashes:x?}");
    ensure!(
        hashes.iter().any(|hash| *hash >= 1 << 63),
        "use another chain"
    );

    println!("STEP 3: hint and pull");
    let hint = cluster
        .wait_hint("move done to hint", 10, &prompt, &hashes)
        .await?;
    println!("    hint: {hint}");
    let first = cluster.feed().await?;
    println!("    Guard's own list: {first:?}");
    ensure!(first.guard_endpoint == cluster.guard_address());
    ensure!(first.complete_native_ids == probes.iter().chain(&hashes).copied().collect());
    ensure!(
        cluster.hint(&chain(300, 4)).await?.is_none(),
        "hint for unknown blocks"
    );
    worker.pull(held, &hint)?;
    println!("  PASS steps 1 to 3");

    println!("STEP 5: the Worker is replaced");
    let old = (worker.id, worker.control.clone());
    worker.kill()?;
    cluster.workers.send_replace(HashMap::new());
    tokio::time::sleep(Duration::from_secs(10)).await;
    let mut worker = cluster.worker("worker-2", 6).await?;
    ensure!(worker.id != old.0 && worker.control != old.1);
    let hint = cluster
        .wait_hint(
            "new Worker known to the router to hint",
            15,
            &prompt,
            &hashes,
        )
        .await?;
    worker.pull(held, &hint)?;
    ensure!(cluster.feed().await?.guard_incarnation == first.guard_incarnation);
    println!("  PASS step 5");

    println!("STEP 4a: the Guard evicts the blocks");
    cluster.wait_attached(&mut worker, 400).await?;
    // The pull may have left copies in the Worker, which would need no hint.
    worker.call("drop", json!({"chain": held}))?;
    cluster
        .wait_hint("hint before the eviction", 10, &prompt, &hashes)
        .await?;
    let mut last = (Vec::new(), Vec::new());
    for base in 11.. {
        ensure!(base < 20, "the Guard never evicted the chain");
        let blocks = chain(base, 4);
        let ids = cluster.fill(&mut worker, &blocks).await?;
        last = (blocks, ids);
        // The first list after the move can be up to a second old.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        let listed = cluster.feed().await?.complete_native_ids;
        let left = hashes.iter().filter(|hash| listed.contains(hash)).count();
        println!(
            "    after chain {base}: {left} of 4 blocks left, {} listed",
            listed.len()
        );
        if left == 0 {
            break;
        }
    }
    cluster
        .wait_no_hint("chain gone from the Guard's list to no hint", 5, &prompt)
        .await?;
    cluster
        .wait_hint("newest chain still hinted", 5, &last.0, &last.1)
        .await?;
    println!("  PASS step 4a");

    println!("STEP 4b: the Guard is killed");
    guard.kill()?;
    let gone = cluster
        .wait_no_hint("Guard killed to no hint", 10, &last.0)
        .await?;
    ensure!(gone < Duration::from_secs(4), "{gone:?}");
    println!("  PASS step 4b");

    println!("STEP 4c: the Guard restarts on the same ports");
    std::fs::rename(&guard_log, cluster.logs.join("guard-1.log"))?;
    let _guard = cluster.guard()?;
    eventually("Guard ready again", 60, async || ready()).await?;
    ensure!(
        cluster.hint(&prompt).await?.is_none(),
        "hint for an empty Guard"
    );
    ensure!(cluster.fill(&mut worker, held).await? == hashes);
    let hint = cluster
        .wait_hint("move done to hint", 15, &prompt, &hashes)
        .await?;
    let second = cluster.feed().await?;
    println!("    Guard's own list: {second:?}");
    ensure!(second.guard_incarnation != first.guard_incarnation);
    ensure!(second.complete_native_ids == hashes.iter().copied().collect());
    worker.pull(held, &hint)?;
    println!("  PASS step 4c");
    println!("ALL STEPS PASS");
    Ok(())
}
