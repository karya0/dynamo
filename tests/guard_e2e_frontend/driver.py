# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence, not a CI test: a KVCR Guard's blocks through the real `python -m dynamo.frontend`.

Real: the frontend with its router, the KV state agent, the Worker's registration, attachment and
request path (dynamo_worker.py), the KVCR Guard, and the KVCR Worker core (kvcr_worker.py).
Stand-ins: vLLM (its events, key rule and tokens) and the sender of `kv.move`. File discovery.

Every case starts its own processes in its own directory. Raw records there:
  events.jsonl    what the driver did and what it saw, with monotonic times
  requests.jsonl  every request, its answer and the hint that the Worker got with it
  <process>.log   each process's own output
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import signal
import socket
import sys
import time
from pathlib import Path

import aiohttp
import msgspec
import zmq
import zmq.asyncio

HERE = Path(__file__).parent
NAMESPACE = "guard-e2e"
ENDPOINT = f"{NAMESPACE}.backend.generate"
MODEL = "guard-e2e-model"
MODEL_PATH = HERE.parents[1] / "lib/frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
BLOCK_SIZE = 64
DIGEST = "guard-e2e-digest"
FIRST_TOKEN, LAST_TOKEN = 1000, 29999
TAG_BASE = 20000

now = time.monotonic


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def owner_id(slot, semantics="01"):
    """A cache owner ID; `semantics` makes its indexer domain."""
    return f"{semantics * 16}:{'02' * 16}/{3:016x}/{slot:032x}"


def chain(name, blocks):
    """The token blocks of prompt `name`, the same in every run."""
    return [
        random.Random(f"{name}/{index}").choices(
            range(FIRST_TOKEN, LAST_TOKEN), k=BLOCK_SIZE
        )
        for index in range(blocks)
    ]


class Failure(Exception):
    pass


def loaded_core(pid):
    """The dynamo._core library that the process has mapped, from its own memory map."""
    paths = set()
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        if "_core.abi3.so" in line:
            paths.add(line.split(maxsplit=5)[5])
    return sorted(paths)


def listeners(pid):
    """The TCP ports on which the process listens."""
    inodes = set()
    for descriptor in Path(f"/proc/{pid}/fd").iterdir():
        try:
            target = os.readlink(descriptor)
        except OSError:
            continue
        if target.startswith("socket:["):
            inodes.add(target[8:-1])
    ports = set()
    for table in ("tcp", "tcp6"):
        for line in Path(f"/proc/net/{table}").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and fields[9] in inodes:
                ports.add(int(fields[1].rsplit(":", 1)[1], 16))
    return ports


class Process:
    def __init__(self, name, child, log):
        self.name, self.child, self.log = name, child, log

    async def stop(self, sig, seconds=60):
        """Signal the process and return when it was gone."""
        if self.child.returncode is None:
            self.child.send_signal(sig)
            await asyncio.wait_for(self.child.wait(), seconds)
        return now()


class Worker:
    """The Dynamo Worker process and the KVCR Worker core that belongs to it."""

    def __init__(self, test, name, dynamo, kvcr):
        self.test, self.name, self.dynamo, self.kvcr = test, name, dynamo, kvcr
        self.steps = {}
        self.sent_events = 0
        if dynamo is not None:
            self.reader = asyncio.create_task(self.read())

    async def read(self):
        while line := await self.dynamo.child.stdout.readline():
            message = json.loads(line)
            what = message.pop("what")
            if what == "request":
                self.test.answered(self, message)
                continue
            self.steps[what] = message["t"]
            self.test.event(f"worker {what}", at=message.pop("t"), worker=self.name, **message)

    async def step(self, what, seconds=60):
        await self.test.until(f"{self.name} {what}", seconds, lambda: what in self.steps)
        return self.steps[what]

    async def call(self, op, **command):
        """Run a command in the KVCR Worker and publish the events that KVCR reported."""
        self.kvcr.child.stdin.write(json.dumps({"op": op, **command}).encode() + b"\n")
        line = await self.kvcr.child.stdout.readline()
        if not line:
            raise Failure(f"{self.name}: the KVCR Worker exited")
        answer = json.loads(line)
        events = answer.pop("events")
        if self.dynamo is not None:
            for event in events:
                self.dynamo.child.stdin.write(json.dumps(event).encode() + b"\n")
            self.sent_events += len(events)
            await self.dynamo.child.stdin.drain()
        if "error" in answer:
            raise Failure(f"{self.name}: {op}: {answer['error']}")
        return answer

    async def store(self, name):
        answer = await self.call("store", chain=self.test.chains[name])
        self.test.hashes[name] = answer["hashes"]
        return now()

    async def move(self, name):
        await self.call("move", chain=self.test.chains[name], to=self.test.guard_control)
        return now()

    async def drop(self, name):
        await self.call("drop", chain=self.test.chains[name])
        return now()

    async def fill(self, name):
        await self.store(name)
        return await self.move(name)

    async def pull(self, name, hint):
        answer = await self.call("pull", chain=self.test.chains[name], hint=hint)
        await self.drop(name)
        return answer


class Traffic:
    """One request every `period` seconds to one frontend, over the given prompts in turn."""

    def __init__(self, test, frontend, names, period=0.1):
        self.test, self.frontend, self.names, self.period = test, frontend, names, period
        self.rows = []
        self.task = asyncio.create_task(self.run())

    async def run(self):
        pending, due, index = set(), now(), 0
        try:
            while True:
                name = self.names[index % len(self.names)]
                index += 1
                task = asyncio.create_task(self.test.request(self.frontend, name))
                pending.add(task)
                task.add_done_callback(pending.discard)
                task.add_done_callback(
                    lambda done: done.cancelled() or self.rows.append(done.result())
                )
                due += self.period
                await asyncio.sleep(max(0, due - now()))
        except asyncio.CancelledError:
            await asyncio.gather(*pending, return_exceptions=True)

    async def stop(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        self.rows.sort(key=lambda row: row["sent"])

    def since(self, start, end=math.inf):
        return sorted(
            (row for row in self.rows if start <= row["sent"] < end),
            key=lambda row: row["sent"],
        )


class Test:
    """One case: its processes, its records and the prompts it uses."""

    def __init__(self, options, case):
        self.options, self.case = options, case
        self.dir = Path(options.logs) / case
        self.dir.mkdir(parents=True)
        self.discovery = self.dir / "discovery"
        self.discovery.mkdir()
        self.records = {
            name: open(self.dir / f"{name}.jsonl", "w", buffering=1)
            for name in ("events", "requests", "guard-lists")
        }
        self.processes, self.tasks = [], []
        self.chains, self.hashes = {}, {}
        self.sequence, self.waiting = 0, {}
        self.control_port, self.feed_port = free_port(), free_port()
        self.guard_control = f"tcp://127.0.0.1:{self.control_port}"
        self.lists = []
        self.models = {}  # Frontend to its (time, model listed) changes.
        self.files = {}  # Discovery file to its [appeared, disappeared].
        self.owners = {}  # Publisher ID of each Guard's cache owner to its owner ID and record.
        self.result = {}
        self.slot = 4
        self.http = None
        self.exits, self.proof = [], []
        self.problems = []  # Found in the background; they fail the case at its end.

    # ---- Records

    def event(self, what, at=None, **more):
        at = now() if at is None else at
        print(json.dumps({"t": round(at, 4), "what": what, **more}), file=self.records["events"])

    def say(self, text):
        print(f"[{self.case}] {text}", flush=True)

    async def until(self, label, seconds, done, every=0.01):
        start = now()
        while not (value := done()):
            for process in self.processes:
                code = process.child.returncode
                if code is not None and not getattr(process, "expected", False):
                    raise Failure(f"{process.name} exited with {code} (waiting: {label})")
            if now() - start > seconds:
                raise Failure(f"{label}: not within {seconds} s")
            await asyncio.sleep(every)
        return value

    # ---- Processes

    async def spawn(self, name, python, arguments, pipes=False):
        log = open(self.dir / f"{name}.log", "ab")
        environment = {
            **os.environ,
            "DYN_NAMESPACE": NAMESPACE,
            "DYN_DISCOVERY_BACKEND": "file",
            "DYN_FILE_KV": str(self.discovery),
            "DYN_EVENT_PLANE": "zmq",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        child = await asyncio.create_subprocess_exec(
            python,
            *map(str, arguments),
            stdin=asyncio.subprocess.PIPE if pipes else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE if pipes else log,
            stderr=log,
            env=environment,
            limit=1 << 26,
        )
        process = Process(name, child, self.dir / f"{name}.log")
        self.processes.append(process)
        self.event("start", process=name, pid=child.pid, argv=[str(a) for a in arguments])
        return process

    async def stop(self, process, sig=signal.SIGTERM):
        process.expected = True
        self.event("signal", process=process.name, signal=signal.Signals(sig).name)
        sent = now()
        gone = await process.stop(sig)
        self.event("gone", at=gone, process=process.name, code=process.child.returncode)
        if process.name.startswith("frontend"):
            text = re.sub(r"\x1b\[[0-9;]*m", "", process.log.read_text())
            self.exits.append(
                {
                    "frontend": process.name,
                    "signal": signal.Signals(sig).name,
                    "seconds": round(gone - sent, 3),
                    "code": process.child.returncode,
                    "tasks still running": [
                        line[:300] for line in text.splitlines() if "interpreter exit" in line
                    ],
                }
            )
        return sent, gone

    async def agent(self):
        return await self.spawn("agent", sys.executable, ["-m", "dynamo.kv_state_agent"])

    async def listener(self):
        """The standalone producer, for a Dynamo whose frontend cannot host it."""
        return await self.spawn(
            "listener",
            sys.executable,
            ["-m", "dynamo.kv_state_agent"]
            + ["--guard-address", f"tcp://127.0.0.1:{self.feed_port}"]
            + ["--guard-kv-state-endpoint", ENDPOINT.replace(".", "/")]
            + ["--guard-owner-id", owner_id(0xFF)]
            + ["--guard-block-size", BLOCK_SIZE],
        )

    async def frontend(self, name, port=None, worker_endpoint=None, ready=True, guard=True):
        """Start a frontend; return its process, once it answers if `ready`."""
        policy = self.dir / "policy.yaml"
        policy.write_text(
            "worker_selection:\n  aggregated:\n    type: kvcr\n"
            "    parameters: {shared_cache_multiplier: 0.5}\n"
        )
        port = port or free_port()
        arguments = ["-m", "dynamo.frontend", "--http-host", "127.0.0.1", "--http-port", port]
        arguments += ["--namespace", NAMESPACE, "--router-mode", "kv"]
        arguments += ["--router-policy-config", policy]
        arguments += ["--kv-cache-block-size", BLOCK_SIZE]
        if self.options.producer == "frontend" and guard:
            arguments += ["--kvcr-guard-address", f"127.0.0.1:{self.feed_port}"]
            arguments += ["--kvcr-guard-worker-endpoint"]
            arguments += [worker_endpoint or ENDPOINT.replace(".", "/")]
        process = await self.spawn(name, sys.executable, arguments)
        process.port = port
        if name not in self.models:
            self.models[name] = []
            self.tasks.append(asyncio.create_task(self.watch_models(name, port)))
        if ready:
            start = len(self.models[name])
            await self.until(
                f"{name} answers",
                60,
                lambda: any(state is not None for _, state in self.models[name][start:]),
            )
        return process

    async def guard(self, name="guard"):
        pool = self.dir / "pool"
        pool.mkdir(exist_ok=True)
        process = await self.spawn(
            name,
            self.options.kvcr_python,
            ["-m", "kvcr.service.server", "--guard-count", "1"]
            + ["--pool-sizes-gb", self.options.pool_gb, "--compatibility-digest", DIGEST]
            + ["--control-advertise-host", "127.0.0.1", "--vllm-group-count", "1"]
            + ["--socket-path", self.dir / "s", "--pool-dir", pool]
            + ["--control-port", self.control_port, "--residency-port", self.feed_port],
        )
        await self.until(
            "Guard ready", 120, lambda: "KVCR service ready" in process.log.read_text()
        )
        self.event("guard ready", process=name)
        return process

    async def core(self, name):
        """Start a KVCR Worker core; return its process and its control address."""
        kvcr = await self.spawn(
            f"{name}-kvcr",
            self.options.kvcr_python,
            [HERE / "kvcr_worker.py", "--name", name, "--digest", DIGEST]
            + ["--block-bytes", self.options.block_bytes, "--slots", self.options.slots],
            pipes=True,
        )
        hello = await asyncio.wait_for(kvcr.child.stdout.readline(), 120)
        if not hello:
            raise Failure(f"{name}: the KVCR Worker did not start")
        return kvcr, json.loads(hello)["endpoint"]

    async def worker(self, name, semantics="01"):
        self.slot += 1
        kvcr, control = await self.core(name)
        dynamo = await self.spawn(
            name,
            sys.executable,
            [HERE / "dynamo_worker.py", "--endpoint", ENDPOINT]
            + ["--owner", owner_id(self.slot, semantics)]
            + ["--control", control, "--block-size", BLOCK_SIZE]
            + ["--model-path", MODEL_PATH, "--model-name", MODEL],
            pipes=True,
        )
        worker = Worker(self, name, dynamo, kvcr)
        await worker.step("registered")
        return worker

    async def stop_worker(self, worker, sig=signal.SIGTERM):
        """Stop the Dynamo Worker, then its KVCR core, whose memory goes with it."""
        times = await self.stop(worker.dynamo, sig)
        await self.stop(worker.kvcr, signal.SIGKILL)
        return times

    # ---- Observers

    async def watch_models(self, name, port):
        """Ask /v1/models every 20 ms: None is no answer, else whether the model is listed."""
        changes = self.models[name]
        while True:
            try:
                async with self.http.get(
                    f"http://127.0.0.1:{port}/v1/models", timeout=aiohttp.ClientTimeout(total=2)
                ) as response:
                    models = (await response.json())["data"]
                    state = any(model["id"] == MODEL for model in models)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                state = None
            if not changes or changes[-1][1] != state:
                changes.append((now(), state))
                self.event("model listed", frontend=name, state=state)
            await asyncio.sleep(0.02)

    async def watch_discovery(self):
        """Note when each discovery file appears and disappears, every 20 ms."""
        while True:
            present = set()
            for path in self.discovery.rglob("*"):
                try:
                    if path.is_file() and not path.name.startswith("."):
                        present.add(str(path.relative_to(self.discovery)))
                except OSError:
                    pass
            at = now()
            for path in present:
                if path not in self.files or self.files[path][1] is not None:
                    self.files[path] = [at, None]
                    self.event("record appeared", at=at, path=path)
                    if "kv%2Dstate%2Dsources" in path:
                        self.note_owner(path)
            for path, times in self.files.items():
                if times[1] is None and path not in present:
                    times[1] = at
                    self.event("record gone", at=at, path=path)
            await asyncio.sleep(0.02)

    def note_owner(self, path):
        """Note a cache owner without an engine: it is a producer's publication of a Guard."""
        try:
            record = json.loads((self.discovery / path).read_text())["metadata"]
        except (OSError, ValueError) as error:
            self.problems.append(f"cannot read {path}: {error}")
            return
        self.event("cache owner", path=path, record=record)
        if record["ingress_protocol"] == "standalone_residency_v1":
            digest = lambda part: bytes(part["digest"]).hex()  # noqa: E731
            pool, slot = record["cache_owner_id"]["pool"], record["cache_owner_id"]["slot"]
            domain = pool["indexer_domain"]
            owner = f"{digest(domain['cache_semantics'])}:{digest(domain['routing_scope'])}"
            owner += f"/{pool['cluster_id']:016x}/{digest(slot)}"
            self.owners[path.rsplit("%2F", 1)[1]] = (owner, path)

    def prove(self, moment):
        """Record every process of this case, its library, and who serves each Guard owner."""
        cores, processes, ports = {}, [], {}
        for process in self.processes:
            pid = process.child.pid
            if process.child.returncode is not None:
                continue
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")[1:-1]
            entry = {"name": process.name, "pid": pid, "argv": " ".join(argv)[:900]}
            entry["core"] = loaded_core(pid)
            for path in entry["core"]:
                if path not in cores:
                    cores[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for port in listeners(pid):
                ports[port] = process.name
            processes.append(entry)
        served = {}
        for owner, path in self.owners.values():
            if self.files[path][1] is None:
                try:
                    record = json.loads((self.discovery / path).read_text())["metadata"]
                except OSError:  # Withdrawn a moment ago.
                    continue
                target = record["recovery_control_target"]
                port = int(re.search(r":(\d+)/", target["transport"]["tcp"])[1])
                served[owner] = {
                    "component": target["component"],
                    "port": port,
                    "process that listens there": ports.get(port),
                }
        # Any other process on this host that uses this case's discovery directory.
        others = []
        known = {entry["pid"] for entry in processes}
        for path in Path("/proc").glob("[0-9]*/environ"):
            try:
                if int(path.parent.name) not in known and str(self.discovery).encode() in path.read_bytes():
                    others.append(
                        (path.parent / "cmdline").read_bytes().replace(b"\0", b" ").decode()[:200]
                    )
            except OSError:
                continue
        proof = {"moment": moment, "processes": processes, "library sha256": cores}
        proof |= {"Guard owners served by": served, "other processes of this case": others}
        self.proof.append(proof)
        self.event("proof", **proof)

    def owner_files(self, publisher):
        """The discovery files that belong to a Guard's cache owner, with their times."""
        return {path: times for path, times in self.files.items() if publisher in path}

    async def watch_guard(self):
        """Read the Guard's lists from its port, with no Dynamo code involved."""
        feed = zmq.asyncio.Context.instance().socket(zmq.SUB)
        feed.subscribe(b"")
        feed.connect(f"tcp://127.0.0.1:{self.feed_port}")
        while True:
            message = await feed.recv()
            guard = msgspec.msgpack.decode(message)
            at, ids = now(), guard["complete_native_ids"]
            self.lists.append((at, guard["guard_incarnation"], frozenset(ids)))
            del self.lists[:-5]
            record = {"t": round(at, 4), "blocks": len(ids), "bytes": len(message)}
            record["incarnation"] = guard["guard_incarnation"]
            print(json.dumps(record), file=self.records["guard-lists"])

    # ---- Requests

    def answered(self, worker, message):
        high, low, *_ = message["tag"]
        future = self.waiting.get((high - 1) * TAG_BASE + (low - 1))
        if future is not None and not future.done():
            future.set_result((worker.name, message["t"], message["hint"]))

    async def request(self, frontend, name):
        """Send prompt `name`; return its row. A partial block at the end carries its number."""
        self.sequence += 1
        number = self.sequence
        tag = [number // TAG_BASE + 1, number % TAG_BASE + 1, 7, 7]
        body = {"model": MODEL, "max_tokens": 1, "stream": False}
        body["prompt"] = [token for block in self.chains[name] for token in block] + tag
        future = self.waiting[number] = asyncio.get_running_loop().create_future()
        row = {"number": number, "frontend": frontend.name, "prompt": name, "sent": now()}
        try:
            async with self.http.post(
                f"http://127.0.0.1:{frontend.port}/v1/completions", json=body
            ) as response:
                text = await response.text()
                row["status"] = response.status
                if response.status != 200:
                    row["error"] = text[:300]
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            row["status"], row["error"] = 0, f"{type(error).__name__}: {error}"
        row["done"] = now()
        hint = None
        if row["status"] == 200:
            try:
                row["worker"], row["at_worker"], hint = await asyncio.wait_for(future, 10)
            except asyncio.TimeoutError:
                self.problems.append(f"request {number} was answered but no Worker saw it")
        del self.waiting[number]
        row["hint"], row["guard_blocks"] = hint, self.guard_blocks(name, hint)
        print(json.dumps(row), file=self.records["requests"])
        return row

    def guard_blocks(self, name, hint):
        """How many leading blocks of the prompt the hint tells the Worker to fetch from the Guard."""
        for action in (hint or {}).get("actions", []):
            payload = action["payload"]
            if action["action_type"] != "kv.fetch":
                continue
            if payload.get("source_control_endpoint") != self.guard_control:
                continue
            hashes = payload["block_hashes"]
            if hashes != self.hashes.get(name, [])[: len(hashes)]:
                self.problems.append(f"wrong hashes for {name}: {hashes}")
            return len(hashes)
        return 0

    async def wait_hint(self, frontend, name, seconds, every=0.02):
        """Repeat prompt `name` until its hint names the Guard for all its blocks."""
        start = now()
        while True:
            row = await self.request(frontend, name)
            if row["guard_blocks"] == len(self.chains[name]):
                return row
            if now() - start > seconds:
                raise Failure(f"no Guard hint for {name} in {seconds} s; last: {row}")
            await asyncio.sleep(every)

    async def survey(self, frontend, names):
        """One request per prompt: how many blocks get a Guard hint, of how many."""
        rows = []
        for start in range(0, len(names), 16):
            rows += await asyncio.gather(
                *(self.request(frontend, name) for name in names[start : start + 16])
            )
        hinted = {row["prompt"]: row["guard_blocks"] for row in rows}
        total = sum(len(self.chains[name]) for name in names)
        return sum(hinted.values()), total, hinted

    # ---- Common parts of the cases

    def prompts(self, prefix, count, blocks):
        names = [f"{prefix}{index}" for index in range(count)]
        self.chains.update({name: chain(f"{self.case}/{name}", blocks) for name in names})
        return names

    async def observe(self):
        self.http = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30), connector=aiohttp.TCPConnector(limit=0)
        )
        for observer in (self.watch_discovery(), self.watch_guard()):
            self.tasks.append(asyncio.create_task(observer))

    async def start(self, frontends=("frontend-1",)):
        await self.observe()
        await self.agent()
        if self.options.producer == "process":
            await self.listener()
        started = [await self.frontend(name) for name in frontends]
        guard = await self.guard()
        worker = await self.worker("worker-1")
        await worker.step("subscribed")
        await self.model_state(started[0], True)
        # The producer cannot replay events: prove that it follows them, on every frontend.
        for attempt in range(1, 6):
            [probe] = self.prompts(f"probe{attempt}-", 1, 1)
            await worker.fill(probe)
            try:
                for frontend in started:
                    await self.wait_hint(frontend, probe, 10)
                self.say(f"events, Guard list and hints work, probe {attempt}")
                self.prove("start")
                return started, guard, worker
            except Failure as failure:
                self.event("probe failed", attempt=attempt, error=str(failure))
        raise Failure("no probe block was ever hinted")

    async def model_state(self, frontend, state, since=0.0, seconds=60):
        """Wait until the frontend's model list is in `state`; return when it got there."""
        changes = self.models[frontend.name]
        await self.until(
            f"{frontend.name}: model listed = {state}",
            seconds,
            lambda: changes and changes[-1][1] is state and changes[-1][0] >= since,
        )
        return changes[-1][0]

    def record_gone(self, worker_started, sent):
        """When the last of the Worker's model and instance records went; None if one is left."""
        times = [
            gone
            for path, (appeared, gone) in self.files.items()
            if appeared >= worker_started and (gone is None or gone >= sent)
            if path.startswith(("v1/mdc/", "v1/instances/")) and "%2Fbackend%2Fgenerate%2F" in path
        ]
        return None if None in times else max(times, default=None)

    def producer_lines(self, process):
        """The producer's own count lines and warnings in the process that hosts it."""
        name = "listener" if self.options.producer == "process" else process.name
        text = re.sub(r"\x1b\[[0-9;]*m", "", (self.dir / f"{name}.log").read_text())
        return [
            line[:400]
            for line in text.splitlines()
            if re.search(r"(?i)kvcr|guard_producer", line)
            or (re.search(r" WARN | ERROR ", line) and "http-request" not in line)
        ]

    async def close(self):
        try:
            self.prove("end")
        except OSError as error:  # A process went away meanwhile.
            self.problems.append(f"no proof at the end: {error}")
        for process in list(self.processes):
            if process.name.startswith("frontend") and process.child.returncode is None:
                try:
                    await self.stop(process)
                except asyncio.TimeoutError:
                    self.problems.append(f"{process.name} did not exit in 60 s")
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for process in reversed(self.processes):
            process.expected = True
            if process.child.returncode is None:
                try:
                    await process.stop(signal.SIGTERM, 20)
                except asyncio.TimeoutError:
                    self.event("killed", process=process.name)
                    await process.stop(signal.SIGKILL)
        if self.http is not None:
            await self.http.close()
        self.result["frontend exits"] = self.exits
        served = [p["Guard owners served by"] for p in self.proof]
        self.result["Guard owners served by, at start and end"] = served
        everything = {"result": self.result, "proof": self.proof}
        (self.dir / "result.json").write_text(json.dumps(everything, indent=1))


# ---- The cases


async def normal(test):
    """1. A block goes to the Guard, the hint names the Guard, the Worker pulls the right bytes."""
    [frontend], _, worker = await test.start()
    [held] = test.prompts("held", 1, 4)
    before = await test.request(frontend, held)
    if before["status"] != 200 or before["hint"]:
        raise Failure(f"expected an answer and no hint before the store: {before}")
    moved = await worker.fill(held)
    row = await test.wait_hint(frontend, held, 15)
    pulled = await worker.pull(held, row["hint"])
    if pulled["right_bytes"] != [True] * 4:
        raise Failure(f"wrong bytes: {pulled}")
    test.result = {
        "move done to first hint, s": round(row["sent"] - moved, 3),
        "hint": row["hint"],
        "pull, ms": pulled["ms"],
        "right bytes": pulled["right_bytes"],
    }


async def replace_once(test, frontend, worker, names, sig, name, settle=2):
    """Replace the only Worker under steady requests; return the new one and the times.

    The new Worker starts only when the old one's discovery records are gone and the frontend
    answers 404. An empty model list is not enough: after a SIGKILL the list is empty at once,
    but the frontend keeps the model and its router, and answers 503, until the records expire.
    """
    started = worker.steps["started"] - 0.5
    traffic = Traffic(test, frontend, names)
    await asyncio.sleep(1)
    sent, exited = await test.stop_worker(worker, sig)
    unlisted = await test.model_state(frontend, False, sent)
    dropped = lambda: next((r for r in traffic.since(sent) if r["status"] == 404), None)  # noqa: E731
    await test.until("the frontend drops the model", 60, dropped)
    record_gone = await test.until(
        "the Worker's records go", 60, lambda: test.record_gone(started, sent)
    )
    await asyncio.sleep(1)
    begun = now()
    new = await test.worker(name)
    registered = await new.step("registered")
    listed = await test.model_state(frontend, True, begun)

    def hinted():
        return next((r for r in traffic.since(begun) if r["guard_blocks"]), None)

    failure = None
    try:
        await test.until("first Guard hint for the new Worker", 90, hinted)
    except Failure as error:
        failure = str(error)
    await asyncio.sleep(settle)
    await traffic.stop()
    rows = traffic.since(sent)
    accepted = [r for r in rows if r["status"] == 200 and r.get("worker") == name]
    first = hinted()
    late = [r for r in accepted if first and r["sent"] > first["sent"] and not r["guard_blocks"]]
    seconds = lambda at, base: None if at is None else round(at - base, 3)  # noqa: E731
    outcome = {
        "signal": signal.Signals(sig).name,
        "signal to Worker exit": seconds(exited, sent),
        "signal to record gone": seconds(record_gone, sent),
        "signal to model not listed": seconds(unlisted, sent),
        "signal to first 404": seconds(dropped()["done"], sent),
        "registered to model listed": seconds(listed, registered),
        "registered to first 200": seconds(accepted[0]["done"], registered) if accepted else None,
        "first 200 to first Guard hint": (
            seconds(first["done"], accepted[0]["done"]) if first else None
        ),
        "accepted without Guard hint before it": sum(
            1 for r in accepted if first is None or r["sent"] < first["sent"]
        ),
        "accepted without Guard hint after it": len(late),
        "refused, signal to first 200": sum(1 for r in rows if r["status"] != 200),
    }
    if failure:
        outcome["failure"] = failure
    return new, outcome


def table(rows):
    """Percentiles by nearest rank; every value is in the rows themselves."""
    summary = {}
    for key in rows[0]:
        values = sorted(row[key] for row in rows if isinstance(row.get(key), (int, float)))
        if values:
            rank = lambda p: values[math.ceil(p * len(values)) - 1]  # noqa: E731
            summary[key] = {"P50": rank(0.5), "P90": rank(0.9), "max": values[-1], "n": len(values)}
    return summary


async def replace(test):
    """2. Replace the only Worker ten times by SIGTERM and once by SIGKILL."""
    [frontend], _, worker = await test.start()
    [held] = test.prompts("held", 1, 4)
    await worker.fill(held)
    await test.wait_hint(frontend, held, 15)
    rows = []
    for index in range(test.options.replacements + 1):
        sig = signal.SIGTERM if index < test.options.replacements else signal.SIGKILL
        worker, outcome = await replace_once(
            test, frontend, worker, [held], sig, f"worker-{index + 2}"
        )
        rows.append(outcome)
        test.result = {"each": rows, "SIGTERM": table([r for r in rows if r["signal"] == "SIGTERM"])}
        test.say(json.dumps(outcome))
        if "failure" in outcome:
            raise Failure(outcome["failure"])
    row = await test.wait_hint(frontend, held, 15)
    pulled = await worker.pull(held, row["hint"])
    test.result["pull by the last Worker"] = pulled
    if pulled["right_bytes"] != [True] * 4:
        raise Failure(f"wrong bytes: {pulled}")


async def full_list(test):
    """3. The same once with 16,384 blocks on the Guard's list."""
    [frontend], _, worker = await test.start()
    listed = lambda: len(test.lists[-1][2]) if test.lists else 0  # noqa: E731
    base = len({value for hashes in test.hashes.values() for value in hashes})
    deep = test.options.slots
    names = test.prompts("held", (test.options.blocks - base) // deep, deep)
    rest = (test.options.blocks - base) % deep
    if rest:
        names += test.prompts("rest", 1, rest)
    began = now()
    for name in names:
        await worker.fill(name)
    filled = now()
    await test.until("the Guard lists every block", 60, lambda: listed() == test.options.blocks)
    survey = await test.survey(frontend, names)
    while survey[0] < survey[1] and now() - filled < 120:
        await asyncio.sleep(0.2)
        survey = await test.survey(frontend, names)
    test.result = {
        "blocks listed": listed(),
        "fill, s": round(filled - began, 1),
        "hinted before": survey[:2],
        "last move to all hinted, s": round(now() - filled, 2),
    }
    test.say(json.dumps(test.result))
    if survey[0] < survey[1]:
        raise Failure("not every block was hinted before the replacement")
    worker, outcome = await replace_once(
        test, frontend, worker, names, signal.SIGTERM, "worker-2", settle=0
    )
    test.result["replacement"] = outcome
    registered = worker.steps["registered"]
    survey = await test.survey(frontend, names)
    while survey[0] < survey[1] and now() - registered < 120:
        await asyncio.sleep(0.2)
        survey = await test.survey(frontend, names)
    test.result["hinted after"] = survey[:2]
    test.result["registered to all hinted, s"] = round(now() - registered, 2)
    test.result["blocks listed after"] = listed()
    if "failure" in outcome or survey[0] < survey[1]:
        raise Failure(f"after the replacement: {outcome}, {survey[:2]}")


async def restart_guard(test):
    """4. Restart the Guard, then offer blocks again."""
    [frontend], guard, worker = await test.start()
    held = test.prompts("held", 4, 4)  # In the Guard at the restart.
    kept = test.prompts("kept", 2, 4)  # Only in the Worker, stored before the restart.
    for name in held:
        await worker.fill(name)
    for name in kept:
        await worker.store(name)
    for name in held:
        await test.wait_hint(frontend, name, 15)
    traffic = Traffic(test, frontend, held[:1])
    await asyncio.sleep(1)
    sent, gone = await test.stop(guard)
    await asyncio.sleep(5)
    restarted = now()
    await test.guard("guard-2")
    ready = now()
    await asyncio.sleep(3)
    empty = await test.survey(frontend, held)
    # A block that the Worker still has, without a new store event.
    offered = await worker.move(kept[0])
    kept_row = await test.wait_hint(frontend, kept[0], 30)
    # A block that the Worker had to store again.
    again = await worker.fill(held[0])
    again_row = await test.wait_hint(frontend, held[0], 30)
    await asyncio.sleep(3)
    await traffic.stop()
    after = await test.survey(frontend, held)
    rows = traffic.since(sent)
    stale = [r for r in rows if r["guard_blocks"] and r["sent"] < again]
    first = next((r for r in rows if r["guard_blocks"] and r["sent"] >= again), None)
    pulled = await worker.pull(held[0], again_row["hint"])
    test.result = {
        "Guard gone to last hint that still named it, s": (
            round(stale[-1]["sent"] - gone, 3) if stale else 0
        ),
        "hints that named the stopped Guard": sum(1 for r in stale if r["sent"] > gone),
        "restart to ready, s": round(ready - restarted, 3),
        "hinted after the restart, before any offer": empty[:2],
        "kept block, offered without a new store: move to hint, s": round(
            kept_row["sent"] - offered, 3
        ),
        "stored and offered again: move to hint, s": round(again_row["sent"] - again, 3),
        "steady requests without a Guard hint": sum(1 for r in rows if not r["guard_blocks"]),
        "steady requests, last old hint to first new one, s": (
            round(first["sent"] - (stale[-1]["sent"] if stale else gone), 3) if first else None
        ),
        "hinted at the end, 1 of 4 prompts offered again": after[2],
        "pull": pulled,
        "refused": sum(1 for r in rows if r["status"] != 200),
    }
    if pulled["right_bytes"] != [True] * 4:
        raise Failure(f"wrong bytes: {pulled}")


async def restart_frontend(test):
    """5. Restart the only frontend: what stays unknown, and that a new store ends it."""
    [frontend], _, worker = await test.start()
    held = test.prompts("held", 8, 4)
    kept = test.prompts("kept", 2, 4)
    for name in held:
        await worker.fill(name)
    for name in kept:
        await worker.store(name)
    for name in held:
        await test.wait_hint(frontend, name, 15)
    before = await test.survey(frontend, held)
    sent, gone = await test.stop(frontend)
    started = now()
    frontend = await test.frontend("frontend-1", port=frontend.port)
    await test.model_state(frontend, True, started)
    traffic = Traffic(test, frontend, held)
    await test.until("a request accepted", 60, lambda: any(r["status"] == 200 for r in traffic.rows))
    first = next(r for r in traffic.since(started) if r["status"] == 200)
    await asyncio.sleep(10)
    await traffic.stop()
    unknown = await test.survey(frontend, held)
    # Held by the Worker since before the restart: an offer alone brings no new event.
    await worker.move(kept[0])
    await asyncio.sleep(5)
    offered = await test.survey(frontend, kept[:1])
    # The new store: the Worker computes the block again, then loses its copy.
    await worker.store(held[0])
    stored = await worker.drop(held[0])
    try:
        row = await test.wait_hint(frontend, held[0], 30)
        ended = round(row["sent"] - stored, 3)
    except Failure as failure:
        ended = str(failure)
    after = await test.survey(frontend, held + kept[:1])
    test.result = {
        "hinted before": before[:2],
        "frontend stop, s": round(gone - sent, 3),
        "frontend start to first 200, s": round(first["done"] - started, 3),
        "requests in the next 10 s with a Guard hint": sum(
            1 for r in traffic.rows if r["guard_blocks"]
        ),
        "requests in the next 10 s": len(traffic.rows),
        "hinted 10 s after the restart": unknown[:2],
        "held by the Worker, offered after the restart, hinted": offered[:2],
        "new store to hint, s": ended,
        "hinted at the end, by prompt": after[2],
        "producer": test.producer_lines(frontend)[-6:],
    }


async def two_frontends(test):
    """6. Two frontends with the Guard's address; restart one while the other keeps the blocks."""
    [first, second], _, worker = await test.start(("frontend-1", "frontend-2"))
    held = test.prompts("held", 8, 4)
    for name in held:
        await worker.fill(name)
    for frontend in (first, second):
        for name in held:
            await test.wait_hint(frontend, name, 15)
    both = [(await test.survey(frontend, held))[:2] for frontend in (first, second)]
    other = Traffic(test, second, held)
    await asyncio.sleep(1)
    sent, gone = await test.stop(first)
    await asyncio.sleep(3)
    started = now()
    first = await test.frontend("frontend-1", port=first.port)
    await test.model_state(first, True, started)
    traffic = Traffic(test, first, held)
    hinted = lambda: next((r for r in traffic.since(started) if r["guard_blocks"]), None)  # noqa: E731
    failure = None
    try:
        await test.until("a Guard hint from the restarted frontend", 60, hinted)
    except Failure as error:
        failure = str(error)
    await asyncio.sleep(10)
    await traffic.stop()
    restarted = await test.survey(first, held)
    producer = test.producer_lines(first)[-6:]
    await other.stop()
    rows = other.since(sent)
    accepted = [r for r in traffic.since(started) if r["status"] == 200]
    row = hinted()
    # Without the other frontend: only what the restarted one's own producer published is left.
    await test.stop(second)
    await asyncio.sleep(5)
    alone = await test.survey(first, held)
    test.result = {
        "hinted by both": both,
        "other frontend, requests": len(rows),
        "other frontend, requests without a Guard hint": sum(1 for r in rows if not r["guard_blocks"]),
        "start to first 200, s": round(accepted[0]["done"] - started, 3) if accepted else None,
        "first 200 to first Guard hint, s": (
            round(row["done"] - accepted[0]["done"], 3) if row else failure
        ),
        "accepted without a Guard hint before it": sum(
            1 for r in accepted if row is None or r["sent"] < row["sent"]
        ),
        "accepted without a Guard hint after it": sum(
            1 for r in accepted if row and r["sent"] > row["sent"] and not r["guard_blocks"]
        ),
        "hinted 10 s later": restarted[:2],
        "restarted frontend's producer": producer,
        "hinted 5 s after the other frontend stopped": alone[:2],
        "restarted frontend's producer at the end": test.producer_lines(first)[-6:],
    }


async def wrong_endpoint(test):
    """7. A wrong value for the Workers' endpoint: the log, and whether serving goes on."""
    [frontend], _, worker = await test.start()
    [held] = test.prompts("held", 1, 4)
    await worker.fill(held)
    await test.wait_hint(frontend, held, 15)
    test.result["the right value"] = {"log": test.producer_lines(frontend)}
    await test.stop(frontend)
    for index, value in enumerate(
        (f"{NAMESPACE}/backend/wrong", "elsewhere/backend/generate", "nonsense")
    ):
        name = f"frontend-wrong-{index + 1}"
        started = now()
        outcome = test.result[value] = {"started": time.strftime("%FT%TZ", time.gmtime())}
        try:
            wrong = await test.frontend(name, worker_endpoint=value)
        except Failure as failure:
            outcome["start"] = str(failure)
            log = re.sub(r"\x1b\[[0-9;]*m", "", (test.dir / f"{name}.log").read_text())
            outcome["log"] = log.splitlines()[-5:]
            test.processes[-1].expected = True
            continue
        await test.model_state(wrong, True, started)
        traffic = Traffic(test, wrong, [held])
        await asyncio.sleep(1)
        # A new store and a new list, as during normal service.
        [fresh] = test.prompts(f"fresh{index}-", 1, 1)
        await worker.fill(fresh)
        await asyncio.sleep(14)
        await traffic.stop()
        outcome |= {
            "requests": len(traffic.rows),
            "answered": sum(1 for r in traffic.rows if r["status"] == 200),
            "with a Guard hint": sum(1 for r in traffic.rows if r["guard_blocks"]),
            "log": test.producer_lines(wrong)[:12],
        }
        await test.stop(wrong)


async def early_frontend(test):
    """A. The Guard lists blocks and the frontend starts before any Worker has sent an event."""
    await test.observe()
    await test.agent()
    await test.guard()
    held = test.prompts("held", 8, 4)
    # A KVCR Worker core alone fills the Guard: no Dynamo Worker, so no event.
    kvcr, _ = await test.core("filler")
    filler = Worker(test, "filler", None, kvcr)
    for name in held:
        await filler.fill(name)
    await test.stop(kvcr, signal.SIGKILL)
    await test.until("the Guard lists the blocks", 10, lambda: len(test.lists[-1][2]) == 32)
    if test.options.producer == "process":
        await test.listener()
    clock = lambda: time.strftime("%FT%TZ", time.gmtime())  # noqa: E731
    times = {"frontend started": clock()}
    started = now()
    frontend = await test.frontend("frontend-1")
    answers = now()
    await asyncio.sleep(5)
    owners_before = dict(test.owners)
    worker = await test.worker("worker-1")
    times["Worker registered"] = clock()
    await worker.step("subscribed")
    await test.model_state(frontend, True, started)
    traffic = Traffic(test, frontend, held)
    await asyncio.sleep(5)
    silent = list(traffic.rows)
    owners_silent = dict(test.owners)
    # The first event is about a block that the Guard does not have.
    [other] = test.prompts("other", 1, 1)
    first_event = await worker.store(other)
    times["first event"] = clock()
    await asyncio.sleep(5)
    after_first = await test.survey(frontend, held)
    owners_first = dict(test.owners)
    # Half of the listed blocks get their events.
    for name in held[:4]:
        await worker.store(name)
        known = await worker.drop(name)
    times["half of the listed blocks stored and dropped"] = clock()
    first = await test.wait_hint(frontend, held[0], 30)
    await asyncio.sleep(3)
    await traffic.stop()
    half = await test.survey(frontend, held)
    owner_times = [test.files[path][0] for _, path in test.owners.values()]
    test.result = {
        "clock": times,
        "frontend start to first answer, s": round(answers - started, 3),
        "requests before the first event": len(silent),
        "of these accepted": sum(1 for r in silent if r["status"] == 200),
        "of these with a Guard hint": sum(1 for r in silent if r["guard_blocks"]),
        "Guard owners before a Worker / before / after the first event": [
            len(owners_before),
            len(owners_silent),
            len(owners_first),
        ],
        "hinted after the first event, about another block": after_first[:2],
        "first event to the Guard owner's record, s": (
            round(owner_times[0] - first_event, 3) if owner_times else None
        ),
        "positions known to first hint, s": round(first["sent"] - known, 3),
        "hinted after half the positions": half[2],
        "owners": [owner for owner, _ in test.owners.values()],
        "producer": test.producer_lines(frontend),
    }
    if any(half[2][name] != 4 for name in held[:4]):
        raise Failure(f"blocks with known positions got no hint: {half}")


async def killed_frontend(test, names):
    """Kill the first of the frontends with SIGKILL and start a new one at once."""
    started, _, worker = await test.start(names)
    held = test.prompts("held", 4, 4)
    for name in held:
        await worker.fill(name)
    for frontend in started:
        for name in held:
            await test.wait_hint(frontend, name, 15)
    owners = dict(test.owners)
    log = "\n".join(test.producer_lines(started[0]))
    # With two frontends, the killed one's owner is the one that its own log names.
    old = [key for key, (owner, _) in owners.items() if len(owners) == 1 or owner_in(owner, log)]
    if len(old) != 1:
        raise Failure(f"cannot tell the killed frontend's owner: {owners}, {log}")
    [old] = old
    others = [Traffic(test, frontend, held) for frontend in started[1:]]
    sent, gone = await test.stop(started[0], signal.SIGKILL)
    begun = now()
    fresh = await test.frontend("frontend-new")
    await test.model_state(fresh, True, begun)
    traffic = Traffic(test, fresh, held)
    if not others:
        # Its producer has to learn the positions again, while the old record still exists.
        for name in held:
            await worker.store(name)
            learned = await worker.drop(name)
    hinted = lambda: next((r for r in traffic.since(begun) if r["guard_blocks"]), None)  # noqa: E731
    first = await test.until("a Guard hint from the new frontend", 60, hinted)
    old_gone = lambda: all(t[1] is not None for t in test.owner_files(old).values())  # noqa: E731
    await test.until("the old owner's records go", 60, old_gone)
    expired = max(times[1] for times in test.owner_files(old).values())
    await asyncio.sleep(5)
    await traffic.stop()
    for other in others:
        await other.stop()
    left = await test.survey(fresh, held)
    new = [key for key in test.owners if key not in owners]
    both = [r for r in traffic.rows if first["sent"] <= r["sent"] < expired]
    later = [r for r in traffic.rows if r["sent"] >= expired]
    ok = [r for r in traffic.since(begun) if r["status"] == 200]
    beside = [r for other in others for r in other.since(gone)]
    test.result = {
        "old owner": owners[old][0],
        "new owners": [test.owners[key][0] for key in new],
        "kill to new owner's record, s": (
            round(min(test.files[test.owners[key][1]][0] for key in new) - gone, 3) if new else None
        ),
        "kill to old owner's last record gone, s": round(expired - gone, 3),
        "start to first 200, s": round(ok[0]["done"] - begun, 3),
        "first 200 to first Guard hint, s": round(first["done"] - ok[0]["done"], 3),
        "positions known to first Guard hint, s": (
            None if others else round(first["sent"] - learned, 3)
        ),
        "while both records exist: requests, with Guard hint": [
            len(both),
            sum(1 for r in both if r["guard_blocks"]),
        ],
        "after the old one went: requests, with Guard hint": [
            len(later),
            sum(1 for r in later if r["guard_blocks"]),
        ],
        "hinted at the end": left[:2],
        "other frontend: requests, with Guard hint": [
            len(beside),
            sum(1 for r in beside if r["guard_blocks"]),
        ],
        "files of the old owner left": [
            str(path.relative_to(test.discovery))
            for path in test.discovery.rglob("*")
            if old in path.name
        ],
        "new frontend's log lines that name the old owner": [
            line for line in test.producer_lines(fresh) if old in line or owner_in(owners[old][0], line)
        ],
        "producer": test.producer_lines(fresh),
    }


async def frontend_exit(test):
    """Exits of frontends with a published Guard, with the Guard options only, and without them."""
    [frontend], _, worker = await test.start()
    [held] = test.prompts("held", 1, 4)
    await worker.fill(held)
    await test.wait_hint(frontend, held, 15)
    await test.stop(frontend)
    for index in range(3):
        for kind in ("published", "unpublished", "plain"):
            name = f"frontend-{kind}-{index + 1}"
            begun = now()
            frontend = await test.frontend(name, guard=kind != "plain")
            await test.model_state(frontend, True, begun)
            if kind == "published":
                await worker.store(held)
                await worker.drop(held)
                await test.wait_hint(frontend, held, 20)
            for _ in range(10):
                row = await test.request(frontend, held)
                if row["status"] != 200:
                    raise Failure(f"{name}: {row}")
            await asyncio.sleep(2)
            await test.stop(frontend)


async def later_frontend(test):
    """8. A frontend that starts later learns only from the first one's new events, then stays alone.

    Before it starts, the Worker describes the blocks. Afterwards a KVCR core without a Dynamo
    Worker offers half of them to the Guard, so no Worker sends an event: the late frontend can
    learn them only from the events of the first frontend's Guard owner.
    """
    [first], _, worker = await test.start()
    old = test.prompts("old", 2, 4)  # Published by the first frontend before the late one starts.
    fresh = test.prompts("fresh", 2, 4)  # Published by the first frontend after that.
    for name in old:
        await worker.fill(name)
    for name in fresh:
        await worker.store(name)
        await worker.drop(name)
    for name in old:
        await test.wait_hint(first, name, 15)
    filler = Worker(test, "filler", None, (await test.core("filler"))[0])
    await asyncio.sleep(1)
    sent_events = worker.sent_events
    began = now()
    late = await test.frontend("frontend-late")
    await test.model_state(late, True, began)
    await asyncio.sleep(3)
    before = dict(test.owners)
    offered = {}
    for name in fresh:
        offered[name] = await filler.fill(name)
    hinted_after = {
        frontend.name: round(
            (await test.wait_hint(frontend, fresh[-1], 15))["sent"] - offered[fresh[-1]], 3
        )
        for frontend in (first, late)
    }
    own = lambda: [key for key in test.owners if key not in before]  # noqa: E731
    failure = None
    try:
        await test.until("the late frontend publishes its own Guard owner", 20, own)
    except Failure as error:
        failure = str(error)
    await asyncio.sleep(2)
    both = [(await test.survey(late, names))[:2] for names in (old, fresh)]
    traffic = Traffic(test, late, fresh)
    await asyncio.sleep(1)
    sent, gone = await test.stop(first)
    await asyncio.sleep(10)
    await traffic.stop()
    alone = [(await test.survey(late, names))[:2] for names in (old, fresh)]
    rows = traffic.since(sent)
    test.result = {
        "Guard owners before the offer": len(before),
        "offer to the late frontend's own owner record, s": (
            round(test.files[test.owners[own()[0]][1]][0] - offered[fresh[0]], 3) if own() else failure
        ),
        "offer to hint, by frontend, s": hinted_after,
        "Worker events since the late frontend started": worker.sent_events - sent_events,
        "late frontend, both run, [hinted, all] of blocks published before / after its start": both,
        "late frontend alone, the same": alone,
        "late frontend, requests since the first one's stop": len(rows),
        "of these accepted": sum(1 for r in rows if r["status"] == 200),
        "of these without a Guard hint": sum(1 for r in rows if not r["guard_blocks"]),
        "late frontend's producer": test.producer_lines(late),
    }
    if worker.sent_events != sent_events:
        raise Failure("the Worker sent events after the late frontend's start")
    if failure or alone[1][0] != alone[1][1]:
        raise Failure(f"the late frontend did not keep the hints: {failure}, {alone}")


async def two_domains(test):
    """9. Two Workers of different indexer domains at one endpoint, with one Guard."""
    [frontend], _, one = await test.start()
    two = await test.worker("worker-2", semantics="0a")
    await two.step("subscribed")
    await asyncio.sleep(2)
    [by_one], [by_two] = test.prompts("one", 1, 4), test.prompts("two", 1, 4)
    names = [by_one, by_two]
    await one.fill(by_one)
    await two.fill(by_two)
    await asyncio.sleep(5)
    traffic = Traffic(test, frontend, names, period=0.05)
    await asyncio.sleep(5)
    await traffic.stop()
    counts = {}
    for row in traffic.rows:
        key = f"{row['prompt']}, answered by {row.get('worker')}, status {row['status']}"
        entry = counts.setdefault(key, {"requests": 0, "with a Guard hint": 0})
        entry["requests"] += 1
        entry["with a Guard hint"] += row["guard_blocks"] > 0
    await test.stop_worker(one)
    await asyncio.sleep(1)
    left = await test.survey(frontend, names)
    test.result = {
        "both Workers": counts,
        "only worker-2, blocks hinted by prompt": left[2],
        "Guard owners": [owner for owner, _ in test.owners.values()],
        "producer": test.producer_lines(frontend),
    }
    if left[0] != left[1] or any(e["requests"] != e["with a Guard hint"] for e in counts.values()):
        raise Failure("not every request got a Guard hint")


def owner_in(owner, text):
    """Whether `text` names the owner by its last part, the slot."""
    return owner.rsplit("/", 1)[1] in text


async def kill_frontend(test):
    """B. Kill the only frontend with SIGKILL and start a new one."""
    await killed_frontend(test, ("frontend-1",))


async def kill_one_of_two(test):
    """B2. The same while a second frontend keeps running."""
    await killed_frontend(test, ("frontend-1", "frontend-2"))


CASES = {
    "normal": normal,
    "replace": replace,
    "full-list": full_list,
    "restart-guard": restart_guard,
    "restart-frontend": restart_frontend,
    "two-frontends": two_frontends,
    "wrong-endpoint": wrong_endpoint,
    "early-frontend": early_frontend,
    "kill-frontend": kill_frontend,
    "kill-one-of-two": kill_one_of_two,
    "frontend-exit": frontend_exit,
    "later-frontend": later_frontend,
    "two-domains": two_domains,
}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--kvcr-python", required=True)
    parser.add_argument("--producer", choices=("frontend", "process"), default="frontend")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--replacements", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=16384)
    parser.add_argument("--keep-going", action="store_true", help="run later cases after a failure")
    options = parser.parse_args()
    failed = False
    for case in options.cases.split(","):
        # 1 MiB blocks as in the earlier test; small ones where their number matters.
        small = case == "full-list"
        options.block_bytes = 4096 if small else 1 << 20
        options.slots = 64 if small else 16
        options.pool_gb = "0.125" if small else "0.0625"
        test = Test(options, case)
        test.say(CASES[case].__doc__)
        try:
            await CASES[case](test)
            if test.problems:
                raise Failure(f"{len(test.problems)} problems: {test.problems[:3]}")
            verdict = "DONE"
        except (Failure, asyncio.TimeoutError) as failure:
            verdict, failed = f"FAILED: {type(failure).__name__}: {failure}", True
        finally:
            await test.close()
        if test.problems and verdict == "DONE":
            verdict, failed = f"FAILED while closing: {test.problems[:3]}", True
        test.say(json.dumps(test.result, indent=1))
        test.say(verdict)
        if failed and not options.keep_going:
            break
    return failed


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
