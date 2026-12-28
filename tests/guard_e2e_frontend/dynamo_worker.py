# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A real Dynamo Worker process without an engine, for driver.py.

It registers and attaches to the KV state agent as `dynamo.vllm` does. In place of vLLM it answers
every request with two fixed tokens and publishes the raw KV events that it reads from stdin, one
JSON event per line. It reports to stdout, one JSON line each, with the system's monotonic time:
its own steps, and for every request the prompt's last four tokens and the router's hint.
"""

import argparse
import asyncio
import json
import os
import signal
import sys
import time

import msgspec
import zmq
import zmq.asyncio

from dynamo.common.constants import (
    KV_HINT_TRANSFER_CAPABILITY_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
)
from dynamo.common.kv_state_agent import worker_raw_topic
from dynamo.llm import (
    KvStateAttachmentOwner,
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True, help="namespace.component.endpoint")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    args = parser.parse_args()

    # Native code may write to stdout.
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    def report(what, **more):
        print(json.dumps({"t": time.monotonic(), "what": what, **more}), file=out)

    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(
        loop, "file", "tcp", event_plane="zmq", response_plane="tcp"
    )
    endpoint = runtime.endpoint(args.endpoint)
    report("started", worker_id=endpoint.connection_id())

    # XPUB is a PUB socket that also tells when the state agent has subscribed.
    raw = zmq.asyncio.Context.instance().socket(zmq.XPUB)
    raw.sndhwm = 0
    port = raw.bind_to_random_port("tcp://127.0.0.1")
    topic = worker_raw_topic([args.owner])
    attachment = KvStateAttachmentOwner(
        endpoint,
        endpoint.connection_id(),
        [
            {
                "cache_owner_id": args.owner,
                "global_dp_rank": 0,
                "kv_state_endpoint": args.endpoint.replace(".", "/"),
                "indexer_domain_id": args.owner.split("/", 1)[0],
                "kv_block_size": args.block_size,
                "raw_zmq_endpoint": f"tcp://127.0.0.1:{port}",
                "raw_topic": topic,
                "process_local_inventory": True,
                "router_hint_source": {
                    "source_control_endpoint": args.control,
                    "worker_type": "aggregated",
                    "topology_domains": {},
                },
            }
        ],
    )
    await attachment.start()
    report("attached")

    async def publish_events():
        await raw.recv()
        report("subscribed")
        reader = asyncio.StreamReader(limit=1 << 26)
        await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin
        )
        sequence = 0
        while line := await reader.readline():
            batch = msgspec.msgpack.encode([0.0, [json.loads(line)], 0])
            await raw.send_multipart(
                [topic.encode(), sequence.to_bytes(8, "big"), batch]
            )
            sequence += 1

    publisher = asyncio.create_task(publish_events())

    async def generate(request, context):
        report(
            "request", tag=request["token_ids"][-4:], hint=request.get("kv_hint")
        )
        yield {"token_ids": [32]}
        yield {"token_ids": [32], "finish_reason": "stop"}

    async def stop():
        report("stopping")
        await attachment.close()
        report("detached")
        runtime.shutdown()

    loop.add_signal_handler(signal.SIGTERM, lambda: loop.create_task(stop()))

    # The same runtime data as dynamo.vllm with a state agent and a KVCR tier.
    config = ModelRuntimeConfig()
    config.set_engine_specific(
        KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, json.dumps("aggregated")
    )
    config.set_engine_specific(KV_HINT_TRANSFER_CAPABILITY_KEY, json.dumps(True))
    config.context_length = 1 << 17
    config.kv_state_endpoint = args.endpoint.replace(".", "/")
    config.kv_event_source_mode = "state_agent_v2"
    await register_model(
        ModelInput.Tokens,
        ModelType.Chat | ModelType.Completions,
        endpoint,
        args.model_path,
        args.model_name,
        kv_cache_block_size=args.block_size,
        runtime_config=config,
        worker_type=WorkerType.Aggregated,
        ignore_weights=True,
    )
    report("registered")
    try:
        await endpoint.serve_endpoint(generate, graceful_shutdown=True)
    finally:
        publisher.cancel()
        report("exiting")


if __name__ == "__main__":
    asyncio.run(main())
