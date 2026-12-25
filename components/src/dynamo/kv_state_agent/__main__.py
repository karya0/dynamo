# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone, multi-slot KV state-agent host."""

import argparse
import asyncio
import json
import logging
import os
import signal
from typing import Any

import uvloop

from dynamo.llm import KvStateAgentHost
from dynamo.runtime import DistributedRuntime, dynamo_worker
from dynamo.runtime.logging import configure_dynamo_logging

configure_dynamo_logging()
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dynamo KV state-agent host")
    parser.add_argument("--max-slots", type=int, default=8)
    parser.add_argument(
        "--slots-per-socket",
        type=int,
        default=1,
        help=(
            "Slots sharing one output PUB socket and one raw-input SUB socket. "
            "Each router connection buffers one PUB's traffic for all of its slots, "
            "so keep this small (for example 8): enough to stay under the ZMQ "
            "socket limit with many slots, few enough that one busy router "
            "connection does not overflow. Above 1, every router must support "
            "shared publisher endpoints; pooled raw input needs a distinct raw "
            "topic per source."
        ),
    )
    guard_options = parser.add_argument_group(
        "KVCR Guard",
        "Publish the blocks of one KVCR Guard and host no slots. "
        "These options require each other.",
    )
    guard_options.add_argument(
        "--guard-address",
        help="tcp://host:port where the Guard publishes the list of its blocks",
    )
    guard_options.add_argument(
        "--guard-kv-state-endpoint",
        help="The workers' endpoint, as namespace/component/endpoint",
    )
    guard_options.add_argument(
        "--guard-owner-id", help="The Guard's own cache owner ID"
    )
    guard_options.add_argument(
        "--guard-block-size", type=int, help="The workers' tokens per KV block"
    )
    args = parser.parse_args()
    guard = {
        "address": args.guard_address,
        "kv_state_endpoint": args.guard_kv_state_endpoint,
        "owner_id": args.guard_owner_id,
        "block_size": args.guard_block_size,
    }
    given = [value is not None for value in guard.values()]
    if any(given) and not all(given):
        parser.error("the --guard-* options require each other")
    args.guard = guard if all(given) else None
    return args


class HostDiagnostics:
    def __init__(self, host: KvStateAgentHost):
        self._host = host

    async def health(self, _request):
        status = await self._host.status()
        if not status.get("healthy", False):
            raise RuntimeError(
                status.get("error", "KV state-agent host supervisor is not running")
            )
        yield status


async def run_guard(
    runtime: DistributedRuntime, namespace: str, config: dict[str, Any]
) -> None:
    loop = asyncio.get_running_loop()
    signals = (signal.SIGTERM, signal.SIGINT)
    for sig in signals:
        loop.add_signal_handler(sig, runtime.shutdown)
    try:
        # Returns once the runtime shuts down and the Guard's blocks are withdrawn.
        await KvStateAgentHost.run_guard(
            runtime.endpoint(f"{namespace}.kv_state_agent.guard"), json.dumps(config)
        )
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)


@dynamo_worker()
async def worker(runtime: DistributedRuntime) -> None:
    args = parse_args()
    if args.max_slots <= 0:
        raise ValueError("--max-slots must be greater than zero")
    if args.slots_per_socket <= 0:
        raise ValueError("--slots-per-socket must be greater than zero")

    namespace = os.environ.get("DYN_NAMESPACE", "dynamo")
    if args.guard is not None:
        await run_guard(runtime, namespace, args.guard)
        return
    host = KvStateAgentHost(
        runtime.endpoint(f"{namespace}.kv_state_agent.control"),
        args.max_slots,
        args.slots_per_socket,
    )
    await host.start()
    health_task: asyncio.Future[Any] | None = None
    termination_task: asyncio.Future[Any] | None = None
    stop_task: asyncio.Future[Any] | None = None
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    installed: list[signal.Signals] = []
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
            installed.append(sig)
        stop_task = asyncio.ensure_future(stop.wait())
        diagnostics = HostDiagnostics(host)
        health_task = asyncio.ensure_future(
            runtime.endpoint(f"{namespace}.kv_state_agent.health").serve_endpoint(
                diagnostics.health,
                graceful_shutdown=True,
                metrics_labels=[("service", "kv_state_agent")],
                health_check_payload={"text": "health"},
            )
        )
        # PyO3 exposes this as an awaitable Future, not necessarily a coroutine.
        termination_task = asyncio.ensure_future(host.wait_terminated())
        logger.info("KV state-agent host started with max_slots=%d", args.max_slots)
        done, _ = await asyncio.wait(
            {health_task, termination_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if termination_task in done:
            raise RuntimeError("KV state-agent host intent watch terminated")
        if health_task in done:
            await health_task
    finally:
        try:
            tasks = [
                task
                for task in (health_task, termination_task, stop_task)
                if task is not None
            ]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await host.shutdown()
            logger.info("KV state-agent host stopped")
        finally:
            for sig in installed:
                loop.remove_signal_handler(sig)
            if stop.is_set():
                runtime.shutdown()


def main() -> None:
    uvloop.run(worker())


if __name__ == "__main__":
    main()
