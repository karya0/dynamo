# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DRAM Guard registrar (proof of concept).

Runs beside a GPU-less KVCR Guard. It tells routers where the Guard is and which blocks it
holds, for the `dram_guard` hint policy:

- input: the Guard's inventory JSONL (KVCR `--inventory-jsonl`), one object per line with
  `removed` (bool) and `block_hashes` (list; integer entries are engine block hashes, other
  entries are skipped). Nothing else in the line is read.
- output: delta events on the event plane of `<namespace>.dram_guard.inventory`, in the
  multimodal embedding cache's delta format: `added_keys` / `removed_keys` hold decimal hashes,
  plus one `endpoint=<guard control endpoint>` key, re-announced every `--announce-seconds`.

Routers subscribe in `dynamo-router-host` (`dram_guard.rs`). A router that starts after a hash
was published does not learn it: there is no snapshot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from typing import Iterable, Protocol

logger = logging.getLogger(__name__)

ENDPOINT_KEY_PREFIX = "endpoint="
COMPONENT = "dram_guard"
ENDPOINT = "inventory"
_U64 = 1 << 64
_dropped_hashes_logged = False


class DeltaPublisher(Protocol):
    def publish_delta(self, added_keys: list[str], removed_keys: list[str]) -> None:
        ...


def parse_line(line: str) -> tuple[list[int], list[int]] | None:
    """(stored, removed) engine hashes in one inventory line; None for a line to skip."""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict):
        return None
    hashes = event.get("block_hashes") or []
    if not isinstance(hashes, list):
        return None
    # bool is an int subclass: never a hash.
    valid = [
        h % _U64 for h in hashes if isinstance(h, int) and not isinstance(h, bool)
    ]
    global _dropped_hashes_logged
    if len(valid) != len(hashes) and not _dropped_hashes_logged:
        _dropped_hashes_logged = True
        logger.warning(
            "Skipping non-integer block_hashes in the Guard inventory (logged once); "
            "the Guard's key encoding may not be the engine's integer hash"
        )
    if not valid:
        return None
    return ([], valid) if event.get("removed") is True else (valid, [])


class Registrar:
    def __init__(self, publisher: DeltaPublisher, guard_endpoint: str) -> None:
        if not guard_endpoint:
            raise ValueError("guard_endpoint must not be empty")
        self._publisher = publisher
        self._endpoint_key = ENDPOINT_KEY_PREFIX + guard_endpoint

    def announce(self) -> None:
        self._publisher.publish_delta([self._endpoint_key], [])

    def forward(self, lines: Iterable[str]) -> int:
        """Publish the hashes in `lines` as one delta; returns how many it published.

        A hash that appears more than once keeps only its last operation, so the delta's two
        lists never share a hash.
        """
        last: dict[int, bool] = {}  # hash -> stored?
        for line in lines:
            parsed = parse_line(line)
            if parsed is None:
                continue
            for h in parsed[0]:
                last.pop(h, None)
                last[h] = True
            for h in parsed[1]:
                last.pop(h, None)
                last[h] = False
        added = [str(h) for h, stored in last.items() if stored]
        removed = [str(h) for h, stored in last.items() if not stored]
        if added or removed:
            self._publisher.publish_delta(added, removed)
        return len(added) + len(removed)


async def follow(path: str, registrar: Registrar, poll_seconds: float = 0.2) -> None:
    """Tail `path` from its start, forwarding complete lines; waits for the file to appear."""
    while not os.path.exists(path):
        await asyncio.sleep(poll_seconds)
    with open(path, encoding="utf-8") as file:
        pending = ""
        while True:
            chunk = file.read()
            if not chunk:
                await asyncio.sleep(poll_seconds)
                continue
            pending += chunk
            *lines, pending = pending.split("\n")
            registrar.forward(lines)


async def announce_forever(registrar: Registrar, seconds: float) -> None:
    while True:
        registrar.announce()
        await asyncio.sleep(seconds)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DRAM Guard registrar (PoC)")
    parser.add_argument(
        "--guard-endpoint",
        required=True,
        help="The Guard's KV control endpoint, as workers dial it (tcp://host:port)",
    )
    parser.add_argument(
        "--inventory-jsonl", required=True, help="The Guard's inventory JSONL path"
    )
    parser.add_argument(
        "--namespace",
        default=None,
        help="Defaults to DYN_NAMESPACE; DYN_NAMESPACE_WORKER_SUFFIX is appended, as workers do",
    )
    parser.add_argument("--announce-seconds", type=float, default=10.0)
    args = parser.parse_args(argv)
    from dynamo.common.utils.namespace import get_worker_namespace  # needs the bindings

    # The router host subscribes in the workers' namespace, which carries the worker suffix.
    args.namespace = get_worker_namespace(args.namespace)
    return args


def main() -> None:
    # Imported here so the parsing above runs without the built bindings.
    import uvloop

    from dynamo.llm import MultimodalEmbeddingCachePublisher
    from dynamo.runtime import DistributedRuntime, dynamo_worker
    from dynamo.runtime.logging import configure_dynamo_logging

    configure_dynamo_logging()
    args = parse_args()

    @dynamo_worker()
    async def worker(runtime: DistributedRuntime) -> None:
        publisher = MultimodalEmbeddingCachePublisher()
        await publisher.create_endpoint(
            runtime.endpoint(f"{args.namespace}.{COMPONENT}.{ENDPOINT}")
        )
        registrar = Registrar(publisher, args.guard_endpoint)
        logger.info(
            "DRAM Guard registrar: %s from %s",
            args.guard_endpoint,
            args.inventory_jsonl,
        )
        await asyncio.gather(
            announce_forever(registrar, args.announce_seconds),
            follow(args.inventory_jsonl, registrar),
        )

    uvloop.run(worker())
