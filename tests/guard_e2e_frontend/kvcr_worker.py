# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One real KVCR Worker core for driver.py: real NIXL, DRAM only, no engine.

Reads one JSON command per line and answers each with one JSON line. Every answer carries the
KV events an engine would publish for the inventory changes KVCR reported since the last one.
Blocks are named by their tokens, one list per block, as one chain from the root.
"""

import argparse
import ctypes
import hashlib
import json
import os
import random
import socket
import sys
import time

from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions, RemoteFWDramOptions
from kvcr.hints.hint_types import KvHintsEnvelope, _HintAction
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

TIMEOUT = 60
MISS = (QueryStatus.MISS, None)
HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)


class VllmKeyAdapter:
    """vLLM's rule: the key is a block hash and four bytes of group index; the router sees the
    last 64 bits of the hash, big-endian (KVCRKeyAdapter and maybe_convert_block_hash)."""

    def encode_to_router(self, key):
        return int.from_bytes(key[:-4], "big") & ((1 << 64) - 1)


def free_port():
    with open("/proc/sys/net/ipv4/ip_local_port_range") as file:
        ceiling = int(file.read().split()[0])
    while True:
        port = random.randint(ceiling // 2, ceiling - 1)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass


class Worker:
    def __init__(self, name, digest, block_bytes, slots):
        self.name, self.block_bytes = name, block_bytes
        self.adapter = VllmKeyAdapter()
        self.blocks = {}  # Key to its tokens and parent hash.
        self.events = []
        self.requests = 0
        self.framework = ctypes.create_string_buffer(slots * block_bytes)
        self.pool = ctypes.create_string_buffer(2 * slots * block_bytes)
        control = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
        self.endpoint = control.endpoint
        self.kvcr = KVCR(
            KVCRConfig(
                nixl_agent_name=name,
                pool_layouts=[("", block_bytes)],
                nixl_listen_port=0,
                operation_timeout_ms=TIMEOUT * 1000,
                abandon_timeout_ms=2 * TIMEOUT * 1000,
                startup_timeout_seconds=TIMEOUT,
            ),
            KVCRBindings(
                key_adapter=self.adapter,
                framework_control=control,
                inventory_sink=self.record_inventory,
            ),
            KVCRBackendConfigs(
                framework_regions=[
                    RegionDescriptor(
                        addr=ctypes.addressof(self.framework), size=block_bytes, count=slots
                    )
                ],
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(self.pool), len(self.pool))]
                ),
                remote_fw_dram=RemoteFWDramOptions(
                    eager_ctrl_connect=False, compatibility_digest=digest
                ),
            ),
        )

    def keys(self, chain):
        """Keys as vLLM builds them: a SHA-256 chain over the tokens, then KV cache group 0."""
        parent, keys = b"", []
        for tokens in chain:
            digest = hashlib.sha256(parent + json.dumps(tokens).encode()).digest()
            key = BlockKey(digest + bytes(4))
            self.blocks[key] = (tokens, self.adapter.encode_to_router(parent + bytes(4)) if parent else None)
            keys.append(key)
            parent = digest
        return keys

    def payload(self, key):
        """Bytes that only this block has, known to every Worker."""
        seed = hashlib.sha256(b"payload" + key).digest()
        return seed * (self.block_bytes // len(seed))

    def record_inventory(self, event):
        assert event.tier is CacheTier.LOCAL_G2, event
        for key in event.keys:
            common = {
                "block_hashes": [self.adapter.encode_to_router(key)],
                "medium": "CPU",
                "group_idx": 0,
                "ownership": "kvcr",
                "kv_cache_spec_kind": "full_attention",
            }
            if event.removed:
                self.events.append({"type": "BlockRemoved", **common})
            else:
                tokens, parent = self.blocks[key]
                self.events.append(
                    {
                        "type": "BlockStored",
                        "parent_block_hash": parent,
                        "token_ids": tokens,
                        "block_size": len(tokens),
                        **common,
                    }
                )

    def until(self, what, done):
        end = time.monotonic() + TIMEOUT
        while time.monotonic() < end:
            if done():
                return
            time.sleep(0.001)
        raise TimeoutError(what)

    def finish(self, handle):
        results = {}

        def done():
            results.update(self.kvcr.poll_completed())
            return handle in results

        self.until("operation did not finish", done)
        return results[handle]

    def refs(self, keys):
        return {
            key: [MemoryRef(end_point_name=self.name, element_index=index)]
            for index, key in enumerate(keys)
        }

    def hashes(self, keys):
        return [self.adapter.encode_to_router(key) for key in keys]

    def store(self, chain):
        keys = self.keys(chain)
        for index, key in enumerate(keys):
            address = ctypes.addressof(self.framework) + index * self.block_bytes
            ctypes.memmove(address, self.payload(key), self.block_bytes)
        results = self.finish(self.kvcr.deposit(self.refs(keys)))
        assert all(results[key].success for key in keys), results
        assert self.kvcr.query(keys) == [HIT] * len(keys)
        # The hashes under which KVCR itself will look the blocks up.
        index = self.kvcr._core._block_hash_map
        assert [index.get(value) for value in self.hashes(keys)] == keys
        return {"hashes": self.hashes(keys)}

    def independent(self, action, hashes, **payload):
        self.requests += 1
        action = _HintAction(f"a{self.requests}", action, "1.0", {"block_hashes": hashes, **payload})
        self.kvcr.submit_hint(KvHintsEnvelope("0.1", f"m{self.requests}", [action]))

    def gone(self, keys):
        def done():
            list(self.kvcr.poll_completed())
            removed = {
                value
                for event in self.events
                if event["type"] == "BlockRemoved"
                for value in event["block_hashes"]
            }
            return self.kvcr.query(keys) == [MISS] * len(keys) and removed >= set(self.hashes(keys))

        self.until("the Worker kept its copy", done)
        return {}

    def move(self, chain, to):
        """Hand the blocks to the Guard at `to`; ends once this Worker holds none of them."""
        keys = self.keys(chain)
        self.independent("kv.move", self.hashes(keys), destination_control_endpoint=to)
        return self.gone(keys)

    def drop(self, chain):
        keys = [key for key in self.keys(chain) if self.kvcr.query([key]) == [HIT]]
        if not keys:
            return {}
        self.independent("kv.invalidate", self.hashes(keys))
        return self.gone(keys)

    def pull(self, chain, hint):
        """Read the blocks into zeroed memory with the router's hint, as Dynamo's vLLM handler
        passes it on (_build_vllm_kv_hints)."""
        keys = self.keys(chain)
        assert self.kvcr.query(keys) == [MISS] * len(keys), "the Worker holds a copy"
        ctypes.memset(self.framework, 0, len(self.framework))
        self.requests += 1
        request = f"pull-{self.requests}"
        actions = [
            _HintAction(
                str(action["action_id"]),
                str(action["action_type"]),
                str(action["action_version"]),
                dict(action["payload"]),
            )
            for action in hint["actions"]
        ]
        self.kvcr.submit_hint(
            KvHintsEnvelope(str(hint["protocol_version"]), str(hint["message_id"]), actions),
            request,
        )
        found = [str(status) for status in self.kvcr.query(keys, request)]
        results = self.finish(self.kvcr.deliver(self.refs(keys), request_id=request))
        self.kvcr.discard_hint(request)
        right = [
            results[key].success
            and ctypes.string_at(
                ctypes.addressof(self.framework) + index * self.block_bytes, self.block_bytes
            )
            == self.payload(key)
            for index, key in enumerate(keys)
        ]
        return {"right_bytes": right, "query": found}

    def poll(self):
        list(self.kvcr.poll_completed())
        return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--block-bytes", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    args = parser.parse_args()
    # NIXL and UCX may write to stdout.
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    worker = Worker(args.name, args.digest, args.block_bytes, args.slots)
    print(json.dumps({"endpoint": worker.endpoint}), file=answers)
    for line in sys.stdin:
        command = json.loads(line)
        start = time.monotonic()
        try:
            answer = getattr(worker, command.pop("op"))(**command)
        except Exception as error:  # noqa: BLE001 - the harness fails the test
            answer = {"error": f"{type(error).__name__}: {error}"}
        answer["ms"] = round((time.monotonic() - start) * 1000, 1)
        answer["events"], worker.events = worker.events, []
        print(json.dumps(answer), file=answers)
    worker.kvcr.close()


if __name__ == "__main__":
    main()
