# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from dynamo.dram_guard.registrar import Registrar, parse_args, parse_line

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
]


class _Publisher:
    def __init__(self) -> None:
        self.deltas: list[tuple[list[str], list[str]]] = []

    def publish_delta(self, added_keys: list[str], removed_keys: list[str]) -> None:
        self.deltas.append((added_keys, removed_keys))


def _line(hashes, removed=False) -> str:
    # The KVCR Guard's inventory line; only removed and block_hashes are read.
    return json.dumps(
        {
            "guard_index": 0,
            "keys": ["ab"],
            "tier": "dram",
            "removed": removed,
            "block_hashes": hashes,
        }
    )


def test_parse_line_keeps_integer_hashes_only():
    assert parse_line(_line([1, None, "ff", True, -1])) == ([1, 2**64 - 1], [])
    assert parse_line(_line([5], removed=True)) == ([], [5])
    assert parse_line(_line(None)) is None
    assert parse_line("not json") is None


def test_registrar_announces_and_forwards_one_delta():
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.announce()
    published = registrar.forward([_line([1, 2]), "", _line([3], removed=True)])
    assert published == 3
    assert publisher.deltas == [
        (["endpoint=tcp://guard:23280"], []),
        (["1", "2"], ["3"]),
    ]
    assert registrar.forward([_line(None)]) == 0
    assert len(publisher.deltas) == 2


def test_forward_keeps_the_last_operation_per_hash():
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.forward(
        [
            _line([7], removed=True),
            _line([7]),
            _line([8]),
            _line([8], removed=True),
        ]
    )
    assert publisher.deltas == [(["7"], ["8"])]


def test_parse_line_logs_dropped_hashes_once(caplog):
    from dynamo.dram_guard import registrar

    registrar._dropped_hashes_logged = False
    with caplog.at_level("WARNING", logger=registrar.logger.name):
        parse_line(_line(["ff"]))
        parse_line(_line(["ee"]))
    assert len(caplog.records) == 1


def test_namespace_follows_the_worker_namespace(monkeypatch):
    argv = ["--guard-endpoint", "tcp://g:1", "--inventory-jsonl", "/x"]
    monkeypatch.setenv("DYN_NAMESPACE", "ns")
    monkeypatch.setenv("DYN_NAMESPACE_WORKER_SUFFIX", "abc")
    assert parse_args(argv).namespace == "ns-abc"
    assert parse_args(argv + ["--namespace", "other"]).namespace == "other-abc"
    monkeypatch.delenv("DYN_NAMESPACE_WORKER_SUFFIX")
    assert parse_args(argv).namespace == "ns"
