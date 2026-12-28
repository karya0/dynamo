# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.metadata
import json
import logging
import sys
import types
from pathlib import Path

import pytest

from dynamo.common.config_dump import dump_config
from dynamo.frontend import main as frontend_main
from dynamo.frontend.main import (
    CHAT_PROCESSOR_ENTRYPOINT_GROUP,
    parse_args,
    setup_custom_chat_engine_factory,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.fixture(autouse=True)
def clear_input_mode_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DYN_INTERACTIVE",
        "DYN_KSERVE_GRPC_SERVER",
        "DYN_CHAT_PROCESSOR",
        "DYN_CHAT_PROCESSOR_CONFIG",
        "DYN_FRONTEND_ROUTE_EXTENSIONS",
        "DYN_PREPROCESS_WORKERS",
        "DYN_TOOL_CALL_PARSER",
        "DYN_REASONING_PARSER",
        "DYN_ENABLE_ANTHROPIC_API",
        "DYN_KV_CACHE_BLOCK_SIZE",
        "DYN_KVCR_GUARD_ADDRESS",
        "DYN_KVCR_GUARD_WORKER_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("argv", "env_value", "deprecated_name"),
    [
        (["--enable-anthropic-api"], None, "--enable-anthropic-api"),
        (["--no-enable-anthropic-api"], None, "--no-enable-anthropic-api"),
        ([], "0", "DYN_ENABLE_ANTHROPIC_API"),
    ],
)
def test_anthropic_enablement_options_warn_once(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    env_value: str | None,
    deprecated_name: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["dynamo.frontend", *argv])
    if env_value is not None:
        monkeypatch.setenv("DYN_ENABLE_ANTHROPIC_API", env_value)

    with pytest.warns(
        FutureWarning,
        match=rf"{deprecated_name} is deprecated.*v1\.9.*/v1/messages is on by default",
    ) as warnings:
        parse_args()

    assert len(warnings) == 1


def test_anthropic_enablement_flag_is_hidden(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["dynamo.frontend", "--help"])

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 0
    assert "enable-anthropic-api" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["--interactive", "--kserve-grpc-server"])
@pytest.mark.parametrize("processor", ["vllm", "sglang"])
def test_reject_python_chat_processor_in_non_http_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    processor: str,
) -> None:
    # The error must describe the unsupported mode even without backend packages.
    monkeypatch.setitem(sys.modules, processor, None)
    monkeypatch.setattr(
        sys, "argv", ["dynamo.frontend", mode, "--dyn-chat-processor", processor]
    )

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--dyn-chat-processor" in error
    assert mode in error


@pytest.mark.parametrize("mode", ["--interactive", "--kserve-grpc-server"])
def test_native_chat_processor_keeps_non_http_modes(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["dynamo.frontend", mode])

    config, _, _, _ = parse_args()

    assert config.chat_processor == "dynamo"


@pytest.mark.parametrize(
    ("option", "env_var", "env_value", "cli_value"),
    [
        pytest.param(
            "tool-call-parser", "DYN_TOOL_CALL_PARSER", "glm47", "hermes", id="tool"
        ),
        pytest.param(
            "reasoning-parser", "DYN_REASONING_PARSER", "glm45", "qwen3", id="reasoning"
        ),
    ],
)
@pytest.mark.parametrize(
    ("use_env", "use_cli"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["unset", "env-only", "cli-only", "cli-overrides-env"],
)
@pytest.mark.parametrize("processor", ["dynamo", "sglang"])
def test_http_processor_parser_precedence(
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    env_var: str,
    env_value: str,
    cli_value: str,
    use_env: bool,
    use_cli: bool,
    processor: str,
) -> None:
    argv = ["dynamo.frontend", "--dyn-chat-processor", processor]
    expected = None
    if use_env:
        monkeypatch.setenv(env_var, env_value)
        expected = env_value
    if use_cli:
        argv.extend([f"--{option}", cli_value])
        expected = cli_value
    monkeypatch.setattr(sys, "argv", argv)

    config, _, processor_flags, _ = parse_args()

    assert config.chat_processor == processor
    assert processor_flags is not None
    assert getattr(config, option.replace("-", "_")) == expected


@pytest.mark.parametrize(
    ("option", "env_var", "valid_name"),
    [
        ("tool-call-parser", "DYN_TOOL_CALL_PARSER", "hermes"),
        ("reasoning-parser", "DYN_REASONING_PARSER", "glm45"),
    ],
)
@pytest.mark.parametrize("source", ["cli", "environment"])
def test_dynamo_rejects_invalid_resolved_parser(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
    env_var: str,
    valid_name: str,
    source: str,
) -> None:
    argv = ["dynamo.frontend"]
    if source == "cli":
        argv.extend([f"--{option}", "not_a_parser"])
    else:
        monkeypatch.setenv(env_var, "not_a_parser")
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert f"Unknown {option.removesuffix('-parser')} parser 'not_a_parser'" in error
    assert f"--{option}" in error
    assert env_var in error

    if source == "environment":
        # Validate after precedence has been resolved, so CLI can replace a bad default.
        monkeypatch.setattr(sys, "argv", [*argv, f"--{option}", valid_name])
        config, _, _, _ = parse_args()
        assert getattr(config, option.replace("-", "_")) == valid_name


def test_config_dump_contains_resolved_parser_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "frontend.json"
    monkeypatch.setenv("DYN_TOOL_CALL_PARSER", "glm47")
    monkeypatch.setenv("DYN_REASONING_PARSER", "glm45")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamo.frontend",
            "--dump-config-to",
            str(path),
            "--tool-call-parser",
            "hermes",
        ],
    )

    config, _, _, _ = parse_args()
    dump_config(config.dump_config_to, config)

    dumped_config = json.loads(path.read_text())["config"]
    assert dumped_config["tool_call_parser"] == "hermes"
    assert dumped_config["reasoning_parser"] == "glm45"


def test_http_sglang_processor_keeps_chat_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamo.frontend",
            "--dyn-chat-processor",
            "sglang",
            "--chat-template",
            "custom.jinja",
        ],
    )

    _, _, processor_flags, _ = parse_args()

    assert processor_flags is not None
    assert processor_flags.chat_template == "custom.jinja"


@pytest.fixture
def custom_chat_processor(monkeypatch: pytest.MonkeyPatch) -> dict:
    """A custom chat processor module whose provider records its call."""
    calls: dict = {}

    async def chat_engine_factory(instance_id, mdc, routed_engine):
        raise AssertionError("not called by these tests")

    def provider(config, options):
        calls["config"] = config
        calls["options"] = options
        return chat_engine_factory

    module = types.ModuleType("fake_chat_processor")
    module.provider = provider  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_chat_processor", module)
    entry_point = importlib.metadata.EntryPoint(
        name="fake",
        value="fake_chat_processor:provider",
        group=CHAT_PROCESSOR_ENTRYPOINT_GROUP,
    )
    entry_points = importlib.metadata.EntryPoints([entry_point])
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: entry_points)
    calls["factory"] = chat_engine_factory
    return calls


@pytest.mark.parametrize("name", ["fake", "fake_chat_processor:provider"])
def test_custom_chat_processor_gets_its_config(
    monkeypatch: pytest.MonkeyPatch, custom_chat_processor: dict, name: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamo.frontend",
            "--dyn-chat-processor",
            name,
            "--dyn-chat-processor-config",
            '{"render_workers": 8}',
        ],
    )

    config, _, _, provider = parse_args()
    factory = setup_custom_chat_engine_factory(config, provider)

    assert factory is custom_chat_processor["factory"]
    assert custom_chat_processor["config"] is config
    assert custom_chat_processor["options"] == {"render_workers": 8}


@pytest.mark.parametrize("extra_args", [[], ["--enable-auto-tool-choice"]])
def test_unknown_chat_processor_is_named_at_parse_time(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    custom_chat_processor: dict,
    extra_args: list[str],
) -> None:
    # A mistyped name must be reported as such, also when the flags of the
    # processor the user meant come with it.
    monkeypatch.setattr(
        sys,
        "argv",
        ["dynamo.frontend", "--dyn-chat-processor", "missing", *extra_args],
    )

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "Unknown chat processor 'missing'" in error
    assert "Available: fake" in error


def test_chat_processor_import_error_names_its_cause(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # The processor's module exists; one of its own imports does not.
    (tmp_path / "broken_chat_processor.py").write_text("import missing_dependency\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dynamo.frontend", "--dyn-chat-processor", "broken_chat_processor:provider"],
    )

    with pytest.raises(SystemExit) as exc:
        parse_args()

    assert exc.value.code == 2
    assert "No module named 'missing_dependency'" in capsys.readouterr().err


def test_chat_processor_config_needs_a_custom_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["dynamo.frontend", "--dyn-chat-processor-config", '{"render_workers": 8}'],
    )
    with pytest.raises(ValueError, match="only applies to a custom"):
        parse_args()


GUARD_OPTIONS = {
    "--kvcr-guard-address": "10.0.0.5:7001",
    "--kvcr-guard-worker-endpoint": "workers/backend/generate",
    "--kv-cache-block-size": "64",
}


def _guard_argv(options: dict[str, str]) -> list[str]:
    return ["dynamo.frontend", *(part for item in options.items() for part in item)]


@pytest.mark.parametrize("missing", GUARD_OPTIONS)
def test_guard_options_require_each_other(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    options = {k: v for k, v in GUARD_OPTIONS.items() if k != missing}
    monkeypatch.setattr(sys, "argv", _guard_argv(options))
    with pytest.raises(ValueError, match=f"missing: {missing}$"):
        parse_args()


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--kvcr-guard-address", "tcp://10.0.0.5:7001"),
        ("--kvcr-guard-address", "10.0.0.5"),
        ("--kvcr-guard-worker-endpoint", "workers.backend.generate"),
    ],
)
def test_guard_options_reject_other_formats(
    monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    monkeypatch.setattr(sys, "argv", _guard_argv(GUARD_OPTIONS | {option: value}))
    with pytest.raises(ValueError, match=f"{option} must be .*, got: {value}$"):
        parse_args()


def test_guard_options_reject_direct_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    options = GUARD_OPTIONS | {"--engine-url": "http://a:30001"}
    monkeypatch.setattr(sys, "argv", [*_guard_argv(options), "--direct"])
    with pytest.raises(ValueError, match="--direct cannot be .* --kvcr-guard-address"):
        parse_args()


@pytest.mark.parametrize("producer", ["stops", "fails", "hangs"])
@pytest.mark.timeout(10)
async def test_guard_producer_runs_beside_the_frontend(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, producer: str
) -> None:
    shutdown = asyncio.Event()
    producer_done = asyncio.Event()
    configs = []

    class Runtime:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def endpoint(self, path: str) -> str:
            return path

        def shutdown(self) -> None:
            shutdown.set()

    async def run_guard(endpoint: str, config_json: str) -> None:
        assert endpoint == "workers.frontend.kvcr_guard"
        configs.append(json.loads(config_json))
        if producer == "fails":
            producer_done.set()
            raise RuntimeError("no Guard today")
        await shutdown.wait()
        # The withdrawal takes a moment, or for ever.
        await asyncio.sleep(3600 if producer == "hangs" else 0.05)
        producer_done.set()

    async def make_engine(*_args) -> None:
        pass

    async def run_input(*_args) -> None:
        while not configs:
            await asyncio.sleep(0)
        if producer == "fails":
            await producer_done.wait()
        # A failed producer has not stopped the frontend, which ends on its own here.
        await asyncio.sleep(0.05)
        assert not shutdown.is_set()

    # async_main sets these; restore them after the test.
    monkeypatch.setenv(frontend_main.MIN_INITIAL_WORKERS_ENV, "0")
    monkeypatch.setenv(frontend_main.SESSION_AFFINITY_MAX_ENTRIES_ENV, "1")
    monkeypatch.setattr(
        asyncio.get_running_loop(), "add_signal_handler", lambda *_args: None
    )
    monkeypatch.setattr(sys, "argv", _guard_argv(GUARD_OPTIONS))
    monkeypatch.setattr(frontend_main, "DistributedRuntime", Runtime)
    monkeypatch.setattr(frontend_main, "make_engine", make_engine)
    monkeypatch.setattr(frontend_main, "run_input", run_input)
    monkeypatch.setattr(
        frontend_main, "KvStateAgentHost", types.SimpleNamespace(run_guard=run_guard)
    )
    if producer == "hangs":
        monkeypatch.setattr(frontend_main, "KVCR_GUARD_STOP_TIMEOUT_SECS", 0.05)
    caplog.set_level(logging.INFO, logger=frontend_main.__name__)

    await frontend_main.async_main()

    assert producer_done.is_set() == (producer != "hangs")
    assert configs == [
        {
            "address": "tcp://10.0.0.5:7001",
            "kv_state_endpoint": "workers/backend/generate",
            "block_size": 64,
        }
    ]
    assert ("no Guard today" in caplog.text) == (producer == "fails")
    assert ("before the KVCR Guard blocks are withdrawn" in caplog.text) == (
        producer == "hangs"
    )
