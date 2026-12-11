"""Unit and integration tests for Pi's MultiVerse v1.1.0 Beaker integration."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
import beaker.tracing as beaker_tracing
from beaker import CaseResult, RetryableCaseError
from beaker.sdk.integration import (
    PinnedDatasetInfo,
    RolloutRuntime,
    SetupRuntime,
    validate_integration,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BEAKER_DIR = REPO_ROOT / ".beaker"
if str(BEAKER_DIR) not in sys.path:
    sys.path.insert(0, str(BEAKER_DIR))

import beaker_integration  # noqa: E402
from beaker_multiverse.data import MultiVerseCaseInput, MultiVerseExpected, MultiVerseRow  # noqa: E402
from beaker_multiverse.errors import MAX_MODEL_CALLS_ALLOWED, TURN_TIMEOUT_SECONDS  # noqa: E402
from beaker_multiverse.models import DEFAULT_MODEL, parse_model_spec  # noqa: E402
from pi_runner import (  # noqa: E402
    PiCandidateSession,
    _build_model_capabilities_payload,
    _resolve_eval_seam_paths,
)


def _make_session(
    *,
    model_spec: str = "openai:gpt-6-luna",
    turn_timeout_seconds: float = 0.25,
    max_model_calls: int = 320,
    abort_grace_seconds: float = 0.25,
    watchdog_poll_interval_seconds: float = 0.02,
) -> PiCandidateSession:
    return PiCandidateSession(
        candidate_root=REPO_ROOT,
        mcp_url="http://127.0.0.1:1/mcp",
        system_prompt="test system prompt",
        model=parse_model_spec(model_spec),
        turn_timeout_seconds=turn_timeout_seconds,
        max_model_calls=max_model_calls,
        abort_grace_seconds=abort_grace_seconds,
        watchdog_poll_interval_seconds=watchdog_poll_interval_seconds,
    )


async def _spawn_fake_worker(script: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )


# ---------------------------------------------------------------------------
# 1. Config, pin, anti-hardcoding guardrails, and evaluation-seam isolation
# ---------------------------------------------------------------------------


def test_beaker_yaml_model_defaults() -> None:
    cfg = yaml.safe_load((BEAKER_DIR / "beaker.yaml").read_text(encoding="utf-8"))
    extra = cfg["config_defaults"]["extra"]
    assert extra["agent_model"] == "openai:gpt-6-luna"
    assert extra["user_simulator_model"] == "google:gemini-3.6-flash"
    assert cfg["integrations"]["pi-multiverse"]["scorer_model"] == "google:gemini-3.1-pro-preview"


def test_pyproject_pins_stage1_beaker_multiverse() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    expected = (
        "https://github.com/rilixai/beaker-multiverse/archive/"
        "3175fb9b6ca2e7b9f2ae6cf9c3dc25a40ba2adcc.tar.gz"
    )
    assert expected in pyproject


def test_eval_seam_sealed_out_of_mutable_targets() -> None:
    # Old mutable eval seam must be removed.
    assert not (REPO_ROOT / "packages/coding-agent/src/experimental/multiverse-runner-cli.ts").exists()
    # Immutable eval seam lives under .beaker/.
    cli_path, resolver_path = _resolve_eval_seam_paths(REPO_ROOT)
    assert cli_path.parent == BEAKER_DIR
    assert resolver_path.parent == BEAKER_DIR
    assert cli_path.name == "multiverse-runner-cli.ts"
    assert resolver_path.name == "source-resolver.ts"

    targets = beaker_integration.integration.targets
    assert len(targets) == 1
    target_paths = targets[0].paths
    assert target_paths is not None
    assert "packages/coding-agent/src" not in target_paths
    for p in target_paths:
        assert not p.startswith(".beaker")
        assert "experimental" not in p
        assert "multiverse-runner-cli" not in p
        assert "source-resolver" not in p
        resolved = REPO_ROOT / p
        assert resolved.exists(), f"Declared mutable target missing: {p}"
        assert not resolved.is_symlink(), f"Declared mutable target is symlink: {p}"


def test_zero_git_symlinks_and_seed_file_count_under_limit() -> None:
    symlinks = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-s"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    symlink_entries = [line for line in symlinks.splitlines() if line.startswith("120000 ")]
    assert symlink_entries == [], f"Unexpected git-tracked symlinks: {symlink_entries}"

    seed_files = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", *beaker_integration.PI_MUTABLE_TARGETS],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert 0 < len(seed_files) < 2000
    assert not any(
        f.startswith("packages/coding-agent/src/experimental/")
        or "multiverse-runner-cli" in f
        or "source-resolver" in f
        for f in seed_files
    )


def test_anti_hardcoding_guardrails_present() -> None:
    instructions_path = BEAKER_DIR / "OPTIMIZATION_INSTRUCTIONS.md"
    assert instructions_path.is_file()
    text = instructions_path.read_text(encoding="utf-8")
    assert 200 < len(text) <= 8000
    for forbidden_example in ("shopster_", "gridwell_", "zira_"):
        assert forbidden_example in text
    assert ".beaker/" in text

    doc = beaker_integration.__doc__ or ""
    assert "shopster_" in doc
    assert "OPTIMIZATION_INSTRUCTIONS.md" in doc


def test_default_limits_and_model_capabilities_payload() -> None:
    sess = PiCandidateSession(
        candidate_root=REPO_ROOT,
        mcp_url="http://127.0.0.1:1/mcp",
        system_prompt="sys",
        model=parse_model_spec("openai:gpt-6-luna"),
    )
    assert sess.remaining_model_calls == MAX_MODEL_CALLS_ALLOWED == 320
    assert sess.turn_timeout_seconds == TURN_TIMEOUT_SECONDS == 900.0

    caps = _build_model_capabilities_payload(parse_model_spec("openai:gpt-6-luna"))
    assert caps["contextWindow"] == 1_050_000
    assert caps["maxTokens"] == 128_000
    assert caps["supportsSampling"] is False
    assert caps["supportsThinking"] is True


# ---------------------------------------------------------------------------
# 2. Error classification, scoreable 900s timeout, and mid-turn 320-call cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error_type", "error_text", "expected_reason"),
    [
        ("Error", "context_window_exceeded: maximum context length exceeded", "context_window"),
        ("Error", "Request blocked by content_filter policy", "policy_block"),
        ("Error", "Provider stopped with: MALFORMED_FUNCTION_CALL", "malformed"),
        ("Error", "Hit max_output_tokens limit", "output_limit"),
        ("Error", "pi model-call budget exceeded (budget: 320, used: 321)", "model_call_budget"),
        ("Error", "turn timed out after 900s", "turn_timeout"),
    ],
)
def test_classify_turn_error_scoreable_failures(
    error_type: str, error_text: str, expected_reason: str
) -> None:
    sess = _make_session()
    outcome = sess._classify_turn_reply(
        {"type": "turn_error", "errorType": error_type, "error": error_text},
        remaining=320,
        observed_calls=1,
        watchdog_reason=None,
        watchdog_error=None,
    )
    assert outcome.termination_reason == expected_reason
    assert outcome.termination_error is not None


@pytest.mark.parametrize(
    "error_text",
    [
        "429 Too Many Requests: rate limit exceeded",
        "HTTP 502 Bad Gateway",
        "HTTP 503 Service Unavailable",
        "Server disconnected without sending a response",
        "APITimeoutError: Request timed out after 240s",
        "Connection error.",
        "TypeError: fetch failed",
    ],
)
def test_classify_transient_provider_errors_retryable(error_text: str) -> None:
    sess = _make_session()
    with pytest.raises(RetryableCaseError):
        sess._classify_turn_reply(
            {"type": "turn_error", "errorType": "ProviderError", "error": error_text},
            remaining=320,
            observed_calls=1,
            watchdog_reason=None,
            watchdog_error=None,
        )

    with pytest.raises(RetryableCaseError):
        sess._classify_turn_reply(
            {
                "type": "turn_result",
                "response": "",
                "messages": [],
                "stopReason": "error",
                "errorMessage": error_text,
            },
            remaining=320,
            observed_calls=1,
            watchdog_reason=None,
            watchdog_error=None,
        )


def test_classify_setup_error_fails_fast() -> None:
    sess = _make_session()
    with pytest.raises(RuntimeError) as exc_info:
        sess._classify_turn_reply(
            {
                "type": "turn_result",
                "response": "",
                "messages": [],
                "stopReason": "error",
                "errorMessage": "422 unsupported_platform_endpoint",
            },
            remaining=320,
            observed_calls=1,
            watchdog_reason=None,
            watchdog_error=None,
        )
    assert not isinstance(exc_info.value, RetryableCaseError)


def test_classify_length_stop_reason_without_error_message() -> None:
    sess = _make_session()
    outcome = sess._classify_turn_reply(
        {
            "type": "turn_result",
            "response": "partial",
            "messages": [],
            "stopReason": "length",
            "errorMessage": None,
        },
        remaining=320,
        observed_calls=1,
        watchdog_reason=None,
        watchdog_error=None,
    )
    assert outcome.termination_reason == "output_limit"


@pytest.mark.asyncio
async def test_watchdog_mid_turn_budget_abort_graceful() -> None:
    script = r"""
import json, sys, threading
req = json.loads(sys.stdin.readline())
assert req["type"] == "turn"
assert req["maxModelCalls"] == 3
for i in range(1, 5):
    print(json.dumps({"type": "model_call", "turnCalls": i, "totalCalls": i}), flush=True)
abort_msg = json.loads(sys.stdin.readline())
assert abort_msg["type"] == "abort"
assert abort_msg["reason"] == "model_call_budget"
print(json.dumps({
    "type": "turn_result",
    "response": "partial before cap",
    "messages": [
        {"role": "assistant", "content": [{"type": "text", "text": "step 1"}], "usage": {"input": 10, "output": 5}, "stopReason": "toolUse"},
        {"role": "assistant", "content": [{"type": "text", "text": "step 2"}], "usage": {"input": 12, "output": 6}, "stopReason": "toolUse"},
        {"role": "assistant", "content": [{"type": "text", "text": "step 3"}], "usage": {"input": 14, "output": 7}, "stopReason": "aborted"},
    ],
    "stopReason": "aborted",
    "errorMessage": "pi model-call budget exceeded (budget: 3, used: 4)",
    "turnModelCalls": 4,
    "budgetExceeded": True,
    "budgetError": "pi model-call budget exceeded (budget: 3, used: 4)",
}), flush=True)
"""
    sess = _make_session(turn_timeout_seconds=5.0, max_model_calls=3)
    sess._proc = await _spawn_fake_worker(script)
    try:
        outcome = await sess.send_turn("do loop", turn_index=0)
        assert outcome.termination_reason == "model_call_budget"
        assert "budget: 3" in (outcome.termination_error or "")
        assert len(outcome.model_calls) == 3
        assert outcome.response_text == "partial before cap"
    finally:
        await sess.close()


@pytest.mark.asyncio
async def test_watchdog_turn_timeout_graceful_and_hard_kill_are_scoreable() -> None:
    # Case A: worker receives abort and unwinds gracefully with partial messages.
    graceful_script = r"""
import json, sys
req = json.loads(sys.stdin.readline())
assert req["type"] == "turn"
print(json.dumps({"type": "model_call", "turnCalls": 1, "totalCalls": 1}), flush=True)
abort_msg = json.loads(sys.stdin.readline())
assert abort_msg["type"] == "abort"
assert abort_msg["reason"] == "turn_timeout"
print(json.dumps({
    "type": "turn_result",
    "response": "partial before timeout",
    "messages": [
        {"role": "assistant", "content": [{"type": "text", "text": "working"}], "usage": {"input": 5, "output": 3}, "stopReason": "aborted"}
    ],
    "stopReason": "aborted",
    "errorMessage": "Request was aborted",
    "turnModelCalls": 1,
    "aborted": True,
    "abortReason": "turn_timeout",
}), flush=True)
"""
    sess = _make_session(turn_timeout_seconds=0.12, abort_grace_seconds=1.0)
    sess._proc = await _spawn_fake_worker(graceful_script)
    try:
        outcome = await sess.send_turn("hang politely", turn_index=0)
        assert outcome.termination_reason == "turn_timeout"
        assert len(outcome.model_calls) == 1
    finally:
        await sess.close()

    # Case B: worker completely ignores abort -> hard kill, still scored turn_timeout (NEVER RetryableCaseError).
    hung_script = r"""
import json, sys, time
req = json.loads(sys.stdin.readline())
assert req["type"] == "turn"
time.sleep(30)
"""
    sess2 = _make_session(turn_timeout_seconds=0.12, abort_grace_seconds=0.12)
    sess2._proc = await _spawn_fake_worker(hung_script)
    try:
        outcome2 = await sess2.send_turn("hang hard", turn_index=0)
        assert outcome2.termination_reason == "turn_timeout"
        assert "timeout" in (outcome2.termination_error or "").lower()
    finally:
        await sess2.close()


# ---------------------------------------------------------------------------
# 3. Real Node.js runner load, model context alignment, and multi-provider routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_spec", "expected_api", "expected_base_url", "expected_ctx", "expected_max_tokens"),
    [
        ("openai:gpt-6-luna", "openai-responses", "https://api.openai.com/v1", 1_050_000, 128_000),
        ("openai:gpt-6.2-astra", "openai-responses", "https://api.openai.com/v1", 1_050_000, 128_000),
        ("anthropic:claude-opus-4-7", "anthropic-messages", "https://api.anthropic.com", 1_000_000, 128_000),
        (
            "google:gemini-3.1-pro-preview",
            "google-generative-ai",
            "https://generativelanguage.googleapis.com/v1beta",
            1_048_576,
            65_536,
        ),
        (
            "google:gemini-4-argon",
            "google-generative-ai",
            "https://generativelanguage.googleapis.com/v1beta",
            1_048_576,
            65_536,
        ),
        (
            "openrouter:anthropic/claude-opus-4.5",
            "openai-completions",
            "https://openrouter.ai/api/v1",
            200_000,
            64_000,
        ),
    ],
)
async def test_live_node_runner_model_alignment_and_provider_routing(
    model_spec: str,
    expected_api: str,
    expected_base_url: str,
    expected_ctx: int,
    expected_max_tokens: int,
) -> None:
    sess = _make_session(model_spec=model_spec)
    await sess.start(wait_for_mcp=False)
    try:
        info = sess.resolved_model_info
        assert info["api"] == expected_api
        assert info["baseUrl"] == expected_base_url
        assert info["contextWindow"] == expected_ctx
        assert info["maxTokens"] == expected_max_tokens
    finally:
        await sess.close()


@pytest.mark.asyncio
async def test_live_node_runner_enforces_mid_turn_call_cap_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real Pi AgentSession against a local mock OpenAI Responses SSE server."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    mode = {"behavior": "tool_loop", "requests": 0}
    stop_event = threading.Event()

    def _sse(event: str, payload: dict[str, Any]) -> bytes:
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            mode["requests"] += 1
            req_num = mode["requests"]
            if mode["behavior"] == "hang":
                stop_event.wait(10.0)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            # Return a function_call item so Pi loops and tries another LLM turn.
            call_id = f"call_{req_num}"
            item_id = f"fc_{req_num}"
            fc_item = {
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": "nonexistent_tool",
                "arguments": "{}",
                "status": "completed",
            }
            events = [
                ("response.output_item.added", {"type": "response.output_item.added", "item": {**fc_item, "arguments": ""}}),
                ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "delta": "{}"}),
                ("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "arguments": "{}"}),
                ("response.output_item.done", {"type": "response.output_item.done", "item": fc_item}),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "id": f"resp_{req_num}",
                            "status": "completed",
                            "usage": {
                                "input_tokens": 50,
                                "output_tokens": 10,
                                "total_tokens": 60,
                                "input_tokens_details": {"cached_tokens": 0},
                            },
                        },
                    },
                ),
            ]
            for ev_name, payload in events:
                self.wfile.write(_sse(ev_name, payload))
                self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    try:
        # 1) Live mid-turn model-call cap: max_model_calls=2 aborts BEFORE a 3rd HTTP request.
        sess = _make_session(
            model_spec="openai:gpt-6-luna",
            turn_timeout_seconds=15.0,
            max_model_calls=2,
            abort_grace_seconds=5.0,
            watchdog_poll_interval_seconds=0.05,
        )
        await sess.start(wait_for_mcp=False)
        try:
            outcome = await sess.send_turn("trigger tool loop", turn_index=0)
            assert outcome.termination_reason == "model_call_budget"
            assert mode["requests"] == 2
            assert len(outcome.model_calls) == 2
        finally:
            await sess.close()

        # 2) Live turn timeout with out-of-band abort -> scored turn_timeout (NOT RetryableCaseError).
        mode["behavior"] = "hang"
        mode["requests"] = 0
        sess2 = _make_session(
            model_spec="openai:gpt-6-luna",
            turn_timeout_seconds=1.5,
            max_model_calls=320,
            abort_grace_seconds=3.0,
            watchdog_poll_interval_seconds=0.05,
        )
        await sess2.start(wait_for_mcp=False)
        try:
            outcome2 = await sess2.send_turn("stall forever", turn_index=0)
            assert outcome2.termination_reason == "turn_timeout"
            assert mode["requests"] >= 1
        finally:
            await sess2.close()
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 4. SetupRuntime.config cross-process forwarding to real RolloutRuntime
# ---------------------------------------------------------------------------


def _sample_multiverse_row(*, sim_dt: str = "2026-02-09T04:23:00-06:00") -> MultiVerseRow:
    gcv = f"/// CURRENT DATETIME ///\n{sim_dt}\n"
    task_input = MultiVerseCaseInput(
        task_id="sample-001",
        setting="ST",
        query="List open invoices.",
        available_services=["billing"],
        setup_code="",
        global_context_variables=gcv,
    )
    expected = MultiVerseExpected(
        task_id="sample-001",
        setting="ST",
        query="List open invoices.",
        available_services=["billing"],
        setup_code="",
        global_context_variables=gcv,
    )
    return MultiVerseRow(
        task_id="sample-001",
        setting="ST",
        task_input=task_input,
        expected=expected,
    )


def test_integration_validates_with_custom_setup() -> None:
    validate_integration(beaker_integration.integration)
    assert beaker_integration.integration.run_setup is beaker_integration.PiMultiVerseSetup


@pytest.mark.asyncio
async def test_setup_forwards_config_defaults_extra_to_real_rollout_runtime_and_run_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end SetupRuntime -> Case.input (JSON) -> real RolloutRuntime -> run_case."""
    yaml_cfg = yaml.safe_load((BEAKER_DIR / "beaker.yaml").read_text(encoding="utf-8"))
    yaml_extra = dict(yaml_cfg["config_defaults"]["extra"])
    assert yaml_extra["agent_model"] == "openai:gpt-6-luna"
    assert yaml_extra["user_simulator_model"] == "google:gemini-3.6-flash"
    assert beaker_integration._load_beaker_yaml_extra() == yaml_extra

    run_extra = {
        **yaml_extra,
        "agent_model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
        "verifier_votes": 3,
    }

    dataset = PinnedDatasetInfo(
        name="multiverse-v1.1.0-full-pilot",
        revision="rev-test",
        split_row_counts={"train": 40, "test": 40},
    )
    setup_runtime = SetupRuntime(
        run_id="run-config-test",
        config=run_extra,
        dataset=dataset,
        _case_files_provider=lambda _cid: tmp_path,
    )
    row = _sample_multiverse_row(sim_dt="2026-02-09T04:23:00-06:00")
    setup = beaker_integration.PiMultiVerseSetup()
    base_cases = [c async for c in beaker_integration.MultiVerseSetup().load_cases(row, runtime=setup_runtime)]
    cases = [c async for c in setup.load_cases(row, runtime=setup_runtime)]
    assert len(cases) == 1
    case = cases[0]
    assert case.id == base_cases[0].id
    assert case.files == base_cases[0].files
    assert case.metadata == base_cases[0].metadata

    # Simulate controller -> remote Modal worker JSON serialization boundary.
    wire_case_input = json.loads(json.dumps(case.input))
    assert wire_case_input[beaker_integration._RUN_CONFIG_INPUT_KEY] == run_extra
    # Ensure MultiVerseCaseInput still validates cleanly even if passed directly.
    assert MultiVerseCaseInput.model_validate(wire_case_input).task_id == "sample-001"

    captured: list[dict[str, Any]] = []

    class _FakeServerHandle:
        def __init__(self, task: MultiVerseCaseInput, *, action_model: str) -> None:
            self.task = task
            self.action_model = action_model
            self.mcp_url = "http://127.0.0.1:9999/mcp"
            self.multiverse_root = None

        async def __aenter__(self) -> _FakeServerHandle:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

    class _FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def start(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def _fake_run_episode(**kwargs: Any) -> CaseResult:
        captured.append(
            {
                "task": kwargs["task"],
                "server_action_model": kwargs["server"].action_model,
                "session_kwargs": kwargs["session"].kwargs,
                "extra": dict(kwargs["extra"]),
            }
        )
        return CaseResult(
            output={
                "model": kwargs["session"].kwargs["model"].canonical,
                "verifier_votes": int(kwargs["extra"].get("verifier_votes", 1)),
            },
            output_kind="record",
            context={},
        )

    monkeypatch.setattr(
        beaker_integration,
        "build_multiverse_prompts",
        lambda task, *, model_name: (f"sys:{model_name}", task.query),
    )
    monkeypatch.setattr(beaker_integration, "MultiVerseServerHandle", _FakeServerHandle)
    monkeypatch.setattr(beaker_integration, "PiCandidateSession", _FakeSession)
    monkeypatch.setattr(beaker_integration, "run_multiverse_episode", _fake_run_episode)

    async with beaker_tracing.local_capture(tmp_path / "traces") as trace:
        # 1. Real RolloutRuntime with model=None (NO .config attribute!): must honor forwarded extra.
        real_runtime = RolloutRuntime(case_files_dir=tmp_path, trace=trace, model=None)
        assert not hasattr(real_runtime, "config")

        res1 = await beaker_integration.run_case(case_input=wire_case_input, runtime=real_runtime)
        assert res1.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 3,
        }
        # Confirm case_input was NOT mutated in-place (critical for RetryableCaseError retries).
        assert wire_case_input[beaker_integration._RUN_CONFIG_INPUT_KEY] == run_extra
        res_retry = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=real_runtime
        )
        assert res_retry.output == res1.output

        assert len(captured) == 2
        first = captured[0]
        assert first["server_action_model"] == "openrouter:deepseek/deepseek-v4.1-flash-1017"
        assert (
            first["session_kwargs"]["model"]
            == parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash-1017")
        )
        assert first["extra"] == run_extra

        # 2. Real RolloutRuntime with explicit runtime.model: must override extra["agent_model"]
        # while still forwarding user_simulator_model and verifier_votes.
        override_runtime = RolloutRuntime(
            case_files_dir=tmp_path,
            trace=trace,
            model="anthropic:claude-opus-5-5",
        )
        assert not hasattr(override_runtime, "config")
        res_override = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=override_runtime
        )
        assert res_override.output == {
            "model": "anthropic:claude-opus-5-5",
            "verifier_votes": 3,
        }
        third = captured[2]
        assert third["server_action_model"] == "anthropic:claude-opus-5-5"
        assert third["session_kwargs"]["model"] == parse_model_spec("anthropic:claude-opus-5-5")
        assert third["extra"]["user_simulator_model"] == "google:gemini-3.6-flash"
        assert third["extra"]["verifier_votes"] == 3

        # 3. Partial SetupRuntime.config override (e.g. --config '{"extra": {"verifier_votes": 5}}')
        # preserves agent_model and user_simulator_model from .beaker/beaker.yaml.
        partial_setup_runtime = SetupRuntime(
            run_id="run-partial-config",
            config={"verifier_votes": 5},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        partial_cases = [c async for c in setup.load_cases(row, runtime=partial_setup_runtime)]
        partial_wire_input = json.loads(json.dumps(partial_cases[0].input))
        res_partial = await beaker_integration.run_case(
            case_input=partial_wire_input, runtime=real_runtime
        )
        assert res_partial.output == {
            "model": "openai:gpt-6-luna",
            "verifier_votes": 5,
        }
        assert captured[3]["extra"]["user_simulator_model"] == "google:gemini-3.6-flash"

        # 4. Direct run_case with bare Case.input (no _beaker_run_config) and non-default beaker.yaml
        # override honors beaker.yaml when runtime.model is None.
        non_default_yaml_extra = {
            "agent_model": "google:gemini-4-argon",
            "user_simulator_model": "google:gemini-3.6-flash",
            "verifier_votes": 1,
        }
        monkeypatch.setattr(
            beaker_integration,
            "_load_beaker_yaml_extra",
            lambda: dict(non_default_yaml_extra),
        )
        bare_input = json.loads(json.dumps(base_cases[0].input))
        res_yaml_only = await beaker_integration.run_case(
            case_input=bare_input, runtime=real_runtime
        )
        assert res_yaml_only.output == {
            "model": "google:gemini-4-argon",
            "verifier_votes": 1,
        }

        # 5. Per-run SetupRuntime.config agent_model override beats beaker.yaml default.
        alt_setup_runtime = SetupRuntime(
            run_id="run-alt-extra-model",
            config={"agent_model": "anthropic:claude-opus-5-5"},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        alt_cases = [c async for c in setup.load_cases(row, runtime=alt_setup_runtime)]
        alt_wire_input = json.loads(json.dumps(alt_cases[0].input))
        res_alt = await beaker_integration.run_case(
            case_input=alt_wire_input, runtime=real_runtime
        )
        assert res_alt.output == {
            "model": "anthropic:claude-opus-5-5",
            "verifier_votes": 1,
        }

        # 6. Explicit agent_model=None in SetupRuntime.config clears non-default beaker.yaml
        # override and falls back to beaker_multiverse.models.DEFAULT_MODEL.
        cleared_setup_runtime = SetupRuntime(
            run_id="run-cleared-model",
            config={"agent_model": None},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        cleared_cases = [c async for c in setup.load_cases(row, runtime=cleared_setup_runtime)]
        cleared_wire_input = json.loads(json.dumps(cleared_cases[0].input))
        res_cleared = await beaker_integration.run_case(
            case_input=cleared_wire_input, runtime=real_runtime
        )
        assert res_cleared.output == {
            "model": parse_model_spec(DEFAULT_MODEL).canonical,
            "verifier_votes": 1,
        }

        # 7. Prove SetupRuntime.config forwarding works purely via Case.input even when
        # .beaker/beaker.yaml is absent inside a remote worker sandbox.
        monkeypatch.setattr(beaker_integration, "_load_beaker_yaml_extra", lambda: {})
        res_no_yaml = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=real_runtime
        )
        assert res_no_yaml.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 3,
        }
        assert captured[-1]["extra"] == run_extra
