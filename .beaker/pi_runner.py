"""Async HarnessSession driving the candidate Pi TypeScript checkout over MCP."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.errors import (
    LLM_CALL_TIMEOUT_SECONDS,
    MAX_MODEL_CALLS_ALLOWED,
    TOOL_CALL_TIMEOUT_SECONDS,
    TURN_TIMEOUT_SECONDS,
    AsyncModelCallWatchdog,
    classify_harness_error,
    scoreable_termination_reason,
)
from beaker_multiverse.models import (
    ModelSelection,
    provider_base_url,
    resolve_model_capabilities,
)
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

from pi_runtime import NODE, log_tail, prepare_pi_checkout, stop_process

_SUBPROCESS_STREAM_LIMIT = 1024 * 1024  # 1 MiB chunk buffer; _readline_unbounded removes any line-length cap.
_BEAKER_DIR = Path(__file__).resolve().parent
_NODE_TRANSIENT_TRANSPORT_MARKERS = (
    "connection error",
    "fetch failed",
    "premature close",
    "other side closed",
    "und_err_socket",
)


def _classify_pi_error(error_text: str) -> str:
    """Classify Pi/Node errors using shared MultiVerse rules plus Node fetch/SDK transport errors."""
    bucket = classify_harness_error(error_text)
    if bucket == "fatal":
        low = (error_text or "").lower()
        if any(marker in low for marker in _NODE_TRANSIENT_TRANSPORT_MARKERS):
            return "transient_infra"
    return bucket


def _ensure_loopback_no_proxy(env: dict[str, str]) -> None:
    """Ensure local MultiVerse MCP/loopback traffic never routes through HTTP(S)_PROXY."""
    if not any(env.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")):
        return
    existing = [
        item.strip()
        for item in (env.get("NO_PROXY") or env.get("no_proxy") or "").split(",")
        if item.strip()
    ]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing:
            existing.append(host)
    joined = ",".join(existing)
    env["NO_PROXY"] = joined
    env["no_proxy"] = joined


async def _readline_unbounded(stream: asyncio.StreamReader) -> bytes:
    """Read one newline-delimited line from an asyncio StreamReader with no line-length limit."""
    chunks: list[bytes] = []
    while True:
        try:
            chunk = await stream.readuntil(b"\n")
        except asyncio.IncompleteReadError as exc:
            chunks.append(exc.partial)
            return b"".join(chunks)
        except asyncio.LimitOverrunError as exc:
            chunks.append(await stream.readexactly(exc.consumed))
        else:
            chunks.append(chunk)
            return b"".join(chunks)


def _resolve_eval_seam_paths(candidate_root: Path) -> tuple[Path, Path]:
    """Locate immutable `.beaker/` runner entry point and source-resolver preload."""
    for base in (candidate_root / ".beaker", _BEAKER_DIR):
        cli_path = base / "multiverse-runner-cli.ts"
        resolver_path = base / "source-resolver.ts"
        if cli_path.is_file() and resolver_path.is_file():
            return cli_path, resolver_path
    raise RuntimeError(
        f"Pi MultiVerse runner seam missing under {candidate_root / '.beaker'} and {_BEAKER_DIR}"
    )


def _build_model_capabilities_payload(
    model: ModelSelection,
    multiverse_root: Path | None = None,
) -> dict[str, Any]:
    """Translate shared MultiVerse capabilities into Pi runner init hints."""
    caps = resolve_model_capabilities(model, multiverse_root)
    return {
        "contextWindow": caps.context_window,
        "maxTokens": caps.max_output_tokens,
        "supportsSampling": caps.supports_sampling,
        "supportsThinking": caps.supports_thinking,
        "thinkingEfforts": list(caps.thinking_efforts),
        "adaptiveThinking": caps.adaptive_thinking,
    }


def _extract_pi_model_calls(
    messages: list[dict[str, Any]],
    *,
    default_provider: str,
    default_model: str,
) -> list[NormalizedModelCall]:
    results_by_id = {
        str(m.get("toolCallId")): m
        for m in messages
        if isinstance(m, dict) and m.get("role") == "toolResult" and m.get("toolCallId")
    }
    calls: list[NormalizedModelCall] = []
    pending_inputs: list[dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role != "assistant":
            if role == "toolResult":
                pending_inputs.append(
                    {
                        "role": "toolResult",
                        "toolCallId": msg.get("toolCallId"),
                        "toolName": msg.get("toolName"),
                    }
                )
            else:
                pending_inputs.append({"role": str(role or "user"), "content": msg.get("content")})
            continue

        usage = msg.get("usage") or {}
        cache_read = int(usage.get("cacheRead", 0) or 0)
        cache_write = int(usage.get("cacheWrite", 0) or 0)
        in_tokens = int(usage.get("input", 0) or 0) + cache_read + cache_write
        out_tokens = int(usage.get("output", 0) or 0)

        tools: list[NormalizedToolCall] = []
        for block in msg.get("content") or []:
            if not isinstance(block, dict) or block.get("type") != "toolCall":
                continue
            call_id = str(block.get("id") or "")
            res_msg = results_by_id.get(call_id)
            tools.append(
                NormalizedToolCall(
                    name=str(block.get("name") or "tool"),
                    arguments=block.get("arguments"),
                    call_id=call_id or None,
                    output=res_msg.get("content") if res_msg else None,
                    is_error=bool(res_msg.get("isError", False)) if res_msg else False,
                )
            )

        calls.append(
            NormalizedModelCall(
                provider=str(msg.get("provider") or default_provider),
                model=str(msg.get("model") or default_model),
                input_messages=pending_inputs,
                output_message={
                    "role": "assistant",
                    "content": msg.get("content"),
                    **{k: msg[k] for k in ("stopReason", "errorMessage") if msg.get(k) is not None},
                },
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                cached_input_tokens=cache_read,
                cache_write_input_tokens=cache_write,
                duration_ms=msg.get("durationMs"),
                tool_calls=tools,
            )
        )
        pending_inputs = []

    return calls


class PiCandidateSession:
    """Persistent per-case Pi Node.js subprocess connected to MultiVerse HTTP MCP."""

    def __init__(
        self,
        *,
        candidate_root: Path,
        mcp_url: str,
        system_prompt: str,
        model: ModelSelection,
        multiverse_root: Path | None = None,
        thinking_level: str = "high",
        turn_timeout_seconds: float = TURN_TIMEOUT_SECONDS,
        max_model_calls: int = MAX_MODEL_CALLS_ALLOWED,
        abort_grace_seconds: float = 15.0,
        watchdog_poll_interval_seconds: float = 0.5,
    ) -> None:
        self.candidate_root = candidate_root
        self.mcp_url = mcp_url
        self.system_prompt = system_prompt
        self.model = model
        self.multiverse_root = multiverse_root
        self.thinking_level = thinking_level
        self.turn_timeout_seconds = turn_timeout_seconds
        self.remaining_model_calls: int = max(1, int(max_model_calls))
        self.abort_grace_seconds = abort_grace_seconds
        self.watchdog_poll_interval_seconds = watchdog_poll_interval_seconds
        self.resolved_model_info: dict[str, Any] = {}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_path: Path | None = None
        self._stderr_fh: Any = None

    async def start(self, *, wait_for_mcp: bool = True) -> None:
        cli_path, resolver_path = _resolve_eval_seam_paths(self.candidate_root)

        self._temp_dir = tempfile.TemporaryDirectory(prefix="pi-mv-case-")
        run_dir = Path(self._temp_dir.name)
        workspace = run_dir / "workspace"
        workspace.mkdir()
        agent_dir = run_dir / "home/.pi/agent"
        agent_dir.mkdir(parents=True)

        llm_timeout_ms = int(LLM_CALL_TIMEOUT_SECONDS * 1000)
        (agent_dir / "settings.json").write_text(
            json.dumps(
                {
                    "defaultThinkingLevel": self.thinking_level,
                    "cacheWarming": "off",
                    "httpIdleTimeoutMs": llm_timeout_ms,
                    "retry": {
                        "provider": {
                            "timeoutMs": llm_timeout_ms,
                        }
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        # Wire MultiVerse's per-case HTTP MCP server directly into Pi's built-in MCP extension.
        (agent_dir / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "multiverse": {
                            "type": "http",
                            "url": self.mcp_url,
                            "exposure": "direct",
                            "timeout": TOOL_CALL_TIMEOUT_SECONDS,
                        }
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        allowed = {
            "PATH",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENROUTER_API_KEY",
            "OPENAI_BASE_URL",
            "ANTHROPIC_BASE_URL",
            "GEMINI_BASE_URL",
            "GOOGLE_GEMINI_BASE_URL",
            "OPENROUTER_BASE_URL",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "no_proxy",
            "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS",
        }
        env = {k: v for k, v in os.environ.items() if k in allowed}
        _ensure_loopback_no_proxy(env)
        env["PATH"] = os.pathsep.join((str(NODE.parent), str(Path(sys.executable).parent), env.get("PATH", os.defpath)))
        env["HOME"] = str(run_dir / "home")
        env["PI_CODING_AGENT_DIR"] = str(agent_dir)
        env["PI_CANDIDATE_ROOT"] = str(self.candidate_root.resolve())

        await prepare_pi_checkout(self.candidate_root, run_dir=run_dir, env=env)

        self._stderr_path = run_dir / "pi.stderr.log"
        self._stderr_fh = self._stderr_path.open("wb")
        self._proc = await asyncio.create_subprocess_exec(
            str(NODE),
            "--import",
            str(resolver_path),
            str(cli_path),
            cwd=str(workspace),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._stderr_fh,
            limit=_SUBPROCESS_STREAM_LIMIT,
            start_new_session=True,
        )
        base_url = provider_base_url(self.model.provider, env=env)
        init_payload: dict[str, Any] = {
            "type": "init",
            "cwd": str(workspace),
            "provider": self.model.provider,
            "model": self.model.model_id,
            "appendSystemPrompt": self.system_prompt,
            "disableLocalTools": True,
            "waitForMcp": wait_for_mcp,
            "modelCapabilities": _build_model_capabilities_payload(
                self.model,
                self.multiverse_root,
            ),
        }
        if base_url:
            init_payload["baseUrl"] = base_url

        reply = await self._rpc_init(init_payload, timeout=120.0)
        if reply.get("type") != "ready":
            raise RuntimeError(
                f"Pi worker failed to initialize: {reply.get('error')} "
                f"{log_tail(self._stderr_path) if self._stderr_path else ''}"
            )
        self.resolved_model_info = {
            "provider": reply.get("provider"),
            "model": reply.get("model"),
            "api": reply.get("api"),
            "baseUrl": reply.get("baseUrl"),
            "contextWindow": reply.get("contextWindow"),
            "maxTokens": reply.get("maxTokens"),
        }

    async def _write_json(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

    async def _send_abort(self, reason: str) -> None:
        if self._proc is None or self._proc.returncode is not None or self._proc.stdin is None:
            return
        try:
            await self._write_json({"type": "abort", "reason": reason})
        except Exception:  # noqa: BLE001
            pass

    async def _rpc_init(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        await self._write_json(payload)
        try:
            line = await asyncio.wait_for(_readline_unbounded(self._proc.stdout), timeout=timeout)
        except TimeoutError as exc:
            await self.close()
            raise RetryableCaseError(f"Pi worker initialization exceeded {timeout:.0f}s timeout") from exc
        if not line:
            tail = log_tail(self._stderr_path) if self._stderr_path else ""
            raise RuntimeError(f"Pi worker closed stdout during init: {tail}")
        return json.loads(line.decode("utf-8"))

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        del turn_index
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        remaining = max(1, int(self.remaining_model_calls))
        observed_calls = 0
        abort_event = asyncio.Event()

        async def _read_until_turn_reply() -> dict[str, Any]:
            nonlocal observed_calls
            assert self._proc is not None and self._proc.stdout is not None
            while True:
                line = await _readline_unbounded(self._proc.stdout)
                if not line:
                    tail = log_tail(self._stderr_path) if self._stderr_path else ""
                    raise EOFError(f"Pi worker closed stdout unexpectedly: {tail}")
                msg = json.loads(line.decode("utf-8"))
                msg_type = msg.get("type")
                if msg_type == "model_call":
                    turn_calls = msg.get("turnCalls")
                    if isinstance(turn_calls, int) and turn_calls > observed_calls:
                        observed_calls = turn_calls
                    continue
                return msg

        await self._write_json(
            {
                "type": "turn",
                "prompt": user_message,
                "maxModelCalls": remaining,
            }
        )

        reply: dict[str, Any] | None = None
        eof_error: EOFError | None = None
        hard_timed_out = False

        async def _abort_active_turn() -> None:
            reason = watchdog.tripped_reason or "aborted"
            abort_event.set()
            await self._send_abort(reason)

        async with AsyncModelCallWatchdog(
            label="pi",
            poll_calls=lambda: observed_calls,
            abort=_abort_active_turn,
            max_model_calls=remaining,
            turn_timeout_seconds=self.turn_timeout_seconds,
            poll_interval_seconds=self.watchdog_poll_interval_seconds,
        ) as watchdog:
            read_task = asyncio.create_task(_read_until_turn_reply())
            abort_wait_task = asyncio.create_task(abort_event.wait())
            try:
                done, _ = await asyncio.wait(
                    {read_task, abort_wait_task},
                    timeout=self.turn_timeout_seconds + self.abort_grace_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if read_task in done:
                    try:
                        reply = read_task.result()
                    except EOFError as exc:
                        eof_error = exc
                elif abort_wait_task in done:
                    # Watchdog requested graceful abort; allow brief grace period to collect partial messages.
                    try:
                        reply = await asyncio.wait_for(read_task, timeout=self.abort_grace_seconds)
                    except TimeoutError:
                        hard_timed_out = True
                    except EOFError as exc:
                        eof_error = exc
                else:
                    hard_timed_out = True
            finally:
                for task in (read_task, abort_wait_task):
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except BaseException:  # noqa: BLE001
                            pass

        # Watchdog trip (320-call cap or 900s turn timeout) always yields a scored failure (0),
        # never a RetryableCaseError, even if the subprocess had to be terminated.
        if hard_timed_out:
            await self.close()
            if watchdog.tripped_reason == "model_call_budget":
                return TurnOutcome.budget_exceeded(
                    watchdog.tripped_error
                    or f"pi model-call budget exceeded (budget: {remaining}, used: {observed_calls})"
                )
            return TurnOutcome.timeout(
                watchdog.tripped_error or f"pi turn exceeded {self.turn_timeout_seconds:.0f}s timeout"
            )

        if eof_error is not None:
            if watchdog.tripped_reason == "model_call_budget":
                return TurnOutcome.budget_exceeded(
                    watchdog.tripped_error
                    or f"pi model-call budget exceeded (budget: {remaining}, used: {observed_calls})"
                )
            if watchdog.tripped_reason == "turn_timeout":
                return TurnOutcome.timeout(
                    watchdog.tripped_error or f"pi turn exceeded {self.turn_timeout_seconds:.0f}s timeout"
                )
            raise RuntimeError(str(eof_error)) from eof_error

        assert reply is not None
        return self._classify_turn_reply(
            reply,
            remaining=remaining,
            observed_calls=observed_calls,
            watchdog_reason=watchdog.tripped_reason,
            watchdog_error=watchdog.tripped_error,
        )

    def _classify_turn_reply(
        self,
        reply: dict[str, Any],
        *,
        remaining: int,
        observed_calls: int,
        watchdog_reason: str | None,
        watchdog_error: str | None,
    ) -> TurnOutcome:
        messages = reply.get("messages") or []
        model_calls = _extract_pi_model_calls(
            messages,
            default_provider=self.model.provider,
            default_model=self.model.model_id,
        )
        response_text = str(reply.get("response") or "")
        reported_calls = reply.get("turnModelCalls")
        effective_calls = max(
            len(model_calls),
            observed_calls,
            int(reported_calls) if isinstance(reported_calls, int) else 0,
        )

        # Priority 1: Watchdog or runner-enforced budget / turn deadline always produces scored 0.
        if watchdog_reason == "model_call_budget" or bool(reply.get("budgetExceeded")):
            err = (
                watchdog_error
                or str(reply.get("budgetError") or "")
                or f"pi model-call budget exceeded (budget: {remaining}, used: {effective_calls})"
            )
            outcome = TurnOutcome.budget_exceeded(err, model_calls=model_calls, response_text=response_text)
            outcome.extra_stats["turn_model_calls"] = effective_calls
            return outcome

        if watchdog_reason == "turn_timeout":
            err = watchdog_error or f"pi turn exceeded {self.turn_timeout_seconds:.0f}s timeout"
            outcome = TurnOutcome.timeout(err, model_calls=model_calls, response_text=response_text)
            outcome.extra_stats["turn_model_calls"] = effective_calls
            return outcome

        # Priority 2: Explicit turn_error / error reply from runner subprocess.
        if reply.get("type") in ("turn_error", "error"):
            err = f"{reply.get('errorType', 'Error')}: {reply.get('error', '')}".strip(": ")
            bucket = _classify_pi_error(err)
            if bucket == "scoreable_model":
                reason = scoreable_termination_reason(err) or "context_window"
                return TurnOutcome(
                    response_text=response_text,
                    model_calls=model_calls,
                    termination_reason=reason,
                    termination_error=err[:1000],
                    extra_stats={"turn_model_calls": effective_calls},
                )
            if bucket == "transient_infra":
                raise RetryableCaseError(f"Pi transient provider failure: {err[:800]}")
            raise RuntimeError(f"Pi turn failed: {err[:1200]}")

        # Priority 3: Post-turn budget check (catches compaction calls even if watchdog poll raced).
        if effective_calls > remaining:
            outcome = TurnOutcome.budget_exceeded(
                f"pi model-call budget exceeded (budget: {remaining}, used: {effective_calls})",
                model_calls=model_calls,
                response_text=response_text,
            )
            outcome.extra_stats["turn_model_calls"] = effective_calls
            return outcome

        # Priority 4: Inspect assistant stopReason / errorMessage using shared MultiVerse classifier.
        stop_reason = str(reply.get("stopReason") or "stop")
        err_msg = reply.get("errorMessage")
        term_reason = "completed"
        if stop_reason != "stop" and err_msg:
            err_str = str(err_msg)
            bucket = _classify_pi_error(err_str)
            if bucket == "scoreable_model":
                term_reason = scoreable_termination_reason(err_str) or "context_window"
            elif bucket == "transient_infra":
                raise RetryableCaseError(f"Pi transient provider failure: {err_str[:800]}")
            elif bucket == "setup_infra":
                raise RuntimeError(f"Pi provider setup error: {err_str[:1200]}")
            else:
                term_reason = stop_reason
        elif stop_reason == "length":
            term_reason = "output_limit"

        return TurnOutcome(
            response_text=response_text,
            model_calls=model_calls,
            termination_reason=term_reason,
            termination_error=str(err_msg)[:1000] if err_msg else None,
            extra_stats={"turn_model_calls": effective_calls},
        )

    async def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.returncode is None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(b'{"type":"close"}\n')
                        await self._proc.stdin.drain()
                        await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                    except Exception:  # noqa: BLE001
                        pass
                await stop_process(self._proc)
            finally:
                self._proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            finally:
                self._stderr_fh = None
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None
