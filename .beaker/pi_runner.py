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
from beaker_multiverse.models import ModelSelection
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

from pi_runtime import NODE, log_tail, prepare_pi_checkout, stop_process

_TRANSIENT_MARKERS = ("429", "rate limit", "timeout", "timed out", "502", "503", "504", "overloaded", "econnreset")
_SCOREABLE_MARKERS = ("context", "too long", "token limit", "content_filter", "policy")
_SUBPROCESS_STREAM_LIMIT = 1024 * 1024  # 1 MiB chunk buffer; _readline_unbounded removes any line-length cap.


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
        thinking_level: str = "high",
        turn_timeout_seconds: float = 900.0,
    ) -> None:
        self.candidate_root = candidate_root
        self.mcp_url = mcp_url
        self.system_prompt = system_prompt
        self.model = model
        self.thinking_level = thinking_level
        self.turn_timeout_seconds = turn_timeout_seconds
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_path: Path | None = None
        self._stderr_fh: Any = None

    async def start(self) -> None:
        entry_dir = self.candidate_root / "packages/coding-agent/src/experimental"
        cli_path = entry_dir / "multiverse-runner-cli.ts"
        resolver_path = entry_dir / "source-resolver.ts"
        if not cli_path.is_file() or not resolver_path.is_file():
            raise RuntimeError(f"Pi MultiVerse runner seam missing under {entry_dir}")

        self._temp_dir = tempfile.TemporaryDirectory(prefix="pi-mv-case-")
        run_dir = Path(self._temp_dir.name)
        workspace = run_dir / "workspace"
        workspace.mkdir()
        agent_dir = run_dir / "home/.pi/agent"
        agent_dir.mkdir(parents=True)

        (agent_dir / "settings.json").write_text(
            json.dumps({"defaultThinkingLevel": self.thinking_level}),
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
                            "timeout": 240,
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
        env["PATH"] = os.pathsep.join((str(NODE.parent), str(Path(sys.executable).parent), env.get("PATH", os.defpath)))
        env["HOME"] = str(run_dir / "home")
        env["PI_CODING_AGENT_DIR"] = str(agent_dir)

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
        reply = await self._rpc(
            {
                "type": "init",
                "cwd": str(workspace),
                "provider": self.model.provider,
                "model": self.model.model_id,
                "appendSystemPrompt": self.system_prompt,
                "disableLocalTools": True,
            },
            timeout=120.0,
        )
        if reply.get("type") != "ready":
            raise RuntimeError(
                f"Pi worker failed to initialize: {reply.get('error')} "
                f"{log_tail(self._stderr_path) if self._stderr_path else ''}"
            )

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        del turn_index
        reply = await self._rpc({"type": "turn", "prompt": user_message}, timeout=self.turn_timeout_seconds)
        if reply.get("type") == "turn_error":
            err = f"{reply.get('errorType', 'Error')}: {reply.get('error', '')}"
            low = err.lower()
            if any(m in low for m in _SCOREABLE_MARKERS):
                return TurnOutcome(
                    response_text="",
                    model_calls=[],
                    termination_reason="context_window",
                    termination_error=err[:1000],
                )
            if any(m in low for m in _TRANSIENT_MARKERS):
                raise RetryableCaseError(f"Pi transient provider failure: {err[:800]}")
            raise RuntimeError(f"Pi turn failed: {err[:1200]}")

        messages = reply.get("messages") or []
        model_calls = _extract_pi_model_calls(
            messages,
            default_provider=self.model.provider,
            default_model=self.model.model_id,
        )
        stop_reason = str(reply.get("stopReason") or "stop")
        err_msg = reply.get("errorMessage")
        term_reason = "completed"
        if stop_reason != "stop" and err_msg:
            low = str(err_msg).lower()
            if any(m in low for m in _TRANSIENT_MARKERS):
                raise RetryableCaseError(f"Pi transient provider failure: {str(err_msg)[:800]}")
            term_reason = "context_window" if any(m in low for m in _SCOREABLE_MARKERS) else stop_reason

        return TurnOutcome(
            response_text=str(reply.get("response") or ""),
            model_calls=model_calls,
            termination_reason=term_reason,
            termination_error=str(err_msg) if err_msg else None,
        )

    async def _rpc(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()
        try:
            line = await asyncio.wait_for(_readline_unbounded(self._proc.stdout), timeout=timeout)
        except TimeoutError as exc:
            await self.close()
            raise RetryableCaseError(f"Pi turn exceeded {timeout:.0f}s timeout") from exc
        if not line:
            tail = log_tail(self._stderr_path) if self._stderr_path else ""
            raise RuntimeError(f"Pi worker closed stdout unexpectedly: {tail}")
        return json.loads(line.decode("utf-8"))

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
