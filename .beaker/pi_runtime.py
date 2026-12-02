"""Candidate Pi Node.js runtime setup (pinned Node 24, flocked npm ci & model catalog)."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import signal
import urllib.request
from pathlib import Path

import nodejs_wheel

NODE_ROOT = Path(nodejs_wheel.__file__).parent
NODE = NODE_ROOT / "bin/node"
NPM = NODE_ROOT / "lib/node_modules/npm/bin/npm-cli.js"


def log_tail(path: Path, max_bytes: int = 4000) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return data.decode("utf-8", errors="replace").strip()


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=5.0)
    except TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except TimeoutError:
            pass


async def _setup_command(
    command: list[str], *, root: Path, env: dict[str, str], log: Path, timeout_seconds: int = 600
) -> None:
    with log.open("wb") as output:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=root,
            env=env,
            stdout=output,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
        except TimeoutError as error:
            await stop_process(process)
            raise RuntimeError(
                f"Pi setup exceeded {timeout_seconds}s ({log.name}): {log_tail(log)}"
            ) from error
        except BaseException:
            await stop_process(process)
            raise
    if process.returncode != 0:
        raise RuntimeError(f"Pi setup failed ({log.name}, exit {process.returncode}): {log_tail(log)}")


async def prepare_pi_checkout(root: Path, *, run_dir: Path, env: dict[str, str]) -> None:
    """Install node_modules and hydrate Pi's pinned model catalog once per candidate tree."""
    setup_env = {
        k: v
        for k, v in env.items()
        if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY")
    }
    lock_file_path = root / "package-lock.json"
    with lock_file_path.open("rb") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)

        if not (root / "node_modules/.package-lock.json").is_file():
            await _setup_command(
                [str(NODE), str(NPM), "ci", "--ignore-scripts", "--no-audit", "--no-fund", "--include=dev"],
                root=root,
                env=setup_env,
                log=run_dir / "npm-install.log",
            )

        catalog_manifest = root / "packages/ai/src/providers/data/.manifest.json"
        catalog_pin = root / "nix/model-catalog.json"
        if not catalog_manifest.is_file() and catalog_pin.is_file():
            revision = json.loads(catalog_pin.read_text(encoding="utf-8"))["revision"]
            if not isinstance(revision, str) or not re.fullmatch(r"sha256-[0-9a-f]{64}", revision):
                raise ValueError("Invalid pinned Pi model catalog revision")

            def _download() -> bytes:
                url = f"https://pi.dev/api/models/revisions/{revision}?types=chat,image,classifier"
                with urllib.request.urlopen(url, timeout=120) as resp:
                    content = resp.read()
                if "sha256-" + hashlib.sha256(content).hexdigest() != revision:
                    raise ValueError("Pi model catalog content hash mismatch")
                return content

            catalog = run_dir / "models.all.json"
            catalog.write_bytes(await asyncio.to_thread(_download))
            await _setup_command(
                [str(NODE), str(root / "packages/ai/scripts/hydrate-model-catalog.ts"), str(catalog)],
                root=root,
                env=setup_env,
                log=run_dir / "model-catalog.log",
            )
