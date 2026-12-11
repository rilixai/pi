"""Optimize Pi's source harness against MultiVerse v1.1.0 on Beaker.

Generalization and anti-hardcoding invariants (enforced for all optimization proposals):
- All candidate edits MUST be general-purpose improvements to Pi's agent loop, system
  prompts, tool orchestration, context management/compaction, or MCP client handling.
- NEVER hardcode MultiVerse benchmark specifics: no mock service or tool name literals
  (such as `shopster_*`, `gridwell_*`, `zira_*`, `kronos_*`, `cloudburst_*`, etc.), no
  task IDs, no domain-specific branching, and no benchmark constants/answers.
- NEVER modify or bypass evaluation-seam files (`.beaker/*`, `packages/coding-agent/src/experimental/*`),
  tool-disabling boundaries (`noTools: "builtin"`), model/thinking selection, or the
  320 model-call / 900s turn limits.
- See `.beaker/OPTIMIZATION_INSTRUCTIONS.md` for full optimization guardrails to pass via
  `--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` (or Beaker UI Experiment instructions).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

from beaker import Case, CaseResult, Integration, JsonValue, RolloutRuntime, SetupRuntime, repository

from beaker_multiverse import (
    MultiVerseCaseInput,
    MultiVerseRow,
    MultiVerseServerHandle,
    MultiVerseSetup,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from pi_runner import PiCandidateSession

_RUN_CONFIG_INPUT_KEY = "_beaker_run_config"

# Explicit allowlist excluding `packages/coding-agent/src/experimental` so zero
# evaluation-seam or source-resolver files appear inside mutable targets.
PI_MUTABLE_TARGETS: tuple[str, ...] = (
    "packages/coding-agent/src/bun",
    "packages/coding-agent/src/cli",
    "packages/coding-agent/src/cli.ts",
    "packages/coding-agent/src/config.ts",
    "packages/coding-agent/src/core",
    "packages/coding-agent/src/extensions",
    "packages/coding-agent/src/index.ts",
    "packages/coding-agent/src/main.ts",
    "packages/coding-agent/src/migrations.ts",
    "packages/coding-agent/src/modes",
    "packages/coding-agent/src/package-manager-cli.ts",
    "packages/coding-agent/src/rpc-entry.ts",
    "packages/coding-agent/src/utils",
    "packages/agent/src",
    "packages/ai/src",
    "packages/mcp/src",
)


def _load_beaker_yaml_extra() -> dict[str, Any]:
    """Read ``config_defaults.extra`` from ``.beaker/beaker.yaml`` for direct ``run_case`` callers."""
    yaml_path = Path(__file__).resolve().parent / "beaker.yaml"
    if not yaml_path.is_file():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(loaded, Mapping):
        return {}
    defaults = loaded.get("config_defaults")
    if not isinstance(defaults, Mapping):
        return {}
    extra = defaults.get("extra")
    return dict(extra) if isinstance(extra, Mapping) else {}


def _unpack_case_input_and_extra(
    case_input: JsonValue,
    runtime: RolloutRuntime,
) -> tuple[JsonValue, dict[str, Any]]:
    """Extract forwarded ``SetupRuntime.config`` from ``case_input`` without mutating it.

    Layers ``.beaker/beaker.yaml`` ``config_defaults.extra`` underneath ``SetupRuntime.config``
    so partial per-run ``--config '{"extra": ...}'`` overrides (e.g. ``verifier_votes``) do not
    accidentally wipe out ``agent_model`` or ``user_simulator_model``, while explicit keys in
    ``SetupRuntime.config`` (including ``None``) still win.
    """
    merged_extra = _load_beaker_yaml_extra()
    clean_input: JsonValue = case_input
    if isinstance(case_input, Mapping):
        copied = dict(case_input)
        if _RUN_CONFIG_INPUT_KEY in copied:
            raw_extra = copied.pop(_RUN_CONFIG_INPUT_KEY)
            clean_input = copied
            if isinstance(raw_extra, Mapping):
                merged_extra.update(raw_extra)
            return clean_input, merged_extra
    runtime_config = getattr(runtime, "config", None)
    if isinstance(runtime_config, Mapping) and runtime_config:
        merged_extra.update(runtime_config)
    return clean_input, merged_extra


class PiMultiVerseSetup(MultiVerseSetup):
    """Forward ``SetupRuntime.config`` (``config_defaults.extra``) into ``Case.input``.

    In ``beaker-sdk==0.6.8``, ``SetupRuntime.config`` is only available during controller
    setup (``prepare_run`` / ``load_cases``), whereas ``run_case`` runs in an isolated
    remote rollout worker receiving only ``Case.input`` and ``RolloutRuntime`` (which has
    no ``.config`` attribute). Embedding ``dict(runtime.config)`` under
    ``_RUN_CONFIG_INPUT_KEY`` carries ``agent_model``, ``user_simulator_model``, and
    ``verifier_votes`` reliably across the worker boundary.
    """

    async def load_cases(
        self, row: MultiVerseRow, *, runtime: SetupRuntime
    ) -> AsyncIterator[Case]:
        async for case in super().load_cases(row, runtime=runtime):
            if isinstance(case.input, Mapping):
                payload: dict[str, JsonValue] = dict(case.input)
                payload[_RUN_CONFIG_INPUT_KEY] = dict(runtime.config)
                yield Case(
                    id=case.id,
                    input=payload,
                    expected=case.expected,
                    files=case.files,
                    metadata=dict(case.metadata),
                )
            else:
                yield case


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    raw_input, extra = _unpack_case_input_and_extra(case_input, runtime)
    task = MultiVerseCaseInput.model_validate(raw_input)
    model = resolve_rollout_model(runtime.model, extra=extra)
    system_prompt, _ = build_multiverse_prompts(task, model_name=model.model_id)

    candidate_root = Path.cwd()
    async with MultiVerseServerHandle(task, action_model=model.canonical) as server:
        session = PiCandidateSession(
            candidate_root=candidate_root,
            mcp_url=server.mcp_url,
            system_prompt=system_prompt,
            model=model,
            multiverse_root=server.multiverse_root,
        )
        await session.start()
        try:
            return await run_multiverse_episode(
                task=task,
                server=server,
                session=session,
                runtime=runtime,
                harness_name="pi",
                extra=extra,
            )
        finally:
            await session.close()


integration = Integration(
    targets=repository(PI_MUTABLE_TARGETS),
    run_setup=PiMultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
