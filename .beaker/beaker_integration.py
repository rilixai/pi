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

from pathlib import Path

from beaker import CaseResult, Integration, JsonValue, RolloutRuntime, repository

from beaker_multiverse import (
    MultiVerseCaseInput,
    MultiVerseServerHandle,
    MultiVerseSetup,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from pi_runner import PiCandidateSession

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


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    task = MultiVerseCaseInput.model_validate(case_input)
    extra = getattr(runtime, "config", None) or {}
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
    run_setup=MultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
