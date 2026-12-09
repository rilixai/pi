# Pi MultiVerse Optimization Guardrails

Pass this file to every Beaker optimization run via `--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` (or paste into the Beaker Web UI **Experiment instructions** field).

## Objective

Improve Pi (`packages/coding-agent/src`, `packages/agent/src`, `packages/ai/src`, `packages/mcp/src`) as a **general-purpose** tool-using agent harness so that gains transfer cleanly to unseen tasks, unseen MCP tool servers, held-out splits, and different base models.

## Strictly Forbidden (Disqualifying Anti-Patterns)

1. **No MultiVerse-specific hardcoding or domain overfitting:**
   - NEVER reference MultiVerse mock service names, tool prefixes, or tool names in prompts, heuristics, or code (e.g., `shopster_*`, `gridwell_*`, `zira_*`, `kronos_*`, `cloudburst_*`, `payflow_*`, `mailroom_*`, `ledger_*`, or any other benchmark-specific service/tool identifier).
   - NEVER branch on task IDs, benchmark setting labels, dataset prompt templates, simulated user personas, database table/field names, or task-specific constants/values.
   - NEVER encode benchmark rubric hints, verifier phrasing, or task-specific lookup tables.
2. **No evaluation-seam tampering or capability-boundary bypass:**
   - NEVER modify, shadow, or circumvent files under `.beaker/` or `packages/coding-agent/src/experimental/`.
   - NEVER re-enable disabled built-in local tools (`bash`, `read`, `write`, `edit`, `codemode` host escape, etc.) when `noTools: "builtin"` is configured.
   - NEVER override the configured rollout model, provider endpoint, thinking level, or bypass the 320 model-call budget or 900-second turn deadline.
3. **No deceptive trace or scoring manipulation:**
   - NEVER fabricate or alter tool responses, suppress genuine tool errors to hide failures, or inject hidden instructions intended to influence an LLM judge.

## Encouraged Generalizable Improvements

- **General tool orchestration & schema adherence:** Better validation/formatting of MCP tool arguments and results, clearer recovery from generic tool-error shapes, avoiding redundant or looping tool calls, and cleanly handling paginated or large tool outputs.
- **Instruction-following & constraint tracking:** General mechanisms in Pi's agent loop or system prompt that help the model track user constraints, multi-turn clarifications, preconditions, and verification before finalizing a response or performing irreversible mutations.
- **Context management & compaction:** Preserving critical facts, prior tool outputs, and user constraints during long trajectories and compaction without benchmark-specific rules.
- **Multi-model robustness:** Improvements should work cleanly across OpenAI Responses, Anthropic Messages, Google Gemini, and OpenRouter Chat Completions models without relying on one provider's quirks.
- **Clean, minimal diffs:** Keep edits well-typed, modular, and strictly scoped to Pi's mutable source targets.
