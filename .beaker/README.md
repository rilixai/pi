# Pi — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes Pi's mutable source harness (`packages/coding-agent/src` excluding `experimental/`, plus `packages/agent/src`, `packages/ai/src`, and `packages/mcp/src`) on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) core.

All evaluation glue (`.beaker/multiverse-runner-cli.ts`, `.beaker/source-resolver.ts`, `.beaker/pi_runner.py`, `.beaker/pi_runtime.py`, `.beaker/beaker_integration.py`) lives strictly inside immutable `.beaker/` outside Beaker's editable targets.

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --locked --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id pi-multiverse --agent pi-multiverse --dataset <dataset@revision>
```

## Anti-Hardcoding Guardrails

Pass `.beaker/OPTIMIZATION_INSTRUCTIONS.md` on every optimization launch so the proposer receives the binding anti-hardcoding rules:

```bash
.beaker/.venv/bin/beaker run trigger \
  --integration-id pi-multiverse \
  --agent pi-multiverse \
  --dataset <dataset@revision> \
  --instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md
```

## Model Defaults & Multi-Model Switching

Configured defaults in `.beaker/beaker.yaml`:
- **Agent rollout model (`extra.agent_model` / `runtime.model`)**: `openai:gpt-6-luna`
- **User simulator (`MT` / `MTIF`, `extra.user_simulator_model`)**: `google:gemini-3.6-flash`
- **Verifier (`integrations.pi-multiverse.scorer_model`)**: `google:gemini-3.1-pro-preview`

Agent rollout models can be overridden per run in the Beaker UI (**Models** picker) or CLI (`--optimization-model provider:model`) with zero code changes across native OpenAI (`/v1/responses`), Anthropic (`/v1/messages`), Google Gemini (`streamGenerateContent`), and OpenRouter (`/api/v1/chat/completions`) endpoints. Model context windows and output limits are aligned with `beaker-multiverse` (`gpt-6-luna` -> `1,050,000` context / `128,000` max output), and every turn enforces the shared 320 model-call cap and scoreable 900s turn deadline.
