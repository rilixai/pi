// Persistent multi-turn JSONL subprocess entry point for MultiVerse evaluation.
// Preload packages/coding-agent/src/experimental/source-resolver.ts.

import { stat } from "node:fs/promises";
import { isAbsolute } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";
import { getAgentDir } from "../config.ts";
import { emitSessionShutdownEvent } from "../core/extensions/runner.ts";
import { configureHttpDispatcher } from "../core/http-dispatcher.ts";
import { ModelRuntime } from "../core/model-runtime.ts";
import { flushRawStdout, takeOverStdout, writeRawStdout } from "../core/output-guard.ts";
import { DefaultResourceLoader } from "../core/resource-loader.ts";
import { createAgentSession } from "../core/sdk.ts";
import { SettingsManager } from "../core/settings-manager.ts";
import { builtInExtensions } from "../extensions/index.ts";
import { killTrackedDetachedChildren } from "../utils/shell.ts";

takeOverStdout();

const controller = new AbortController();
const abort = () => {
	killTrackedDetachedChildren();
	controller.abort(new Error("Pi MultiVerse run interrupted."));
};
process.on("SIGTERM", abort);
process.on("SIGINT", abort);

function emit(payload: Record<string, unknown>): void {
	writeRawStdout(`${JSON.stringify(payload)}\n`);
}

function providerKeyEnv(provider: string): string[] {
	switch (provider) {
		case "openai":
			return ["OPENAI_API_KEY"];
		case "anthropic":
			return ["ANTHROPIC_API_KEY"];
		case "google":
			return ["GEMINI_API_KEY", "GOOGLE_API_KEY"];
		case "openrouter":
			return ["OPENROUTER_API_KEY"];
		default:
			return ["OPENAI_API_KEY"];
	}
}

let exitCode = 0;
let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
let provider = "openai";
let modelId = "gpt-6-luna";

try {
	const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
	for await (const rawLine of rl) {
		const line = rawLine.trim();
		if (!line) continue;
		const req = JSON.parse(line) as Record<string, unknown>;
		const cmd = req.type;

		if (cmd === "init") {
			const cwd = String(req.cwd ?? "");
			if (!isAbsolute(cwd) || !(await stat(cwd)).isDirectory()) {
				throw new TypeError(`cwd must be an existing absolute directory: ${cwd}`);
			}
			process.chdir(cwd);
			provider = String(req.provider ?? "openai");
			modelId = String(req.model ?? "gpt-6-luna");
			const appendSystemPrompt = typeof req.appendSystemPrompt === "string" ? req.appendSystemPrompt : undefined;
			const disableLocalTools = req.disableLocalTools !== false;

			const keyCandidates = providerKeyEnv(provider);
			let apiKey = "";
			for (const name of keyCandidates) {
				const v = process.env[name]?.trim();
				if (v) {
					apiKey = v;
					break;
				}
			}
			// Hosted Beaker runs may route through automatic provider proxy without a customer key.
			if (!apiKey) apiKey = "beaker-proxy-placeholder";

			configureHttpDispatcher();
			const modelRuntime = await ModelRuntime.create({ refreshOnCreate: false, signal: controller.signal });
			await modelRuntime.setRuntimeApiKey(provider, apiKey, { signal: controller.signal });
			const model = modelRuntime.getModel(provider, modelId);
			if (!model) {
				throw new Error(`${provider} model not found in Pi's catalog: ${modelId}`);
			}

			const agentDir = getAgentDir();
			const settingsManager = SettingsManager.create(cwd, agentDir);
			const resourceLoader = new DefaultResourceLoader({
				cwd,
				agentDir,
				settingsManager,
				extensionFactories: builtInExtensions,
				appendSystemPromptOverride:
					appendSystemPrompt === undefined ? undefined : (base) => [...base, appendSystemPrompt],
			});
			await resourceLoader.reload();
			controller.signal.throwIfAborted();

			const created = await createAgentSession({
				cwd,
				agentDir,
				model,
				modelRuntime,
				settingsManager,
				resourceLoader,
				...(disableLocalTools ? { noTools: "builtin" } : {}),
			});
			session = created.session;
			await session.bindExtensions({
				mode: "print",
				onError: (error) => console.error(`Extension error (${error.extensionPath}): ${error.error}`),
			});
			// MCP connects asynchronously. A ready response must mean the task can use MultiVerse.
			const mcpDeadline = performance.now() + 20_000;
			while (!session.getActiveToolNames().some((name) => name.startsWith("mcp__multiverse__"))) {
				if (performance.now() >= mcpDeadline) {
					throw new Error("MultiVerse MCP tools did not become available within 20 seconds.");
				}
				await delay(100, undefined, { signal: controller.signal });
			}
			emit({ type: "ready", provider, model: model.id, activeToolsCount: session.getActiveToolNames().length });
		} else if (cmd === "turn") {
			if (!session) throw new Error("Pi session not initialized before turn");
			const prompt = String(req.prompt ?? "");
			const beforeLen = session.messages.length;
			try {
				await session.prompt(prompt);
				await session.waitForIdle();
				const newMessages = session.messages.slice(beforeLen);
				const lastAssistant = [...newMessages].reverse().find((m) => m.role === "assistant");
				const stopReason =
					lastAssistant && "stopReason" in lastAssistant ? String(lastAssistant.stopReason) : "stop";
				const errorMessage =
					lastAssistant && "errorMessage" in lastAssistant && lastAssistant.errorMessage
						? String(lastAssistant.errorMessage)
						: null;
				emit({
					type: "turn_result",
					response: session.getLastAssistantText() ?? "",
					messages: newMessages,
					stats: session.getSessionStats(),
					stopReason,
					errorMessage,
				});
			} catch (err) {
				emit({
					type: "turn_error",
					errorType: err instanceof Error ? err.name : "Error",
					error: err instanceof Error ? err.message : String(err),
				});
			}
		} else if (cmd === "close") {
			emit({ type: "closed" });
			break;
		}
	}
} catch (error) {
	exitCode = 1;
	const message = error instanceof Error ? error.message : String(error);
	console.error(message);
	emit({ type: "error", error: message });
} finally {
	if (session) {
		try {
			await emitSessionShutdownEvent(session.extensionRunner, { type: "session_shutdown", reason: "quit" });
		} finally {
			session.dispose();
		}
	}
	killTrackedDetachedChildren();
	process.off("SIGTERM", abort);
	process.off("SIGINT", abort);
}
await flushRawStdout();
process.exit(exitCode);
