// Persistent multi-turn JSONL subprocess entry point for MultiVerse evaluation.
// Lives inside immutable .beaker/ so Beaker's proposer cannot edit the eval seam.
// Preload .beaker/source-resolver.ts with PI_CANDIDATE_ROOT pointing at the checkout.

import { stat, writeFile } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";
import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEventStream,
	createAssistantMessageEventStream,
	type Model,
} from "@earendil-works/pi-ai";
import { getAgentDir } from "@earendil-works/pi-coding-agent/config.js";
import { emitSessionShutdownEvent } from "@earendil-works/pi-coding-agent/core/extensions/runner.js";
import { configureHttpDispatcher } from "@earendil-works/pi-coding-agent/core/http-dispatcher.js";
import { ModelRuntime } from "@earendil-works/pi-coding-agent/core/model-runtime.js";
import { flushRawStdout, takeOverStdout, writeRawStdout } from "@earendil-works/pi-coding-agent/core/output-guard.js";
import { DefaultResourceLoader } from "@earendil-works/pi-coding-agent/core/resource-loader.js";
import { createAgentSession } from "@earendil-works/pi-coding-agent/core/sdk.js";
import { SettingsManager } from "@earendil-works/pi-coding-agent/core/settings-manager.js";
import { builtInExtensions } from "@earendil-works/pi-coding-agent/extensions/index.js";
import { killTrackedDetachedChildren } from "@earendil-works/pi-coding-agent/utils/shell.js";

takeOverStdout();

const controller = new AbortController();
let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;

const abortProcess = () => {
	killTrackedDetachedChildren();
	controller.abort(new Error("Pi MultiVerse run interrupted."));
	if (session) {
		void session.abort().catch(() => {});
	}
};
process.on("SIGTERM", abortProcess);
process.on("SIGINT", abortProcess);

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

function defaultProviderApi(provider: string): string {
	switch (provider) {
		case "openai":
			return "openai-responses";
		case "anthropic":
			return "anthropic-messages";
		case "google":
			return "google-generative-ai";
		case "openrouter":
			return "openai-completions";
		default:
			return "openai-responses";
	}
}

function defaultProviderBaseUrl(provider: string): string {
	switch (provider) {
		case "openai":
			return "https://api.openai.com/v1";
		case "anthropic":
			return "https://api.anthropic.com";
		case "google":
			return "https://generativelanguage.googleapis.com/v1beta";
		case "openrouter":
			return "https://openrouter.ai/api/v1";
		default:
			return "https://api.openai.com/v1";
	}
}

interface CapabilityHints {
	contextWindow?: number;
	maxTokens?: number;
	supportsSampling?: boolean;
	supportsThinking?: boolean;
	thinkingEfforts?: string[];
	adaptiveThinking?: string | null;
}

function parseCapabilityHints(raw: unknown): CapabilityHints {
	if (!raw || typeof raw !== "object") return {};
	const obj = raw as Record<string, unknown>;
	return {
		contextWindow: typeof obj.contextWindow === "number" && obj.contextWindow > 0 ? obj.contextWindow : undefined,
		maxTokens: typeof obj.maxTokens === "number" && obj.maxTokens > 0 ? obj.maxTokens : undefined,
		supportsSampling: typeof obj.supportsSampling === "boolean" ? obj.supportsSampling : undefined,
		supportsThinking: typeof obj.supportsThinking === "boolean" ? obj.supportsThinking : undefined,
		thinkingEfforts: Array.isArray(obj.thinkingEfforts)
			? obj.thinkingEfforts.filter((v): v is string => typeof v === "string")
			: undefined,
		adaptiveThinking: typeof obj.adaptiveThinking === "string" ? obj.adaptiveThinking : null,
	};
}

function pickTemplateModel(modelRuntime: ModelRuntime, provider: string, modelId: string): Model<Api> | undefined {
	const models = modelRuntime.getModels(provider);
	if (models.length === 0) return undefined;
	const lower = modelId.toLowerCase();
	const byId = (id: string) => models.find((m) => m.id === id);

	if (provider === "openai") {
		if (lower.startsWith("gpt-6")) return byId("gpt-6-luna") ?? byId("gpt-6-astra") ?? models[0];
		if (lower.startsWith("gpt-5")) return byId("gpt-5.4") ?? byId("gpt-5") ?? models[0];
		if (/^o[134]/.test(lower)) return byId("o3") ?? byId("o1") ?? models[0];
	} else if (provider === "anthropic") {
		if (/claude-.*-5/.test(lower)) return byId("claude-opus-5") ?? byId("claude-sonnet-5") ?? models[0];
		if (/claude-.*-4-[789]/.test(lower)) return byId("claude-opus-4-7") ?? byId("claude-opus-4-6") ?? models[0];
		if (/claude-.*-4-6/.test(lower)) return byId("claude-sonnet-4-6") ?? byId("claude-opus-4-6") ?? models[0];
	} else if (provider === "google") {
		if (lower.startsWith("gemini-4")) return byId("gemini-4-argon") ?? models[0];
		if (lower.startsWith("gemini-3")) return byId("gemini-3.1-pro-preview") ?? byId("gemini-3.6-flash") ?? models[0];
	} else if (provider === "openrouter") {
		return (
			models.find((m) => m.api === "openai-completions" && m.reasoning) ??
			models.find((m) => m.api === "openai-completions") ??
			models[0]
		);
	}
	return models[0];
}

function buildSynthesizedModelDefinition(
	provider: string,
	modelId: string,
	template: Model<Api> | undefined,
	caps: CapabilityHints,
	requestedBaseUrl: string | undefined,
): Record<string, unknown> {
	// OpenRouter on Beaker provider_proxy only supports /api/v1/chat/completions (openai-completions).
	const api = provider === "openrouter" ? "openai-completions" : (template?.api ?? defaultProviderApi(provider));
	const baseUrl =
		requestedBaseUrl ??
		(provider === "openrouter" ? defaultProviderBaseUrl("openrouter") : (template?.baseUrl ?? defaultProviderBaseUrl(provider)));
	const contextWindow = caps.contextWindow ?? template?.contextWindow ?? 200_000;
	const maxTokens = caps.maxTokens ?? template?.maxTokens ?? 65_536;
	const reasoning = caps.supportsThinking ?? template?.reasoning ?? true;

	const entry: Record<string, unknown> = {
		id: modelId,
		name: modelId,
		api,
		baseUrl,
		reasoning,
		input: template?.input ?? ["text", "image"],
		contextWindow,
		maxTokens,
	};
	if (provider !== "openrouter") {
		if (template?.thinkingLevelMap) entry.thinkingLevelMap = template.thinkingLevelMap;
		if (template?.inputLimits) entry.inputLimits = template.inputLimits;
		if (template?.promptCache) entry.promptCache = template.promptCache;
		if (template?.cost) entry.cost = template.cost;

		const compat: Record<string, unknown> = template?.compat
			? { ...(template.compat as Record<string, unknown>) }
			: {};
		if (provider === "anthropic" && caps.adaptiveThinking) {
			compat.forceAdaptiveThinking = true;
		}
		if (provider === "anthropic" && caps.supportsSampling === false) {
			compat.supportsTemperature = false;
		}
		if (Object.keys(compat).length > 0 && api !== "google-generative-ai") {
			entry.compat = compat;
		}
	}
	return entry;
}

async function alignRuntimeModel(
	modelRuntime: ModelRuntime,
	agentDir: string,
	provider: string,
	modelId: string,
	caps: CapabilityHints,
	requestedBaseUrl: string | undefined,
	signal: AbortSignal,
): Promise<Model<Api>> {
	const existing = modelRuntime.getModel(provider, modelId);
	let providerConfig: Record<string, unknown> | undefined;

	if (existing) {
		const targetContextWindow = Math.max(existing.contextWindow, caps.contextWindow ?? 0);
		const targetMaxTokens = Math.max(existing.maxTokens, caps.maxTokens ?? 0);
		// Beaker's provider_proxy only proxies OpenRouter /api/v1/chat/completions (not /api/v1/messages).
		const mustRewriteOpenRouterApi = provider === "openrouter" && existing.api !== "openai-completions";

		if (mustRewriteOpenRouterApi) {
			const rewritten: Record<string, unknown> = {
				id: existing.id,
				name: existing.name,
				api: "openai-completions",
				baseUrl: requestedBaseUrl ?? defaultProviderBaseUrl("openrouter"),
				reasoning: existing.reasoning,
				input: existing.input,
				contextWindow: targetContextWindow,
				maxTokens: targetMaxTokens,
			};
			if (existing.thinkingLevelMap) rewritten.thinkingLevelMap = existing.thinkingLevelMap;
			if (existing.inputLimits) rewritten.inputLimits = existing.inputLimits;
			if (existing.cost) rewritten.cost = existing.cost;
			providerConfig = {
				...(requestedBaseUrl ? { baseUrl: requestedBaseUrl } : {}),
				models: [rewritten],
			};
		} else if (
			targetContextWindow !== existing.contextWindow ||
			targetMaxTokens !== existing.maxTokens ||
			Boolean(requestedBaseUrl)
		) {
			providerConfig = {
				...(requestedBaseUrl ? { baseUrl: requestedBaseUrl } : {}),
				modelOverrides: {
					[modelId]: {
						contextWindow: targetContextWindow,
						maxTokens: targetMaxTokens,
					},
				},
			};
		}
	} else {
		const template = pickTemplateModel(modelRuntime, provider, modelId);
		const synthesized = buildSynthesizedModelDefinition(provider, modelId, template, caps, requestedBaseUrl);
		providerConfig = {
			...(requestedBaseUrl ? { baseUrl: requestedBaseUrl } : {}),
			models: [synthesized],
		};
	}

	if (providerConfig) {
		const modelsJsonPath = join(agentDir, "models.json");
		await writeFile(modelsJsonPath, JSON.stringify({ providers: { [provider]: providerConfig } }, null, 2), "utf-8");
		await modelRuntime.refresh({ allowNetwork: false, providers: [provider], signal });
		const configError = modelRuntime.getError();
		if (configError) {
			throw new Error(`Pi models.json alignment failed for ${provider}/${modelId}: ${configError}`);
		}
	}

	const resolved = modelRuntime.getModel(provider, modelId);
	if (!resolved) {
		throw new Error(`${provider} model not found in Pi's catalog after alignment: ${modelId}`);
	}
	return resolved;
}

function makeBudgetAbortedStream(model: Model<Api>, errorMessage: string): AssistantMessageEventStream {
	const abortedMessage: AssistantMessage = {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "aborted",
		errorMessage,
		timestamp: Date.now(),
	};
	const stream = createAssistantMessageEventStream();
	stream.push({ type: "error", reason: "aborted", error: abortedMessage });
	stream.end();
	return stream;
}

let exitCode = 0;
let provider = "openai";
let modelId = "gpt-6-luna";

// Turn-scoped live model-call budget & abort tracking (includes compaction calls).
let turnActive = false;
let turnMaxModelCalls = 0;
let turnModelCalls = 0;
let totalModelCalls = 0;
let turnBudgetExceeded = false;
let turnBudgetError: string | null = null;
let turnAbortReason: string | null = null;

function instrumentModelRuntime(modelRuntime: ModelRuntime): void {
	const origStreamSimple = modelRuntime.streamSimple.bind(modelRuntime);
	const origStream = modelRuntime.stream.bind(modelRuntime);

	const recordAndGuard = (reqModel: Model<Api>): AssistantMessageEventStream | null => {
		if (!turnActive) return null;
		turnModelCalls += 1;
		totalModelCalls += 1;
		emit({ type: "model_call", turnCalls: turnModelCalls, totalCalls: totalModelCalls });
		if (turnMaxModelCalls > 0 && turnModelCalls > turnMaxModelCalls) {
			if (!turnBudgetExceeded) {
				turnBudgetExceeded = true;
				turnBudgetError = `pi model-call budget exceeded (budget: ${turnMaxModelCalls}, used: ${turnModelCalls})`;
				if (session) {
					void session.abort().catch(() => {});
				}
			}
			return makeBudgetAbortedStream(reqModel, turnBudgetError ?? "pi model-call budget exceeded");
		}
		return null;
	};

	modelRuntime.streamSimple = ((reqModel, context, options) => {
		const blocked = recordAndGuard(reqModel);
		if (blocked) return blocked;
		return origStreamSimple(reqModel, context, options);
	}) as typeof modelRuntime.streamSimple;

	modelRuntime.stream = ((reqModel, context, options) => {
		const blocked = recordAndGuard(reqModel);
		if (blocked) return blocked;
		return origStream(reqModel, context, options);
	}) as typeof modelRuntime.stream;
}

async function handleInit(req: Record<string, unknown>): Promise<void> {
	const cwd = String(req.cwd ?? "");
	if (!isAbsolute(cwd) || !(await stat(cwd)).isDirectory()) {
		throw new TypeError(`cwd must be an existing absolute directory: ${cwd}`);
	}
	process.chdir(cwd);
	provider = String(req.provider ?? "openai");
	modelId = String(req.model ?? "gpt-6-luna");
	const appendSystemPrompt = typeof req.appendSystemPrompt === "string" ? req.appendSystemPrompt : undefined;
	const disableLocalTools = req.disableLocalTools !== false;
	const waitForMcp = req.waitForMcp !== false;
	const caps = parseCapabilityHints(req.modelCapabilities);
	const requestedBaseUrl =
		typeof req.baseUrl === "string" && req.baseUrl.trim().length > 0 ? req.baseUrl.trim() : undefined;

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
	const agentDir = getAgentDir();
	const modelRuntime = await ModelRuntime.create({ refreshOnCreate: false, signal: controller.signal });
	const model = await alignRuntimeModel(
		modelRuntime,
		agentDir,
		provider,
		modelId,
		caps,
		requestedBaseUrl,
		controller.signal,
	);
	await modelRuntime.setRuntimeApiKey(provider, apiKey, { signal: controller.signal });
	instrumentModelRuntime(modelRuntime);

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
	if (waitForMcp) {
		// MCP connects asynchronously. A ready response must mean the task can use MultiVerse.
		const mcpDeadline = performance.now() + 20_000;
		while (!session.getActiveToolNames().some((name) => name.startsWith("mcp__multiverse__"))) {
			if (performance.now() >= mcpDeadline) {
				throw new Error("MultiVerse MCP tools did not become available within 20 seconds.");
			}
			await delay(100, undefined, { signal: controller.signal });
		}
	}
	emit({
		type: "ready",
		provider,
		model: model.id,
		api: model.api,
		baseUrl: model.baseUrl,
		contextWindow: model.contextWindow,
		maxTokens: model.maxTokens,
		activeToolsCount: session.getActiveToolNames().length,
	});
}

async function handleTurn(req: Record<string, unknown>): Promise<void> {
	if (!session) throw new Error("Pi session not initialized before turn");
	const prompt = String(req.prompt ?? "");
	const requestedMaxCalls = typeof req.maxModelCalls === "number" && req.maxModelCalls > 0 ? req.maxModelCalls : 0;
	const beforeLen = session.messages.length;

	turnActive = true;
	turnMaxModelCalls = requestedMaxCalls;
	turnModelCalls = 0;
	turnBudgetExceeded = false;
	turnBudgetError = null;
	turnAbortReason = null;

	try {
		await session.prompt(prompt);
		await session.waitForIdle();
		const newMessages = session.messages.slice(beforeLen).filter((m) => {
			// Omit synthetic 0-token budget-aborted assistant stub from trace replay.
			if (
				turnBudgetExceeded &&
				m.role === "assistant" &&
				"stopReason" in m &&
				m.stopReason === "aborted" &&
				"errorMessage" in m &&
				m.errorMessage === turnBudgetError
			) {
				return false;
			}
			return true;
		});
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
			turnModelCalls,
			totalModelCalls,
			budgetExceeded: turnBudgetExceeded,
			budgetError: turnBudgetError,
			aborted: turnAbortReason !== null || turnBudgetExceeded,
			abortReason: turnAbortReason,
		});
	} catch (err) {
		if (turnBudgetExceeded) {
			emit({
				type: "turn_result",
				response: session.getLastAssistantText() ?? "",
				messages: session.messages.slice(beforeLen),
				stats: session.getSessionStats(),
				stopReason: "aborted",
				errorMessage: turnBudgetError,
				turnModelCalls,
				totalModelCalls,
				budgetExceeded: true,
				budgetError: turnBudgetError,
				aborted: true,
				abortReason: turnAbortReason ?? "model_call_budget",
			});
		} else {
			emit({
				type: "turn_error",
				errorType: err instanceof Error ? err.name : "Error",
				error: err instanceof Error ? err.message : String(err),
				turnModelCalls,
				totalModelCalls,
				aborted: turnAbortReason !== null,
				abortReason: turnAbortReason,
			});
		}
	} finally {
		turnActive = false;
	}
}

async function main(): Promise<void> {
	const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
	let closing = false;
	let serialQueue = Promise.resolve();

	await new Promise<void>((resolveLoop, rejectLoop) => {
		let settled = false;
		const fail = (error: unknown) => {
			if (settled) return;
			settled = true;
			rl.close();
			rejectLoop(error);
		};
		const finish = () => {
			if (settled) return;
			settled = true;
			resolveLoop();
		};

		rl.on("line", (rawLine) => {
			const line = rawLine.trim();
			if (!line) return;
			let req: Record<string, unknown>;
			try {
				req = JSON.parse(line) as Record<string, unknown>;
			} catch (err) {
				fail(err);
				return;
			}
			const cmd = req.type;
			// Handle abort out-of-band immediately while a turn is in flight.
			if (cmd === "abort") {
				turnAbortReason = typeof req.reason === "string" && req.reason ? req.reason : "aborted";
				if (session) {
					void session.abort().catch(() => {});
				}
				return;
			}
			if (closing) return;
			serialQueue = serialQueue.then(async () => {
				if (closing) return;
				if (cmd === "init") {
					await handleInit(req);
				} else if (cmd === "turn") {
					await handleTurn(req);
				} else if (cmd === "close") {
					closing = true;
					emit({ type: "closed" });
					rl.close();
				}
			});
			serialQueue.catch(fail);
		});

		rl.on("close", () => {
			serialQueue.then(finish, fail);
		});
	});
}

try {
	await main();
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
	process.off("SIGTERM", abortProcess);
	process.off("SIGINT", abortProcess);
}
await flushRawStdout();
process.exit(exitCode);
