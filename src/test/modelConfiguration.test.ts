import * as assert from "assert";
import * as vscode from "vscode";
import { AnthropicApi } from "../anthropic/anthropicApi";
import { GeminiApi } from "../gemini/geminiApi";
import {
	createContextSizeConfigurationSchema,
	createReasoningEffortConfigurationSchema,
	getConfiguredReasoningEffort,
	isReasoningEffortPickerEnabled,
	type ModelPickerChatInformation,
	REASONING_EFFORT_CONFIGURATION_SCHEMA,
} from "../modelConfiguration";
import { OllamaApi } from "../ollama/ollamaApi";
import { OpenaiApi } from "../openai/openaiApi";
import { OpenaiResponsesApi } from "../openai/openaiResponsesApi";
import { prepareLanguageModelChatInformation } from "../provideModel";
import type { HFModelItem } from "../types";

suite("modelConfiguration", () => {
	const deepSeekModel: HFModelItem = {
		id: "deepseek-v4-pro",
		displayName: "DeepSeek V4 Pro",
		owned_by: "deepseek",
		baseUrl: "https://api.deepseek.com",
		apiMode: "openai",
		context_length: 1_000_000,
		max_tokens: 384_000,
		reasoning_effort: "medium",
	};

	test("only enables the picker when the model has a reasoning effort default", () => {
		assert.strictEqual(isReasoningEffortPickerEnabled({ id: "m", owned_by: "p" }), false);
		assert.strictEqual(isReasoningEffortPickerEnabled({ id: "m", owned_by: "p", reasoning_effort: "" }), false);
		assert.strictEqual(isReasoningEffortPickerEnabled({ id: "m", owned_by: "p", reasoning_effort: "custom" }), false);
		assert.strictEqual(isReasoningEffortPickerEnabled({ id: "m", owned_by: "p", reasoning_effort: "high" }), true);
		assert.strictEqual(isReasoningEffortPickerEnabled({ id: "m", owned_by: "p", reasoning_effort: "none" }), true);
	});

	test("defines reasoning effort choices for provider configuration", () => {
		const schema = REASONING_EFFORT_CONFIGURATION_SCHEMA.properties.reasoningEffort;
		assert.strictEqual(schema.title, "Reasoning Effort");
		assert.strictEqual(schema.default, "medium");
		assert.deepStrictEqual(schema.enum, ["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
		assert.strictEqual(createReasoningEffortConfigurationSchema("high").properties.reasoningEffort.default, "high");
	});

	test("builds the reasoning effort enum from supported_efforts (standard values only)", () => {
		// Custom subset, canonical order preserved
		const schema = createReasoningEffortConfigurationSchema("high", ["high", "low", "none"]);
		const prop = schema.properties.reasoningEffort;
		assert.deepStrictEqual(prop.enum, ["none", "low", "high"]);
		assert.deepStrictEqual(prop.enumItemLabels, ["None", "Low", "High"]);
		assert.strictEqual(prop.default, "high");

		// Unknown values are dropped; falls back to the full standard set when none are valid
		const fallback = createReasoningEffortConfigurationSchema("medium", ["bogus", "weird"]);
		assert.deepStrictEqual(fallback.properties.reasoningEffort.enum, [
			"none",
			"minimal",
			"low",
			"medium",
			"high",
			"xhigh",
			"max",
		]);

		// No supported_efforts -> full standard set
		const full = createReasoningEffortConfigurationSchema("medium");
		assert.strictEqual(full.properties.reasoningEffort.enum.length, 7);
	});

	test("enables the picker when supported_efforts declares standard values", () => {
		assert.strictEqual(
			isReasoningEffortPickerEnabled({ id: "m", owned_by: "p", supported_efforts: ["high", "low"] }),
			true
		);
		// Only non-standard values -> disabled
		assert.strictEqual(isReasoningEffortPickerEnabled({ id: "m", owned_by: "p", supported_efforts: ["bogus"] }), false);
	});

	test("reads the selected reasoning effort from VS Code model configuration", () => {
		assert.strictEqual(getConfiguredReasoningEffort(undefined), "medium");
		assert.strictEqual(getConfiguredReasoningEffort(undefined, "low"), "low");
		assert.strictEqual(
			getConfiguredReasoningEffort({ modelConfiguration: { reasoningEffort: "high" } } as never),
			"high"
		);
		assert.strictEqual(getConfiguredReasoningEffort({ configuration: { reasoningEffort: "max" } } as never), "max");
		assert.strictEqual(
			getConfiguredReasoningEffort({ modelConfiguration: { reasoningEffort: "invalid" } } as never, "xhigh"),
			"xhigh"
		);
	});

	test("registers deepseek-v4-flash with reasoning effort metadata", async () => {
		const config = vscode.workspace.getConfiguration();
		const previousModels = config.get<unknown>("oaicopilot.models", []);
		const cts = new vscode.CancellationTokenSource();
		const model: HFModelItem = { ...deepSeekModel, id: "deepseek-v4-flash", displayName: undefined };

		try {
			await config.update("oaicopilot.models", [model], vscode.ConfigurationTarget.Global);

			const infos = await prepareLanguageModelChatInformation({ silent: true }, cts.token, {} as vscode.SecretStorage);
			const info = infos.find((item) => item.id === "deepseek-v4-flash") as ModelPickerChatInformation | undefined;

			assert.ok(info, "deepseek-v4-flash should be registered");
			assert.strictEqual(info.name, "deepseek-v4-flash");
			assert.strictEqual(info.detail, "deepseek (OAICopilot)");
			assert.strictEqual(info.isUserSelectable, true);
			assert.strictEqual(info.isBYOK, true);
			// The schema always carries the context-size picker, merged with the
			// reasoning-effort property. The picker is built from maxInput
			// (context_length - max_tokens = 1_000_000 - 384_000).
			assert.deepStrictEqual(info.configurationSchema, {
				properties: {
					...createContextSizeConfigurationSchema(1_000_000 - 384_000).properties,
					...createReasoningEffortConfigurationSchema("medium").properties,
				},
			});
		} finally {
			cts.dispose();
			await config.update("oaicopilot.models", previousModels, vscode.ConfigurationTarget.Global);
		}
	});

	test("does not register reasoning effort metadata when the default is empty", async () => {
		const config = vscode.workspace.getConfiguration();
		const previousModels = config.get<unknown>("oaicopilot.models", []);
		const cts = new vscode.CancellationTokenSource();
		const model: HFModelItem = {
			...deepSeekModel,
			id: "deepseek-v4-flash",
			displayName: undefined,
			reasoning_effort: undefined,
		};

		try {
			await config.update("oaicopilot.models", [model], vscode.ConfigurationTarget.Global);

			const infos = await prepareLanguageModelChatInformation({ silent: true }, cts.token, {} as vscode.SecretStorage);
			const info = infos.find((item) => item.id === "deepseek-v4-flash") as ModelPickerChatInformation | undefined;

			assert.ok(info, "deepseek-v4-flash should be registered");
			// The context-window picker is always offered, so the schema is present
			// even without a reasoning effort; only the reasoningEffort property
			// is absent.
			assert.ok(info.configurationSchema, "context size schema should always be present");
			assert.strictEqual(info.configurationSchema?.properties.reasoningEffort, undefined);
			assert.ok(info.configurationSchema?.properties.contextSize);
		} finally {
			cts.dispose();
			await config.update("oaicopilot.models", previousModels, vscode.ConfigurationTarget.Global);
		}
	});

	test("builds the context size enum from the configured context length", () => {
		const prop = createContextSizeConfigurationSchema(128000).properties.contextSize as Record<string, unknown>;
		assert.strictEqual(prop.title, "Context Window");
		assert.strictEqual(prop.group, "tokens");
		assert.strictEqual(prop.default, "auto");
		assert.deepStrictEqual(prop.enum, ["auto", 32000, 64000, 96000, 128000]);
		assert.deepStrictEqual(prop.enumItemLabels, ["Auto", "25%", "50%", "75%", "100%"]);

		// Non-round context lengths are truncated per tier.
		const odd = createContextSizeConfigurationSchema(131072).properties.contextSize as Record<string, unknown>;
		assert.deepStrictEqual(odd.enum, ["auto", 32768, 65536, 98304, 131072]);
	});

	test("registers the context size picker for every user model", async () => {
		const config = vscode.workspace.getConfiguration();
		const previousModels = config.get<unknown>("oaicopilot.models", []);
		const cts = new vscode.CancellationTokenSource();
		const model: HFModelItem = { ...deepSeekModel, id: "ctx-size-model", displayName: undefined };

		try {
			await config.update("oaicopilot.models", [model], vscode.ConfigurationTarget.Global);

			const infos = await prepareLanguageModelChatInformation({ silent: true }, cts.token, {} as vscode.SecretStorage);
			const info = infos.find((item) => item.id === "ctx-size-model") as ModelPickerChatInformation | undefined;

			assert.ok(info, "ctx-size-model should be registered");
			const prop = info.configurationSchema?.properties.contextSize as Record<string, unknown> | undefined;
			assert.ok(prop, "contextSize property should be present");
			// The picker is built from maxInput (context_length - max_tokens
			// = 1_000_000 - 384_000 = 616_000).
			assert.deepStrictEqual(prop?.enum, ["auto", 154000, 308000, 462000, 616000]);
			// The reasoning-effort property is also present for this model.
			assert.ok(info.configurationSchema?.properties.reasoningEffort);
		} finally {
			cts.dispose();
			await config.update("oaicopilot.models", previousModels, vscode.ConfigurationTarget.Global);
		}
	});

	test("applies selected reasoning effort to OpenAI-compatible chat requests", () => {
		const requestBody = new OpenaiApi("deepseek-v4-pro").prepareRequestBody(
			{ model: "deepseek-v4-pro", messages: [], stream: true },
			deepSeekModel,
			{ modelConfiguration: { reasoningEffort: "high" } } as never
		);

		assert.strictEqual(requestBody.reasoning_effort, "high");
	});

	test("falls back to the configured default reasoning effort when Copilot has no temporary override", () => {
		const requestBody = new OpenaiApi("deepseek-v4-pro").prepareRequestBody(
			{ model: "deepseek-v4-pro", messages: [], stream: true },
			{ ...deepSeekModel, reasoning_effort: "low" },
			undefined
		);

		assert.strictEqual(requestBody.reasoning_effort, "low");
	});

	test("applies selected reasoning effort to OpenAI Responses requests", () => {
		const requestBody = new OpenaiResponsesApi("deepseek-v4-pro").prepareRequestBody(
			{ model: "deepseek-v4-pro", input: [], stream: true },
			{ ...deepSeekModel, apiMode: "openai-responses" },
			{ modelConfiguration: { reasoningEffort: "max" } } as never
		);

		assert.deepStrictEqual(requestBody.reasoning, { effort: "max" });
	});

	test("applies output_config.effort to Anthropic requests when configured", () => {
		const anthropicBody = new AnthropicApi("claude").prepareRequestBody(
			{ model: "claude", messages: [], max_tokens: 1024, stream: true },
			{ ...deepSeekModel, apiMode: "anthropic", reasoning_effort: "high" },
			undefined
		) as unknown as Record<string, unknown>;

		assert.deepStrictEqual(anthropicBody.output_config, { effort: "high" });
		assert.deepStrictEqual(anthropicBody.thinking, { type: "adaptive" });
	});

	test("uses manual extended thinking when enable_thinking + thinking_budget are set", () => {
		const anthropicBody = new AnthropicApi("claude").prepareRequestBody(
			{ model: "claude", messages: [], max_tokens: 1024, stream: true },
			// fixture carries reasoning_effort, which would take priority over manual thinking
			{
				...deepSeekModel,
				reasoning_effort: undefined,
				apiMode: "anthropic",
				enable_thinking: true,
				thinking_budget: 16000,
			},
			undefined
		) as unknown as Record<string, unknown>;

		assert.deepStrictEqual(anthropicBody.thinking, { type: "enabled", budget_tokens: 16000 });
	});

	test("keeps the picker out of unsupported native API request bodies", () => {
		const options = { modelConfiguration: { reasoningEffort: "high" } } as never;
		const anthropicBody = new AnthropicApi("claude").prepareRequestBody(
			{ model: "claude", messages: [], max_tokens: 1024, stream: true },
			// fixture carries reasoning_effort, which would map to adaptive thinking
			{ ...deepSeekModel, reasoning_effort: undefined, apiMode: "anthropic" },
			options
		) as unknown as Record<string, unknown>;
		const ollamaBody = new OllamaApi("qwen3").prepareRequestBody(
			{ model: "qwen3", messages: [], stream: true },
			{ ...deepSeekModel, apiMode: "ollama" },
			options
		) as unknown as Record<string, unknown>;
		const geminiBody = new GeminiApi("gemini").prepareRequestBody(
			{ contents: [] },
			{ ...deepSeekModel, apiMode: "gemini" },
			options
		) as Record<string, unknown>;

		assert.strictEqual(anthropicBody.reasoning_effort, undefined);
		assert.strictEqual(anthropicBody.thinking, undefined);
		assert.strictEqual(ollamaBody.reasoning_effort, undefined);
		assert.strictEqual(ollamaBody.think, undefined);
		assert.strictEqual(geminiBody.reasoning_effort, undefined);
		assert.strictEqual(geminiBody.thinkingConfig, undefined);
	});
});

suite("llama.cpp reasoning_control request body", () => {
	const llamaModel: HFModelItem = {
		id: "llama-model",
		displayName: "Llama",
		owned_by: "llama",
		baseUrl: "http://localhost:8080/v1",
		apiMode: "openai",
		optimization: "llama.cpp",
	};

	test("sets reasoning_control only when the option is enabled on a llama.cpp model", () => {
		const api = new OpenaiApi(llamaModel.id);

		const enabled = api.prepareRequestBody(
			{ model: llamaModel.id, messages: [], stream: true },
			{ ...llamaModel, reasoning_control: true }
		);
		assert.strictEqual(enabled.reasoning_control, true);
		assert.strictEqual(enabled.return_progress, true);

		const disabled = api.prepareRequestBody(
			{ model: llamaModel.id, messages: [], stream: true },
			{ ...llamaModel, reasoning_control: false }
		);
		assert.strictEqual(disabled.reasoning_control, undefined);

		const unset = api.prepareRequestBody({ model: llamaModel.id, messages: [], stream: true }, llamaModel);
		assert.strictEqual(unset.reasoning_control, undefined);
	});

	test("never sets reasoning_control for non-llama.cpp optimizations", () => {
		const api = new OpenaiApi(llamaModel.id);
		const body = api.prepareRequestBody(
			{ model: llamaModel.id, messages: [], stream: true },
			{ ...llamaModel, optimization: "openrouter", reasoning_control: true }
		);
		assert.strictEqual(body.reasoning_control, undefined);
	});
});

suite("OpenRouter provider routing preferences request body", () => {
	const openRouterModel: HFModelItem = {
		id: "claude-sonnet",
		displayName: "Claude Sonnet",
		owned_by: "openrouter",
		baseUrl: "https://openrouter.ai/api/v1",
		apiMode: "openai",
		optimization: "openrouter",
	};

	test("emits provider.data_collection and provider.zdr for an OpenRouter model", () => {
		const api = new OpenaiApi(openRouterModel.id);
		const body = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, providerRouting: { data_collection: "deny", zdr: true } }
		);
		assert.deepStrictEqual(body.provider, { data_collection: "deny", zdr: true });
	});

	test("emits only the fields that are set", () => {
		const api = new OpenaiApi(openRouterModel.id);

		const dataCollectionOnly = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, providerRouting: { data_collection: "deny" } }
		);
		assert.deepStrictEqual(dataCollectionOnly.provider, { data_collection: "deny" });

		const zdrOnly = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, providerRouting: { zdr: true } }
		);
		assert.deepStrictEqual(zdrOnly.provider, { zdr: true });
	});

	test("emits user-specified values verbatim (allow / zdr:false)", () => {
		const api = new OpenaiApi(openRouterModel.id);
		const body = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, providerRouting: { data_collection: "allow", zdr: false } }
		);
		assert.deepStrictEqual(body.provider, { data_collection: "allow", zdr: false });
	});

	test("omits the provider object entirely when no data-retention field is set", () => {
		const api = new OpenaiApi(openRouterModel.id);

		const noProvider = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			openRouterModel
		);
		assert.strictEqual(noProvider.provider, undefined);

		const emptyProvider = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, providerRouting: {} }
		);
		assert.strictEqual(emptyProvider.provider, undefined);
	});

	test("never emits provider for non-OpenRouter optimizations", () => {
		const api = new OpenaiApi(openRouterModel.id);
		const body = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, optimization: "default", providerRouting: { data_collection: "deny", zdr: true } }
		);
		assert.strictEqual(body.provider, undefined);
	});

	test("ignores the legacy string `provider` field (provider ID fallback) on the request body", () => {
		const api = new OpenaiApi(openRouterModel.id);
		const body = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, provider: "openrouter" } as unknown as HFModelItem
		);
		assert.strictEqual(body.provider, undefined);
	});

	test("passes through additional routing fields (order, sort, ...) as-is", () => {
		const api = new OpenaiApi(openRouterModel.id);
		const body = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{ ...openRouterModel, providerRouting: { data_collection: "deny", order: ["anthropic", "openai"] } }
		);
		assert.deepStrictEqual(body.provider, { data_collection: "deny", order: ["anthropic", "openai"] });
	});

	test("merges extra.provider on top of providerRouting instead of replacing it", () => {
		const api = new OpenaiApi(openRouterModel.id);
		const body = api.prepareRequestBody(
			{ model: openRouterModel.id, messages: [], stream: true },
			{
				...openRouterModel,
				providerRouting: { data_collection: "deny" },
				extra: { provider: { zdr: true } },
			}
		);
		assert.deepStrictEqual(body.provider, { data_collection: "deny", zdr: true });
	});
});
