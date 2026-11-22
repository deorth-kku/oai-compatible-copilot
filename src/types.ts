/**
 * A single underlying provider (e.g., together, groq) for a model.
 */
export interface HFProvider {
	provider: string;
	status: string;
	supports_tools?: boolean;
	supports_structured_output?: boolean;
	context_length?: number;
}

/**
 * Configuration passed to message conversion that may affect how messages are
 * serialized for a given provider (e.g. whether to round-trip reasoning, or
 * whether the target model supports vision and thus can receive inline images).
 */
export interface ModelConversionConfig {
	includeReasoningInRequest: boolean;
	vision?: boolean;
}

/**
 * A model entry returned by the Hugging Face router models endpoint.
 */
export interface HFArchitecture {
	input_modalities?: string[];
	output_modalities?: string[];
}

/**
 * Optional metadata returned by some /v1/models implementations
 * (e.g. llama.cpp). `n_ctx` is the model's context length.
 */
export interface HFModelMeta {
	vocab_type?: number;
	n_vocab?: number;
	n_ctx?: number;
	n_ctx_train?: number;
	n_embd?: number;
	n_params?: number;
	size?: number;
	ftype?: string;
	[key: string]: unknown;
}

export interface HFModelItem {
	id: string;
	object?: string;
	created?: number;
	owned_by: string;
	configId?: string;
	displayName?: string;
	baseUrl?: string;
	providers?: HFProvider[];
	architecture?: HFArchitecture;
	context_length?: number;
	// llama.cpp /v1/models metadata (e.g. n_ctx context length)
	meta?: HFModelMeta;
	vision?: boolean;
	max_tokens?: number;
	// OpenAI new standard parameter
	max_completion_tokens?: number;
	reasoning_effort?: string;
	enable_thinking?: boolean;
	thinking_budget?: number;
	// New thinking configuration for Zai provider
	thinking?: ThinkingConfig;
	// Allow null so user can explicitly disable sending this parameter (fall back to provider default)
	temperature?: number | null;
	// Allow null so user can explicitly disable sending this parameter (fall back to provider default)
	top_p?: number | null;
	top_k?: number;
	min_p?: number;
	frequency_penalty?: number;
	presence_penalty?: number;
	repetition_penalty?: number;
	reasoning?: ReasoningConfig;
	/**
	 * Dedicated optimization type for the model backend.
	 * - "default": no backend-specific extensions
	 * - "openrouter": OpenRouter-specific reasoning params (effort/budget/exclude)
	 * - "llama.cpp": llama.cpp-specific flags (return_progress, timings_per_token)
	 */
	optimization?: "default" | "openrouter" | "llama.cpp";
	/**
	 * OpenRouter `provider` routing preferences (data retention etc.), sent as
	 * the top-level `provider` object on OpenRouter requests. Only effective
	 * with `optimization: "openrouter"`. Named `providerRouting` to avoid
	 * colliding with the legacy string `provider` fallback used by
	 * `getModelProviderId` (src/utils.ts).
	 */
	providerRouting?: OpenRouterProviderConfig;
	/**
	 * Standard reasoning effort values the model supports (drives VS Code picker enum).
	 * Only standard values: none, minimal, low, medium, high, xhigh, max.
	 */
	supported_efforts?: string[];
	/**
	 * Optional family specification for the model. This allows users to specify
	 * the model family (e.g., "gpt-4", "claude-3", "gemini") to enable family-specific
	 * optimizations and behaviors in the Copilot extension. If not specified,
	 * defaults to "oai-compatible".
	 */
	family?: string;

	/**
	 * Optional VS Code codicon id (kebab-case, e.g. "openai", "claude", "google-gemini",
	 * "lightbulb-sparkle") shown next to the model in the Copilot model picker via
	 * {@linkcode vscode.ThemeIcon}. Any valid codicon id is accepted; leave empty to
	 * use the default icon. Unknown ids fall back to a missing-glyph without crashing.
	 */
	statusIcon?: string;

	/**
	 * Extra configuration parameters that can be used for custom functionality.
	 * This allows users to add any additional parameters they might need
	 * without modifying the core interface.
	 */
	extra?: Record<string, unknown>;

	/**
	 * Custom HTTP headers to be sent with every request to this model's provider.
	 * These headers will be merged with the default headers (Authorization, Content-Type, User-Agent).
	 * Example: { "X-API-Version": "v1", "X-Custom-Header": "value" }
	 */
	headers?: Record<string, string>;

	/**
	 * Whether to include reasoning_content in assistant messages sent to the API.
	 * Support deepseek-v3.2 or others.
	 */
	include_reasoning_in_request?: boolean;

	/**
	 * Whether to strip the first `<reminderInstructions>` block that Copilot
	 * injects into every user turn before sending the request to the API.
	 * Default is false (the block is kept).
	 */
	strip_reminder_instructions?: boolean;

	/**
	 * EXPERIMENTAL: reuse the llama.cpp on-disk prompt (KV) cache across
	 * sessions. Only effective with `optimization: "llama.cpp"` and
	 * `apiMode: "openai"`.
	 *
	 * The extension tracks, per conversation, a cache id computed from model
	 * (base id) + reasoning effort (unless `cache_id_include_reasoning` is
	 * `false`) + sanitized system prompt + tools, and decides restore/save
	 * per request:
	 * - first request of a new conversation (system + injected env + user
	 *   message): restore `{cache_id}.bin` into an idle slot (via the server's
	 *   `/slots` endpoint, which must be enabled — default; `--no-slots`
	 *   disables it — and the server should be run with `--slot-save-path`),
	 *   pin it with `id_slot`, and — if the restore missed (the cache did not
	 *   exist yet) — save it after the stream ends;
	 * - resubmitting the FIRST message with an unchanged combination: no slot
	 *   work (the `.bin` already exists and the conversation's KV is in VRAM);
	 * - changing the combination mid-conversation (reasoning level, model or
	 *   tools): attempt a restore (the combination may have been used at an
	 *   earlier new-session creation) but never save — the context is long at
	 *   that point and only a short head of the cache would be reusable.
	 *
	 * Restart-aware: `GET /slots` is issued on every gated request, and when
	 * ALL slots are empty (no slot has ever been used since the server
	 * started — i.e. llama.cpp restarted and the in-memory KV is gone), a
	 * restore is attempted even in the cases above that would normally do no
	 * slot work (restoring then cannot discard live VRAM KV). A save happens
	 * only on the first turn (3 messages) after an attempted restore that
	 * missed — e.g. refilling a deleted `.bin`.
	 *
	 * Known risk: if the model file behind the same id is swapped (or the KV
	 * quantization changes), a stale `.bin` may restore and serve wrong KV.
	 */
	disk_kv_cache?: boolean;

	/**
	 * Timeout in milliseconds for ALL llama.cpp `/slots` requests issued by the
	 * disk KV cache feature (`GET /slots`, `restore`, and the fire-and-forget
	 * `save`).
	 *
	 * Go-`context`-style deadline: the `GET /slots` and `restore` calls are
	 * bounded by BOTH this timeout and the chat request's cancellation (they
	 * abort as soon as the user stops the request); the fire-and-forget `save`
	 * uses ONLY this timeout (it must outlive the request, which is aborted in
	 * the provider's `finally`).
	 *
	 * Default: 300000 (5 minutes). The default is sized for router mode, where
	 * the llama.cpp backend may only start loading the model when the first
	 * `/slots` request arrives (the request blocks until loading finishes); it
	 * is NOT a budget for a slow disk-KV restore (a restore that long would
	 * lose to plain GPU prefill).
	 */
	llama_slot_timeout?: number;

	/**
	 * Whether the disk KV cache id includes the request's `reasoning_effort`.
	 * Only effective with `optimization: "llama.cpp"` and
	 * `disk_kv_cache: true`.
	 *
	 * Some models' reasoning effort does not change the KV cache prefix
	 * (e.g. non-reasoning models, or models where the effort only affects
	 * decoding); for those, set this to `false` so switching the effort
	 * reuses the same `{cache_id}.bin` instead of missing and re-prefilling.
	 *
	 * Default is `true` (included — the digest is computed exactly as before
	 * this option existed, so existing cache files keep matching).
	 */
	cache_id_include_reasoning?: boolean;

	/**
	 * EXPERIMENTAL: split the first system message at the first
	 * `</memoryInstructions>` marker before sending the request upstream: the
	 * stable prefix stays the system message and the variable remainder becomes
	 * a following user message. Only effective with `apiMode: "openai"` and
	 * `optimization: "llama.cpp"`.
	 *
	 * Copilot's system prompt is stable only up to the end of the
	 * memory-instructions section: after `</memoryInstructions>` it varies
	 * per session/workspace (skills, agents, AGENTS.md attachments, template
	 * variables, the VSCODE_TARGET_SESSION_LOG line), which busts the
	 * llama.cpp prompt cache. Splitting moves that variable tail into a
	 * separate user message so the stable prefix can hit the cache. (Not a
	 * second system message: llama.cpp's jinja template merges consecutive
	 * leading system messages, which would defeat the split.)
	 *
	 * Default is false.
	 */
	split_system_prompt?: boolean;

	/**
	 * Enable llama.cpp's real-time reasoning control endpoint for OpenAI-compatible
	 * chat completions. When enabled, the extension exposes an in-chat control
	 * button after receiving the streamed completion id. Only effective with
	 * `apiMode: "openai"` and `optimization: "llama.cpp"`.
	 *
	 * Default is false.
	 */
	reasoning_control?: boolean;

	/**
	 * llama.cpp LoRA "fast" variant: maps ONE of the server's already-loaded
	 * LoRA adapters to a synthetic `{id}-fast` model entry, so VS Code's
	 * Speed selector (Standard/Fast in the Details card) can offer it as the
	 * fast twin. Selecting the Fast twin sends the chat request with a
	 * per-request `lora` field (`[{"id": <id>, "scale": <scale>?}]`); the
	 * server applies ONLY the listed adapter (all other adapters fall back
	 * to scale 0 for that request).
	 *
	 * VS Code has a single "fast" slot per model, so only one adapter can be
	 * mapped. The adapter `id` is the index from the server's
	 * `GET /lora-adapters?model={model_id}` response (the config page's
	 * "LoRA Fast Adapter" dropdown fetches that list when opened).
	 *
	 * Only effective with `apiMode: "openai"` and `optimization: "llama.cpp"`.
	 */
	llama_lora_fast?: LlamaLoraFastConfig;

	/**
	 * API mode: "openai" for OpenAI Chat Completions, "openai-responses" for OpenAI Responses,
	 * "ollama" for Ollama native API, "anthropic" for Anthropic Messages, "gemini" for Gemini native API.
	 * Default is "openai".
	 */
	apiMode?: HFApiMode;

	/**
	 * Whether this model can be used for Git commit message generation.
	 * If true, this model will be available for generating commit messages.
	 * Default is false.
	 */
	useForCommitGeneration?: boolean;

	/**
	 * Model-specific delay in milliseconds between consecutive requests.
	 * If not specified, falls back to global `oaicopilot.delay` configuration.
	 */
	delay?: number;

	/**
	 * Enable Anthropic prompt caching breakpoints (only effective when `apiMode` is `"anthropic"`).
	 *
	 * When enabled, the provider will:
	 *   - Convert `system` into a structured array and mark it with `cache_control: { type: "ephemeral" }`.
	 *   - Mark the last entry of `tools` with `cache_control: { type: "ephemeral" }`.
	 *   - Honor in-message `cache_control` markers emitted by the host (Copilot) — i.e. a
	 *     `LanguageModelDataPart` with `mimeType === "cache_control"` is converted to a real
	 *     Anthropic `cache_control` field on the preceding content block.
	 *
	 * Defaults to `true`. Set to `false` for upstream providers that reject `cache_control`.
	 */
	cache_control?: boolean;
}

/**
 * llama.cpp LoRA "fast" variant configuration (see `HFModelItem.llama_lora_fast`).
 */
export interface LlamaLoraFastConfig {
	/**
	 * Adapter index (`id`) from the llama.cpp server's
	 * `GET /lora-adapters?model={model_id}` response.
	 */
	id: number;
	/**
	 * Per-request scale for the adapter. When omitted, the adapter's
	 * server-side (global) scale is used.
	 */
	scale?: number;
}

/**
 * OpenRouter reasoning configuration.
 * Only `exclude` is actively used going forward; `effort`/`max_tokens`/`enabled`
 * are kept for backward-compat / migration only.
 * `supported_efforts` and `default_effort` are OpenRouter-provided metadata
 * (auto-fill source for the user-facing config).
 */
export interface ReasoningConfig {
	effort?: string;
	exclude?: boolean;
	max_tokens?: number;
	enabled?: boolean;
	supported_efforts?: string[];
	default_effort?: string;
}

/**
 * OpenRouter `provider` routing preferences, sent as the top-level `provider`
 * object on OpenRouter requests (only when `optimization: "openrouter"`).
 *
 * All keys are passed through to the request, so OpenRouter fields such as
 * `order`, `sort`, `only`, `ignore`, ... can be set here directly in
 * `settings.json`. An `extra.provider` object (if any) is merged on top of
 * this one, with `extra` winning on conflicts.
 */
export interface OpenRouterProviderConfig {
	/**
	 * Control whether OpenRouter may use providers that may store user data.
	 * - "allow": allow providers which store user data non-transiently
	 *   and may train on it.
	 * - "deny": use only providers which do not collect user data.
	 * When unset, the field is not sent and OpenRouter applies its own default.
	 */
	data_collection?: "allow" | "deny";
	/**
	 * Restrict routing to only ZDR (Zero Data Retention) endpoints. When true,
	 * the request only routes to ZDR endpoints (or Safety Retention endpoints,
	 * unless the account privacy settings are set to ZDR-only).
	 */
	zdr?: boolean;
	/**
	 * Any other OpenRouter routing field (order, sort, only, ignore, require,
	 * ...) is passed through to the request as-is.
	 */
	[key: string]: unknown;
}

/**
 * Supplemental model info from the Hugging Face hub API.
 */
// Deprecated: extra model info was previously fetched from the hub API
export interface HFExtraModelInfo {
	id: string;
	pipeline_tag?: string;
}

/**
 * Response envelope for the router models listing.
 */
export interface HFModelsResponse {
	object: string;
	data: HFModelItem[];
}

/**
 * Thinking configuration for Zai provider
 */
export interface ThinkingConfig {
	type?: string;
}

/**
 * Retry configuration for rate limiting
 */
export interface RetryConfig {
	enabled?: boolean;
	max_attempts?: number;
	interval_ms?: number;
	status_codes?: number[];
}

/** Supports API mode. */
export type HFApiMode = "openai" | "openai-responses" | "ollama" | "anthropic" | "gemini";

/**
 * Custom data part MIME types for vscode.LanguageModelDataPart
 */
export const CustomDataPartMimeTypes = {
	CacheControl: "cache_control",
	StatefulMarker: "stateful_marker",
	ThinkingData: "thinking",
	ContextManagement: "context_management",
	PhaseData: "phase_data",
	Usage: "usage",
} as const;

/**
 * Standard OpenAI token usage details.
 */
export interface TokenUsageDetails {
	cached_tokens: number;
	/**
	 * Tokens written to the prompt cache on this request. Only reported by
	 * providers with explicit cache-write accounting (e.g. OpenRouter); absent
	 * on backends that do not bill cache writes separately.
	 */
	cache_write_tokens?: number;
}

/**
 * Standard OpenAI completion token usage details
 * (reasoning tokens vs. visible tokens).
 */
export interface CompletionTokenUsageDetails {
	reasoning_tokens?: number;
	visible_tokens?: number;
}

/**
 * llama.cpp timing and cache statistics. llama-server emits these in a
 * `timings` object that is a SIBLING of `usage` in the final streamed chunk
 * (only when the corresponding server log flags are enabled). The provider
 * attaches it to the captured usage object. `prompt_n`/`prompt_ms` cover
 * only the non-cached portion of the prompt (the cached prefix is served
 * from the cache).
 */
export interface LlamaTimings {
	prompt_n?: number;
	prompt_ms?: number;
	prompt_per_token_ms?: number;
	prompt_per_second?: number;
	predicted_n?: number;
	predicted_ms?: number;
	predicted_per_token_ms?: number;
	predicted_per_second?: number;
	cache_n?: number;
	cache_lcp_n?: number;
	cache_planned_n?: number;
	cache_reprocessed_n?: number;
	cache_source?: string;
	cache_reason?: string;
	// Speculative decoding (draft model) stats
	draft_n?: number;
	draft_n_accepted?: number;
	// llama.cpp aliases for prompt/completion token counts
	input_tokens?: number;
	output_tokens?: number;
}

/**
 * OpenRouter per-request router metadata.
 *
 * OpenRouter only emits this when the request opts in via the
 * `X-OpenRouter-Metadata: enabled` request header, and even then it is
 * absent on a response-cache replay (OpenRouter strips it from cache hits on
 * purpose, so clients cannot pin behavior on stale routing data). It arrives
 * as a SIBLING of `usage` in the final streamed chunk; the provider attaches
 * it to the captured usage object.
 */
export interface OpenRouterMetadata {
	/** The model slug (or alias) the client sent. */
	requested?: string;
	/** Routing strategy: `direct`, `auto`, `free`, `fallback`, ... */
	strategy?: string;
	/** Edge region that handled the request, when available. */
	region?: string | null;
	/** Human-readable one-liner describing the routing decision. */
	summary?: string;
	/** 1-indexed attempt that succeeded; > 1 means earlier attempts fell back. */
	attempt?: number;
	/** Whether the request used a Bring-Your-Own-Key provider key. */
	is_byok?: boolean;
	/**
	 * Milliseconds from dispatching the upstream request until its response
	 * body ended. Divide the completion token count by this for throughput.
	 * Absent when no upstream request was dispatched.
	 */
	generation_time?: number;
}

/**
 * Standard OpenAI token usage structure.
 *
 * When pointed at a llama.cpp llama-server, the final chunk carries a
 * `timings` object (sibling of `usage`) with llama.cpp-specific timing and
 * cache stats; the provider attaches it to the captured usage object
 * (absent on other backends). Likewise `openrouter` carries OpenRouter's
 * opt-in router metadata (also a sibling of `usage`).
 */
export interface TokenUsage {
	prompt_tokens: number;
	completion_tokens: number;
	total_tokens: number;
	prompt_tokens_details?: TokenUsageDetails;
	completion_tokens_details?: CompletionTokenUsageDetails;
	// llama.cpp timing/cache stats, nested in a `timings` object
	timings?: LlamaTimings;
	// OpenRouter router/timing metadata, nested in an `openrouter` object
	openrouter?: OpenRouterMetadata;
}
