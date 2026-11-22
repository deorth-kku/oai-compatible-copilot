import * as vscode from "vscode";
import {
	CancellationToken,
	LanguageModelChatRequestMessage,
	ProvideLanguageModelChatResponseOptions,
	LanguageModelResponsePart2,
	Progress,
} from "vscode";

import type {
	HFModelItem,
	TokenUsage,
	LlamaTimings,
	OpenRouterMetadata,
	ModelConversionConfig,
} from "../types";
import {
	getConfiguredReasoningEffort,
	getModelDefaultReasoningEffort,
	isReasoningEffortPickerEnabled,
} from "../modelConfiguration";

import type {
	OpenAIChatMessage,
	OpenAIToolCall,
	ChatMessageContent,
	ReasoningDetail,
	ReasoningSummaryDetail,
	ReasoningTextDetail,
} from "./openaiTypes";

import {
	isImageMimeType,
	createDataUrl,
	isToolResultPart,
	extractToolResultMedia,
	convertToolsToOpenAI,
	mapRole,
} from "../utils";

import { CommonApi } from "../commonApi";
import { logger } from "../logger";
import { parseLlamaSpeed, type LlamaSpeedState } from "../llamaSpeed";

export class OpenaiApi extends CommonApi<OpenAIChatMessage, Record<string, unknown>> {
	/**
	 * Optional callback receiving live llama.cpp PP/TG speed state parsed from
	 * streamed chunks. Set by the provider; undefined when not wired up.
	 */
	onSpeedUpdate?: (state: LlamaSpeedState) => void;

	/**
	 * Optional callback receiving the first streamed completion id (PP phase).
	 * Set by the provider, which captures the id and registers the stream for
	 * real-time reasoning control only once TG starts (via onSpeedUpdate) —
	 * during PP reasoning has not begun, so the stream must not be
	 * controllable yet.
	 */
	onCompletionId?: (completionId: string) => void;

	/**
	 * Optional callback fired exactly once when the answer has begun — i.e. the
	 * first delta carrying `content` (non-think text) or `tool_calls`. By then
	 * reasoning is over, so the provider uses it to clear the reasoning-control
	 * registration early instead of waiting for the stream to finish.
	 */	onReasoningEnd?: () => void;

	/**
	 * Optional callback fired exactly once when the FIRST streamed SSE data
	 * chunk has been parsed. By then the backend is definitely processing the
	 * request — for llama.cpp the assigned slot is occupied and no longer
	 * selectable as idle — so the provider uses it to release the disk-KV slot
	 * lock (see `HuggingFaceChatModelProvider`).
	 */
	onFirstChunk?: () => void;

	/** The completion id captured from the first streamed response object. */
	private _completionId: string | undefined;

	/** Guards `onReasoningEnd` so it fires exactly once per stream. */
	private _reasoningEndFired = false;

	/** Guards `onFirstChunk` so it fires exactly once per stream. */
	private _firstChunkFired = false;

	/** The completion id captured from the stream (undefined until received). */
	getCompletionId(): string | undefined {
		return this._completionId;
	}

	/**
	 * The slot id the llama.cpp server actually used for this request, captured
	 * from the `__verbose.id_slot` field of the final (finish_reason) SSE chunk.
	 * Only set when the request was sent with `verbose: true` to a llama.cpp
	 * backend; undefined when not captured (e.g. stream cancelled early).
	 */
	private _llamaIdSlot: number | undefined;

	/** The slot id the server used for this request (see `_llamaIdSlot`). */
	getLlamaIdSlot(): number | undefined {
		return this._llamaIdSlot;
	}

	constructor(modelId: string) {
		super(modelId);
	}

	/**
	 * Convert VS Code chat request messages into OpenAI-compatible message objects.
	 * @param messages The VS Code chat messages to convert.
	 * @param modelConfig model configuration that may affect message conversion.
	 * @returns OpenAI-compatible messages array.
	 */
	convertMessages(
		messages: readonly LanguageModelChatRequestMessage[],
		modelConfig: ModelConversionConfig
	): OpenAIChatMessage[] {
		const out: OpenAIChatMessage[] = [];
		for (const m of messages) {
			const role = mapRole(m);
			const textParts: string[] = [];
			const imageParts: vscode.LanguageModelDataPart[] = [];
			const toolCalls: OpenAIToolCall[] = [];
			const toolResults: { callId: string; content: string; images: vscode.LanguageModelDataPart[] }[] = [];
			const reasoningParts: string[] = [];

			for (const part of m.content ?? []) {
				if (part instanceof vscode.LanguageModelTextPart) {
					textParts.push(part.value);
				} else if (part instanceof vscode.LanguageModelDataPart && isImageMimeType(part.mimeType)) {
					imageParts.push(part);
				} else if (part instanceof vscode.LanguageModelToolCallPart) {
					const id = part.callId || `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
					let args = "{}";
					try {
						args = JSON.stringify(part.input ?? {});
					} catch {
						args = "{}";
					}
					toolCalls.push({ id, type: "function", function: { name: part.name, arguments: args } });
				} else if (isToolResultPart(part)) {
					const callId = (part as { callId?: string }).callId ?? "";
					const { text, images } = extractToolResultMedia(part as { content?: ReadonlyArray<unknown> });
					toolResults.push({ callId, content: text, images });
				} else if (part instanceof vscode.LanguageModelThinkingPart) {
					const content = Array.isArray(part.value) ? part.value.join("") : part.value;
					reasoningParts.push(content);
				}
			}

			const joinedText = textParts.join("").trim();
			const joinedThinking = reasoningParts.join("").trim();

			// process assistant message
			if (role === "assistant") {
				const assistantMessage: OpenAIChatMessage = {
					role: "assistant",
				};

				if (joinedText) {
					assistantMessage.content = joinedText;
				}

				if (modelConfig.includeReasoningInRequest) {
					// Prefer the longer of the round-tripped thinking and the cached
					// full trace. Copilot Chat may round-trip only a fragment of the
					// previous turn's thinking into history (e.g. "."), so the cached
					// full trace is often more complete. Key by this turn's content
					// hash (text + tool calls) so replay survives context compression
					// and stays model-agnostic.
					const turnKey = CommonApi.computeTurnHashFromParts(m.content ?? []);
					const cached = turnKey ? this.getCachedReasoning(turnKey) : undefined;
					const reasoning =
						joinedThinking && cached
							? joinedThinking.length >= cached.length
								? joinedThinking
								: cached
							: joinedThinking || cached;
					if (reasoning) {
						assistantMessage.reasoning_content = reasoning;
					}
				}

				if (toolCalls.length > 0) {
					assistantMessage.tool_calls = toolCalls;
				}

				if (assistantMessage.content || assistantMessage.reasoning_content || assistantMessage.tool_calls) {
					out.push(assistantMessage);
				}
			}

			// process tool result messages
			for (const tr of toolResults) {
				out.push({ role: "tool", tool_call_id: tr.callId, content: tr.content || "" });
				// OpenAI chat completions only allow images in `user` role messages,
				// so a tool result's images are forwarded as a separate `user` message
				// when the model supports vision. Without this, the base64 would have
				// been dumped into the tool result text content.
				if (tr.images.length > 0 && modelConfig.vision) {
					const contentArray: ChatMessageContent[] = [
						{
							type: "text",
							text: `[tool result images for tool_call_id=${tr.callId}]`,
						},
					];
					for (const imagePart of tr.images) {
						contentArray.push({
							type: "image_url",
							image_url: { url: createDataUrl(imagePart) },
						});
					}
					out.push({ role: "user", content: contentArray });
				}
			}

			// process user messages
			if (role === "user") {
				if (imageParts.length > 0) {
					// multi-modal message
					const contentArray: ChatMessageContent[] = [];

					if (joinedText) {
						contentArray.push({
							type: "text",
							text: joinedText,
						});
					}

					for (const imagePart of imageParts) {
						const dataUrl = createDataUrl(imagePart);
						contentArray.push({
							type: "image_url",
							image_url: {
								url: dataUrl,
							},
						});
					}
					out.push({ role, content: contentArray });
				} else {
					// text-only message
					if (joinedText) {
						out.push({ role, content: joinedText });
					}
				}
			}

			// process system messages
			if (role === "system" && joinedText) {
				out.push({ role, content: joinedText });
			}
		}
		return out;
	}

	prepareRequestBody(
		rb: Record<string, unknown>,
		um: HFModelItem | undefined,
		options?: ProvideLanguageModelChatResponseOptions
	): Record<string, unknown> {
		// temperature
		if (um?.temperature !== undefined && um.temperature !== null) {
			rb.temperature = um.temperature;
		}

		// top_p
		if (um?.top_p !== undefined && um.top_p !== null) {
			rb.top_p = um.top_p;
		}

		// max_tokens / max_completion_tokens (mutually exclusive)
		// max_completion_tokens takes precedence (newer OpenAI standard for reasoning models)
		if (um?.max_completion_tokens !== undefined) {
			rb.max_completion_tokens = um.max_completion_tokens;
		} else if (um?.max_tokens !== undefined) {
			rb.max_tokens = um.max_tokens;
		}

		// OpenAI reasoning configuration
		if (isReasoningEffortPickerEnabled(um)) {
			const effort = getConfiguredReasoningEffort(options, getModelDefaultReasoningEffort(um));
			// "none" disables reasoning by passing the literal string "none".
			rb.reasoning_effort = effort === "none" ? "none" : effort;
		} else if (um?.reasoning_effort !== undefined) {
			rb.reasoning_effort = um.reasoning_effort;
		}

		// enable_thinking (non-OpenRouter only)
		const enableThinking = um?.enable_thinking;
		if (enableThinking !== undefined) {
			rb.enable_thinking = enableThinking;

			if (um?.thinking_budget !== undefined) {
				rb.thinking_budget = um.thinking_budget;
			}
		}

		// thinking (Zai provider)
		if (um?.thinking?.type !== undefined) {
			rb.thinking = {
				type: um.thinking.type,
			};
		}

		// OpenRouter reasoning configuration (gated on the dedicated optimization type).
		if (um?.optimization === "openrouter") {
			// When the picker selects "none", disable OpenRouter reasoning entirely
			// by setting `enabled: false` and skipping `reasoning.effort`.
			const uiEffort = isReasoningEffortPickerEnabled(um) ? getConfiguredReasoningEffort(options) : undefined;
			if (uiEffort === "none") {
				rb.reasoning = { enabled: false };
			} else {
				const reasoningObj: Record<string, unknown> = {};
				// effort: picker selection takes precedence, else the model's
				// configured `reasoning_effort` (basic setting, reused here).
				const effort = uiEffort ?? um.reasoning_effort;
				// budget: reuse the basic `thinking_budget` setting (default 2000).
				const maxTokensReasoning = um.thinking_budget ?? 2000;
				if (effort && effort !== "auto") {
					reasoningObj.effort = effort;
				} else {
					// If auto or unspecified, use max_tokens (Anthropic-style fallback)
					reasoningObj.max_tokens = maxTokensReasoning;
				}
				// `exclude` is the only OpenRouter-unique reasoning parameter.
				if (um.reasoning?.exclude !== undefined) {
					reasoningObj.exclude = um.reasoning.exclude;
				}
				rb.reasoning = reasoningObj;
			}
		}

		// OpenRouter `provider` routing preferences (data retention etc.),
		// sent as the top-level `provider` object on OpenRouter requests.
		// Gated on the dedicated optimization type so non-OpenRouter backends
		// never receive the field. All keys are passed through so
		// hand-written routing fields (order, sort, only, ...) survive.
		// When unset (or empty), no `provider` field is sent at all (old behavior).
		if (um?.optimization === "openrouter" && um.providerRouting && Object.keys(um.providerRouting).length > 0) {
			rb.provider = { ...um.providerRouting };
		}

		// stop
		if (options?.modelOptions) {
			const mo = options.modelOptions as Record<string, unknown>;
			if (typeof mo.stop === "string" || Array.isArray(mo.stop)) {
				rb.stop = mo.stop;
			}
		}

		// tools
		const toolConfig = convertToolsToOpenAI(options);
		if (toolConfig.tools) {
			rb.tools = toolConfig.tools;
		}
		if (toolConfig.tool_choice) {
			rb.tool_choice = toolConfig.tool_choice;
		}

		// Configure user-defined additional parameters
		if (um?.top_k !== undefined) {
			rb.top_k = um.top_k;
		}
		if (um?.min_p !== undefined) {
			rb.min_p = um.min_p;
		}
		if (um?.frequency_penalty !== undefined) {
			rb.frequency_penalty = um.frequency_penalty;
		}
		if (um?.presence_penalty !== undefined) {
			rb.presence_penalty = um.presence_penalty;
		}
		if (um?.repetition_penalty !== undefined) {
			rb.repetition_penalty = um.repetition_penalty;
		}

		// llama.cpp extension flags (only sent when the model is dedicated to llama.cpp):
		// request live prompt_progress (PP phase) and per-chunk timings (TG phase).
		if (um?.optimization === "llama.cpp") {
			rb.return_progress = true;
			rb.timings_per_token = true;
			if (um.reasoning_control === true) {
				rb.reasoning_control = true;
			}
			// llama.cpp exposes the thinking budget as the top-level
			// `reasoning_budget_tokens` field (reuses the basic `thinking_budget` setting).
			if (um.thinking_budget !== undefined) {
				rb.reasoning_budget_tokens = um.thinking_budget;
			}
		}

		// Process extra configuration parameters
		if (um?.extra && typeof um.extra === "object") {
			// Add all extra parameters directly to the request body
			for (const [key, value] of Object.entries(um.extra)) {
				if (value !== undefined) {
					if (key === "tools" && Array.isArray(value) && Array.isArray(rb.tools)) {
						rb.tools = [...rb.tools, ...value];
					} else if (
						key === "provider" &&
						value !== null &&
						typeof value === "object" &&
						!Array.isArray(value) &&
						rb.provider !== null &&
						typeof rb.provider === "object" &&
						!Array.isArray(rb.provider)
					) {
						// Merge so routing preferences from `providerRouting`
						// survive; `extra` wins on conflicting keys.
						rb.provider = { ...(rb.provider as Record<string, unknown>), ...(value as Record<string, unknown>) };
					} else {
						rb[key] = value;
					}
				}
			}
		}

		return rb;
	}

	/**
	 * Read and parse the HF Router streaming (SSE-like) response and report parts.
	 * @param responseBody The readable stream body.
	 * @param progress Progress reporter for streamed parts.
	 * @param token Cancellation token.
	 */
	async processStreamingResponse(
		responseBody: ReadableStream<Uint8Array>,
		progress: Progress<LanguageModelResponsePart2>,
		token: CancellationToken
	): Promise<void> {
		const modelId = this._modelId;
		this.beginReasoningCapture();
		// Wrap the progress reporter so the assistant parts reported to VS Code
		// (text + tool calls, in emit order) are recorded for the turn's content
		// hash. Capturing at the report boundary guarantees the hash matches what
		// VS Code stores in history (readFile parameter adjustments, the
		// begin-tool-calls whitespace hint, XML think splits, etc. are all
		// included).
		const outerProgress = progress;
		progress = {
			report: (part) => {
				if (part instanceof vscode.LanguageModelTextPart || part instanceof vscode.LanguageModelToolCallPart) {
					this._turnAssistantParts.push(part);
				}
				outerProgress.report(part);
			},
		};
		this._completionId = undefined;
		this._llamaIdSlot = undefined;
		this._reasoningEndFired = false;
		this._firstChunkFired = false;
		logger.debug("openai.stream.start", { modelId });

		const reader = responseBody.getReader();
		const decoder = new TextDecoder();
		let buffer = "";

		try {
			while (true) {
				if (token.isCancellationRequested) {
					break;
				}

				const { done, value } = await reader.read();
				if (done) {
					break;
				}

				buffer += decoder.decode(value, { stream: true });
				const lines = buffer.split("\n");
				buffer = lines.pop() || "";

				for (const line of lines) {
					if (!line.startsWith("data:")) {
						continue;
					}
					const data = line.slice(5).trim();
					logger.debug("openai.stream.chunk", { modelId, data });
					if (data === "[DONE]") {
						// Do not throw on [DONE]; any incomplete/empty buffers are ignored.
						await this.flushToolCallBuffers(progress, /*throwOnInvalid*/ false);
						continue;
					}

					try {
						const parsed = JSON.parse(data);
						if (!this._firstChunkFired) {
							this._firstChunkFired = true;
							try {
								this.onFirstChunk?.();
							} catch (e) {
								console.error("[OpenAI Provider] First chunk callback failed:", e);
								logger.error("openai.stream.firstChunkCallback.error", {
									modelId,
									error: e instanceof Error ? e.message : String(e),
								});
							}
						}
						if (!this._completionId && typeof parsed.id === "string" && parsed.id.trim().length > 0) {
							this._completionId = parsed.id;
							try {
								this.onCompletionId?.(parsed.id);
							} catch (e) {
								console.error("[OpenAI Provider] Completion id callback failed:", e);
								logger.error("openai.stream.completionIdCallback.error", {
									modelId,
									error: e instanceof Error ? e.message : String(e),
								});
							}
						}
						// Capture usage from the final chunk (stream_options.include_usage)
						if (parsed.usage && typeof parsed.usage === "object") {
							const usage = parsed.usage as TokenUsage;
							// llama-server emits `timings` as a SIBLING of `usage` in the
							// final chunk (not nested inside it); attach it to the usage
							// object so the status bar report can render it.
							if (parsed.timings && typeof parsed.timings === "object") {
								usage.timings = parsed.timings as LlamaTimings;
							}
							// OpenRouter does the same with `openrouter_metadata` on the
							// final chunk, but only when the request opted in via the
							// `X-OpenRouter-Metadata: enabled` header.
							if (parsed.openrouter_metadata && typeof parsed.openrouter_metadata === "object") {
								usage.openrouter = parsed.openrouter_metadata as OpenRouterMetadata;
							}
							this._usage = usage;
							logger.debug("usage.capture", { modelId: this._modelId, usage: this._usage });
						}
						// Capture the llama.cpp slot id from the `__verbose` field of the
						// final (finish_reason) chunk — needed for disk KV cache save.
						// Absent on other backends and when `verbose` is not requested.
						const verbose = parsed.__verbose as Record<string, unknown> | undefined;
						if (verbose && typeof verbose.id_slot === "number") {
							this._llamaIdSlot = verbose.id_slot;
						}
						// Capture optional llama.cpp speed fields (absent on other backends)
						const speed = parseLlamaSpeed(parsed);
						if (speed) {
							this.onSpeedUpdate?.(speed);
						}
						await this.processDelta(parsed, progress);
					} catch (e) {
						console.error("[OpenAI Provider] Failed to parse SSE chunk:", e, "data:", data);
						logger.error("openai.stream.chunk.error", {
							modelId,
							error: e instanceof Error ? e.message : String(e),
							data,
						});
					}
				}
			}
			logger.debug("openai.stream.done", { modelId });
		} catch (e) {
			// If the request was aborted (user clicked Stop), swallow the error so
			// it isn't surfaced as a failed request; cancellation is expected.
			if (token.isCancellationRequested || (e instanceof Error && e.name === "AbortError")) {
				logger.debug("openai.stream.aborted", { modelId });
				return;
			}
			console.error("[OpenAI Provider] Streaming response error:", e);
			logger.error("openai.stream.error", { modelId, error: e instanceof Error ? e.message : String(e) });
			throw e;
		} finally {
			reader.releaseLock();
			// If there's an active thinking sequence, end it first (this also
			// flushes the last thinking chunk into the per-turn accumulator).
			this.reportEndThinking(progress);
			// Persist this turn's reasoning under its content hash.
			this.endTurnCapture();
			// Report accumulated usage for the Context Window widget
			this.reportUsage(progress);
		}
	}

	/**
	 * Handle a single streamed delta chunk, emitting text and tool call parts.
	 * @param delta Parsed SSE chunk from the Router.
	 * @param progress Progress reporter for parts.
	 */
	private async processDelta(
		delta: Record<string, unknown>,
		progress: Progress<LanguageModelResponsePart2>
	): Promise<boolean> {
		let emitted = false;
		// True once the answer has begun (first real text or tool call) — used
		// to fire `onReasoningEnd` exactly once, since reasoning is over by then.
		let answerStarted = false;
		const choice = (delta.choices as Record<string, unknown>[] | undefined)?.[0];
		if (!choice) {
			return false;
		}

		const deltaObj = choice.delta as Record<string, unknown> | undefined;

		// Process thinking content first (before regular text content)
		try {
			let maybeThinking =
				(choice as Record<string, unknown> | undefined)?.thinking ??
				(deltaObj as Record<string, unknown> | undefined)?.thinking ??
				(deltaObj as Record<string, unknown> | undefined)?.reasoning ??
				(deltaObj as Record<string, unknown> | undefined)?.reasoning_content;

			// OpenRouter/Claude reasoning_details array handling (new)
			const maybeReasoningDetails =
				(deltaObj as Record<string, unknown>)?.reasoning_details ??
				(choice as Record<string, unknown>)?.reasoning_details;
			if (maybeReasoningDetails && Array.isArray(maybeReasoningDetails) && maybeReasoningDetails.length > 0) {
				// Prioritize details array over simple reasoning
				const details: Array<ReasoningDetail> = maybeReasoningDetails as Array<ReasoningDetail>;
				// Sort by index to preserve order (in case out-of-order chunks)
				const sortedDetails = details.sort((a, b) => (a.index ?? 0) - (b.index ?? 0));

				for (const detail of sortedDetails) {
					let extractedText = "";
					if (detail.type === "reasoning.summary") {
						extractedText = (detail as ReasoningSummaryDetail).summary;
					} else if (detail.type === "reasoning.text") {
						extractedText = (detail as ReasoningTextDetail).text;
					} else if (detail.type === "reasoning.encrypted") {
						extractedText = "[REDACTED]"; // As per docs
					} else {
						extractedText = JSON.stringify(detail); // Fallback for unknown
					}

					if (extractedText) {
						this.bufferThinkingContent(extractedText, progress);
						emitted = true;
					}
				}
				maybeThinking = null; // Skip simple thinking if details present
			}

			// Fallback to simple thinking if no details
			if (maybeThinking !== undefined && maybeThinking !== null) {
				let text = "";
				// let metadata: Record<string, unknown> | undefined;
				if (maybeThinking && typeof maybeThinking === "object") {
					const mt = maybeThinking as Record<string, unknown>;
					text = typeof mt["text"] === "string" ? (mt["text"] as string) : JSON.stringify(mt);
					// metadata = mt["metadata"] ? (mt["metadata"] as Record<string, unknown>) : undefined;
				} else if (typeof maybeThinking === "string") {
					text = maybeThinking;
				}
				if (text) {
					this.bufferThinkingContent(text, progress);
					emitted = true;
				}
			}
		} catch (e) {
			console.error("[OAI Compatible Model Provider] Failed to process thinking/reasoning_details:", e);
		}

		if (deltaObj?.content) {
			const content = String(deltaObj.content);

			// Process XML think blocks or text content (mutually exclusive)
			const xmlRes = this.processXmlThinkBlocks(content, progress);
			if (xmlRes.emittedAny) {
				emitted = true;
			} else {
				// If there's an active thinking sequence, end it first
				this.reportEndThinking(progress);

				// Only process text content if no XML think blocks were emitted
				const res = this.processTextContent(content, progress);
				if (res.emittedAny) {
					this._hasEmittedAssistantText = true;
					emitted = true;
					// Real (non-think) text: the answer has begun.
					answerStarted = true;
				}
			}
		}

		if (deltaObj?.tool_calls) {
			// If there's an active thinking sequence, end it first
			this.reportEndThinking(progress);
			// Tool calls can only start after reasoning is over.
			answerStarted = true;

			const toolCalls = deltaObj.tool_calls as Array<Record<string, unknown>>;

			// SSEProcessor-like: if first tool call appears after text, emit a whitespace
			// to ensure any UI buffers/linkifiers are flushed without adding visible noise.
			if (!this._emittedBeginToolCallsHint && this._hasEmittedAssistantText && toolCalls.length > 0) {
				progress.report(new vscode.LanguageModelTextPart(" "));
				this._emittedBeginToolCallsHint = true;
			}

			for (const tc of toolCalls) {
				const idx = (tc.index as number) ?? 0;
				// Ignore any further deltas for an index we've already completed
				if (this._completedToolCallIndices.has(idx)) {
					continue;
				}
				const buf = this._toolCallBuffers.get(idx) ?? { args: "" };
				if (tc.id && typeof tc.id === "string") {
					buf.id = tc.id as string;
				}
				const func = tc.function as Record<string, unknown> | undefined;
				if (func?.name && typeof func.name === "string") {
					buf.name = func.name as string;
				}
				if (typeof func?.arguments === "string") {
					buf.args += func.arguments as string;
				}
				this._toolCallBuffers.set(idx, buf);

				// Emit immediately once arguments become valid JSON to avoid perceived hanging
				await this.tryEmitBufferedToolCall(idx, progress);
			}
		}

		const finish = (choice.finish_reason as string | undefined) ?? undefined;
		if (finish === "tool_calls" || finish === "stop") {
			// On both 'tool_calls' and 'stop', emit any buffered calls and throw on invalid JSON
			await this.flushToolCallBuffers(progress, /*throwOnInvalid*/ true);
		}

		// Reasoning is over once the answer begins: notify the provider (once) so
		// it can clear the reasoning-control registration without waiting for the
		// stream to finish.
		if (answerStarted && !this._reasoningEndFired) {
			this._reasoningEndFired = true;
			try {
				this.onReasoningEnd?.();
			} catch (e) {
				console.error("[OpenAI Provider] Reasoning end callback failed:", e);
				logger.error("openai.stream.reasoningEndCallback.error", {
					modelId: this._modelId,
					error: e instanceof Error ? e.message : String(e),
				});
			}
		}
		return emitted;
	}

	async *createMessage(
		model: HFModelItem,
		systemPrompt: string,
		messages: { role: string; content: string }[],
		baseUrl: string,
		apiKey: string
	): AsyncGenerator<{ type: "text"; text: string }> {
		// Combine system prompt with first user message or as separate system message
		const openaiMessages = [...messages];
		if (systemPrompt) {
			openaiMessages.unshift({ role: "system", content: systemPrompt });
		}

		let requestBody: Record<string, unknown> = {
			model: model.id,
			messages: openaiMessages,
			stream: true,
		};
		requestBody = this.prepareRequestBody(requestBody, model, undefined);

		const headers = CommonApi.prepareHeaders(apiKey, model.apiMode ?? "openai", model.headers);

		const url = `${baseUrl.replace(/\/+$/, "")}/chat/completions`;

		// Make the API request
		const response = await fetch(url, {
			method: "POST",
			headers,
			body: JSON.stringify(requestBody),
		});

		if (!response.ok) {
			const errorText = await response.text();
			throw new Error(`OpenAI API request failed: [${response.status}] ${response.statusText}\n${errorText}`);
		}

		if (!response.body) {
			throw new Error("No response body from OpenAI API");
		}

		// Process the response
		const reader = response.body.getReader();
		const decoder = new TextDecoder();
		let buffer = "";

		try {
			while (true) {
				const { done, value } = await reader.read();
				if (done) {
					break;
				}

				buffer += decoder.decode(value, { stream: true });
				const lines = buffer.split("\n");
				buffer = lines.pop() || "";

				for (const line of lines) {
					if (!line.startsWith("data:")) {
						continue;
					}
					const data = line.slice(5).trim();
					if (data === "[DONE]") {
						continue;
					}

					try {
						const parsed = JSON.parse(data);

						// OpenAI-compatible streaming response
						const choice = (parsed.choices as Record<string, unknown>[] | undefined)?.[0];
						if (!choice) {
							continue;
						}

						const deltaObj = choice.delta as Record<string, unknown> | undefined;
						if (deltaObj?.content) {
							const content = String(deltaObj.content);
							yield { type: "text", text: content };
						}
						// Handle finish reason
						if (choice.finish_reason) {
							break;
						}
					} catch (e) {
						console.error("[OpenAI Provider] Failed to parse SSE chunk:", e, "data:", data);
					}
				}
			}
		} finally {
			reader.releaseLock();
		}
	}
}
