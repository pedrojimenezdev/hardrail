/**
 * LLM provider abstraction. A provider just turns messages into a reply —
 * swapping Anthropic / DeepSeek / OpenAI / a mock is a one-liner. This is the
 * seam that keeps the agent loop testable without a network.
 */
export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  /** On assistant messages: the tool calls the model issued. */
  toolCalls?: ToolCallResult[];
  /** On tool messages: which assistant tool call this answers. */
  toolCallId?: string;
}

export interface ToolCallRequest {
  /** Tool name the model wants to run. */
  name: string;
  /** JSON-encoded arguments (the model may misshape them — tools must not trust). */
  arguments: string;
}

export interface ToolCallResult {
  id: string;
  name: string;
  arguments: string;
}

export interface LLMReply {
  text: string;
  /** Present when the model requested one or more tool calls. */
  toolCalls?: ToolCallResult[];
  /** Number of tokens the call consumed (for budgeting), and the billed cost in
   *  USD when the provider reports it (OpenRouter's `usage.cost`). */
  usage?: { input: number; output: number; cost?: number };
}

export interface LLMCallOptions {
  temperature?: number;
  maxTokens?: number;
  tools?: { name: string; description: string; parameters: unknown }[];
  signal?: AbortSignal;
}

export type LLMStreamEvent =
  | { type: "text_delta"; text: string }
  | { type: "tool_call_delta"; index: number; id?: string; name?: string; argumentsDelta: string }
  | { type: "reply"; reply: LLMReply };

export interface LLM {
  /** Single completion against a message list. */
  complete(messages: ChatMessage[], opts?: LLMCallOptions): Promise<LLMReply>;
  /**
   * Token-by-token text. Optional: a provider (or a test mock) that only does
   * `complete` is still a valid LLM. Yields non-empty text deltas only — tool
   * calls are not streamed, use `complete` when you need them.
   */
  stream?(messages: ChatMessage[], opts?: LLMCallOptions): AsyncIterable<string>;
  /**
   * Structured SSE event stream: yields text deltas, incremental tool call
   * deltas, and a final `reply` event carrying full text, tool calls, and usage.
   */
  streamEvents?(messages: ChatMessage[], opts?: LLMCallOptions): AsyncIterable<LLMStreamEvent>;
}

/** Collect a stream into the single string it would have produced. */
export async function streamToString(stream: AsyncIterable<string>): Promise<string> {
  let out = "";
  for await (const piece of stream) out += piece;
  return out;
}

/** Read a fetch body as an async iterable of byte chunks. Explicit reader loop
 *  rather than `for await (const c of body)` — not every runtime makes a
 *  ReadableStream async-iterable. */
async function* readBody(body: ReadableStream<Uint8Array>): AsyncGenerator<Uint8Array> {
  const reader = body.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      if (value) yield value;
    }
  } finally {
    reader.releaseLock();
  }
}

/**
 * Decode a byte stream into SSE `data:` payloads. Network chunks split lines at
 * arbitrary points, so the tail is buffered until a newline arrives — parsing
 * per-chunk instead is the classic way to lose half a token.
 */
export async function* sseData(chunks: AsyncIterable<Uint8Array | string>): AsyncGenerator<string> {
  const decoder = new TextDecoder();
  let buffer = "";
  for await (const chunk of chunks) {
    buffer += typeof chunk === "string" ? chunk : decoder.decode(chunk, { stream: true });
    let nl: number;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line.startsWith("data:")) yield line.slice(5).trim();
    }
  }
  const tail = buffer.trim();
  if (tail.startsWith("data:")) yield tail.slice(5).trim();
}

function parseJson(payload: string): any {
  try {
    return JSON.parse(payload);
  } catch {
    return undefined;
  }
}

/** OpenAI-compatible SSE → text deltas. Stops at `data: [DONE]`. */
export async function* openAIDeltas(chunks: AsyncIterable<Uint8Array | string>): AsyncGenerator<string> {
  for await (const payload of sseData(chunks)) {
    if (payload === "[DONE]") return;
    const text = parseJson(payload)?.choices?.[0]?.delta?.content;
    if (typeof text === "string" && text.length > 0) yield text;
  }
}

/** Anthropic SSE → text deltas: `content_block_delta` events carrying
 *  `delta.text`. Stops at `message_stop`. */
export async function* anthropicDeltas(chunks: AsyncIterable<Uint8Array | string>): AsyncGenerator<string> {
  for await (const payload of sseData(chunks)) {
    if (payload === "[DONE]") return;
    const event = parseJson(payload);
    if (event?.type === "message_stop") return;
    if (event?.type !== "content_block_delta") continue;
    const text = event.delta?.text;
    if (typeof text === "string" && text.length > 0) yield text;
  }
}

function formatStreamError(prefix: string, errObj: unknown): string {
  if (typeof errObj === "string") return `${prefix}: ${errObj}`;
  if (errObj && typeof errObj === "object") {
    const record = errObj as { message?: unknown; type?: unknown };
    const type = typeof record.type === "string" && record.type ? record.type : undefined;
    const message = typeof record.message === "string" && record.message ? record.message : undefined;
    if (type && message) return `${prefix} (${type}): ${message}`;
    if (message) return `${prefix}: ${message}`;
    if (type) return `${prefix}: ${type}`;
    return `${prefix}: ${JSON.stringify(errObj)}`;
  }
  return `${prefix}: ${String(errObj)}`;
}

/**
 * OpenAI-compatible SSE → structured events: text deltas, incremental tool call
 * deltas, and a final `reply` carrying accumulated text, toolCalls, and usage.
 */
export async function* openAIStreamEvents(
  chunks: AsyncIterable<Uint8Array | string>,
): AsyncGenerator<LLMStreamEvent> {
  let text = "";
  const toolSlots = new Map<number, ToolCallResult>();
  let usage: LLMReply["usage"];

  for await (const payload of sseData(chunks)) {
    if (payload === "[DONE]") break;
    const data = parseJson(payload);
    if (!data) continue;
    if (data.error) {
      throw new Error(formatStreamError("LLM stream error", data.error));
    }

    // With stream_options.include_usage, the final usage chunk often has choices: [].
    if (
      data.usage &&
      typeof data.usage === "object" &&
      (typeof data.usage.prompt_tokens === "number" || typeof data.usage.completion_tokens === "number")
    ) {
      usage = {
        input: data.usage.prompt_tokens ?? 0,
        output: data.usage.completion_tokens ?? 0,
        ...(typeof data.usage.cost === "number" ? { cost: data.usage.cost } : {}),
      };
    }

    const delta = data.choices?.[0]?.delta;
    if (!delta) continue;

    if (typeof delta.content === "string" && delta.content.length > 0) {
      text += delta.content;
      yield { type: "text_delta", text: delta.content };
    }

    if (Array.isArray(delta.tool_calls)) {
      for (const tc of delta.tool_calls) {
        const idx: number = tc.index ?? 0;
        let slot = toolSlots.get(idx);
        if (!slot) {
          slot = { id: "", name: "", arguments: "" };
          toolSlots.set(idx, slot);
        }
        if (tc.id) slot.id = tc.id;
        if (tc.function?.name) slot.name += tc.function.name;
        if (tc.function?.arguments) slot.arguments += tc.function.arguments;
        yield {
          type: "tool_call_delta",
          index: idx,
          ...(tc.id ? { id: tc.id } : {}),
          ...(tc.function?.name ? { name: tc.function.name } : {}),
          argumentsDelta: tc.function?.arguments ?? "",
        };
      }
    }
  }

  const toolCalls = toolSlots.size
    ? [...toolSlots.entries()].sort((a, b) => a[0] - b[0]).map(([, tc]) => tc)
    : undefined;
  const reply: LLMReply = {
    text,
    ...(toolCalls ? { toolCalls } : {}),
    ...(usage ? { usage } : {}),
  };
  yield { type: "reply", reply };
}

/**
 * Anthropic SSE → structured events: text deltas, `tool_use` / `input_json_delta`
 * tool call deltas, and a final `reply` carrying accumulated text, toolCalls, and usage.
 */
export async function* anthropicStreamEvents(
  chunks: AsyncIterable<Uint8Array | string>,
): AsyncGenerator<LLMStreamEvent> {
  let text = "";
  let inputTokens = 0;
  let outputTokens = 0;
  let sawUsage = false;
  const toolEntries: {
    id: string;
    name: string;
    arguments: string;
    initialInput?: Record<string, unknown>;
  }[] = [];
  const blockToToolOrdinal = new Map<number, number>();

  for await (const payload of sseData(chunks)) {
    if (payload === "[DONE]") break;
    const event = parseJson(payload);
    if (!event) continue;
    if (event.type === "error" || event.error) {
      throw new Error(formatStreamError("Anthropic stream error", event.error ?? event));
    }
    if (event.type === "message_stop") break;

    if (event.type === "message_start") {
      if (typeof event.message?.usage?.input_tokens === "number") {
        inputTokens = event.message.usage.input_tokens;
        sawUsage = true;
      }
      continue;
    }

    if (event.type === "content_block_start") {
      if (event.content_block?.type === "tool_use") {
        const toolOrdinal = toolEntries.length;
        const blockIndex = typeof event.index === "number" ? event.index : toolOrdinal;
        const id: string = event.content_block.id ?? "";
        const name: string = event.content_block.name ?? "";
        const rawInput = event.content_block.input;
        const initialInput =
          rawInput && typeof rawInput === "object" && !Array.isArray(rawInput) && Object.keys(rawInput).length > 0
            ? (rawInput as Record<string, unknown>)
            : undefined;
        toolEntries.push({ id, name, arguments: "", initialInput });
        blockToToolOrdinal.set(blockIndex, toolOrdinal);
        yield {
          type: "tool_call_delta",
          index: toolOrdinal,
          id,
          name,
          argumentsDelta: "",
        };
      }
      continue;
    }

    if (event.type === "content_block_delta") {
      if (typeof event.delta?.text === "string" && event.delta.text.length > 0) {
        text += event.delta.text;
        yield { type: "text_delta", text: event.delta.text };
      } else if (event.delta?.type === "input_json_delta" && typeof event.delta.partial_json === "string") {
        const blockIndex = typeof event.index === "number" ? event.index : 0;
        const toolOrdinal = blockToToolOrdinal.get(blockIndex);
        if (toolOrdinal !== undefined) {
          toolEntries[toolOrdinal].arguments += event.delta.partial_json;
          yield {
            type: "tool_call_delta",
            index: toolOrdinal,
            argumentsDelta: event.delta.partial_json,
          };
        }
      }
      continue;
    }

    if (event.type === "message_delta") {
      if (typeof event.usage?.input_tokens === "number") {
        inputTokens = event.usage.input_tokens;
        sawUsage = true;
      }
      if (typeof event.usage?.output_tokens === "number") {
        outputTokens = event.usage.output_tokens;
        sawUsage = true;
      }
    }
  }

  const toolCalls: ToolCallResult[] | undefined = toolEntries.length
    ? toolEntries.map((entry) => ({
        id: entry.id,
        name: entry.name,
        arguments: entry.arguments === "" ? JSON.stringify(entry.initialInput ?? {}) : entry.arguments,
      }))
    : undefined;

  const reply: LLMReply = {
    text,
    ...(toolCalls ? { toolCalls } : {}),
    ...(sawUsage ? { usage: { input: inputTokens, output: outputTokens } } : {}),
  };
  yield { type: "reply", reply };
}

/**
 * Stream structured events from any `LLM`, falling back to `complete` when the
 * provider or mock does not implement `streamEvents`.
 */
export async function* streamLLMReply(
  llm: LLM,
  messages: ChatMessage[],
  opts?: LLMCallOptions,
): AsyncGenerator<LLMStreamEvent> {
  if (llm.streamEvents) {
    let text = "";
    let sawReply = false;
    for await (const event of llm.streamEvents(messages, opts)) {
      if (event.type === "text_delta") text += event.text;
      if (event.type === "reply") sawReply = true;
      yield event;
    }
    if (!sawReply) yield { type: "reply", reply: { text } };
    return;
  }

  const reply = await llm.complete(messages, opts);
  if (reply.text) yield { type: "text_delta", text: reply.text };
  yield { type: "reply", reply };
}

/** A fetch-based client for the OpenAI-compatible chat completions API
 *  (DeepSeek, OpenRouter, vLLM, and OpenAI itself all speak this). */
export function createOpenAICompatible(opts: {
  baseUrl: string;
  apiKey: string;
  model: string;
}): LLM {
  const endpoint = `${opts.baseUrl.replace(/\/+$/, "")}/chat/completions`;
  const headers = { "content-type": "application/json", authorization: `Bearer ${opts.apiKey}` };

  // Serialize into the OpenAI-compatible wire format: assistant messages
  // carry `tool_calls`, tool messages carry `tool_call_id`. Dropping the
  // ids is what makes real providers reject the turn.
  const toWire = (messages: ChatMessage[]) =>
    messages.map((m) => {
      if (m.role === "assistant" && m.toolCalls?.length) {
        return {
          role: "assistant",
          content: m.content || null,
          tool_calls: m.toolCalls.map((tc) => ({
            id: tc.id,
            type: "function",
            function: { name: tc.name, arguments: tc.arguments },
          })),
        };
      }
      if (m.role === "tool") {
        return { role: "tool", tool_call_id: m.toolCallId ?? "", content: m.content };
      }
      return { role: m.role, content: m.content };
    });

  const buildBody = (messages: ChatMessage[], o?: LLMCallOptions) => {
    const body: Record<string, unknown> = {
      model: opts.model,
      messages: toWire(messages),
      temperature: o?.temperature ?? 0.2,
      max_tokens: o?.maxTokens ?? 1024,
    };
    if (o?.tools?.length) {
      body.tools = o.tools.map((t) => ({
        type: "function",
        function: { name: t.name, description: t.description, parameters: t.parameters },
      }));
    }
    return body;
  };

  const openStream = async (body: Record<string, unknown>, signal?: AbortSignal) => {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { ...headers, accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) {
      throw new Error(`LLM HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
    }
    if (!res.body) throw new Error("LLM stream: response had no body");
    return readBody(res.body);
  };

  return {
    async complete(messages, o) {
      const res = await fetch(endpoint, {
        method: "POST",
        headers,
        body: JSON.stringify(buildBody(messages, o)),
        signal: o?.signal,
      });
      if (!res.ok) {
        throw new Error(`LLM HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
      }
      const data = (await res.json()) as {
        choices: { message: { content?: string; tool_calls?: { id: string; function: { name: string; arguments: string } }[] } }[];
        usage?: { prompt_tokens: number; completion_tokens: number; cost?: number };
      };
      const choice = data.choices[0];
      return {
        text: choice?.message?.content ?? "",
        toolCalls: choice?.message?.tool_calls?.map((tc) => ({
          id: tc.id,
          name: tc.function.name,
          arguments: tc.function.arguments,
        })),
        usage: data.usage
          ? {
              input: data.usage.prompt_tokens,
              output: data.usage.completion_tokens,
              ...(typeof data.usage.cost === "number" ? { cost: data.usage.cost } : {}),
            }
          : undefined,
      };
    },

    async *stream(messages, o) {
      yield* openAIDeltas(await openStream({ ...buildBody(messages, o), stream: true }, o?.signal));
    },

    async *streamEvents(messages, o) {
      yield* openAIStreamEvents(
        await openStream(
          { ...buildBody(messages, o), stream: true, stream_options: { include_usage: true } },
          o?.signal,
        ),
      );
    },
  };
}

interface AnthropicBlock {
  type: string;
  text?: string;
  id?: string;
  name?: string;
  input?: unknown;
  /** On tool_result blocks: which tool_use block this answers. */
  tool_use_id?: string;
  /** On tool_result blocks: the serialized tool outcome. */
  content?: string;
}

interface AnthropicMessage {
  role: "user" | "assistant";
  content: string | AnthropicBlock[];
}

/** Anthropic takes tool arguments as a JSON *object*, not the JSON string the
 *  OpenAI wire format uses. A misshapen string becomes `{}` rather than a
 *  request the API will reject outright. */
function toolInput(rawArguments: string): Record<string, unknown> {
  try {
    const parsed = JSON.parse(rawArguments || "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

/** Translate the shared ChatMessage history into Anthropic's block format:
 *  assistant tool calls become `tool_use` blocks, and tool results become
 *  `tool_result` blocks on a user turn. Dropping either half is what makes the
 *  API reject the next turn with "unexpected tool_use id". */
export function toAnthropicMessages(messages: ChatMessage[]): AnthropicMessage[] {
  const out: AnthropicMessage[] = [];
  for (const m of messages) {
    if (m.role === "system") continue;

    if (m.role === "tool") {
      const block: AnthropicBlock = {
        type: "tool_result",
        tool_use_id: m.toolCallId ?? "",
        content: m.content,
      };
      // Every tool_result answering one assistant turn must ride in a single
      // user message, so append to the block list already being built.
      const prev = out[out.length - 1];
      if (prev && prev.role === "user" && Array.isArray(prev.content)) {
        prev.content.push(block);
      } else {
        out.push({ role: "user", content: [block] });
      }
      continue;
    }

    if (m.role === "assistant" && m.toolCalls?.length) {
      const content: AnthropicBlock[] = [];
      if (m.content) content.push({ type: "text", text: m.content });
      for (const tc of m.toolCalls) {
        content.push({ type: "tool_use", id: tc.id, name: tc.name, input: toolInput(tc.arguments) });
      }
      out.push({ role: "assistant", content });
      continue;
    }

    // Anthropic rejects empty-string content, so skip a contentless turn.
    if (!m.content) continue;
    out.push({ role: m.role as "user" | "assistant", content: m.content });
  }
  return out;
}

function anthropicToolCalls(content: AnthropicBlock[]): ToolCallResult[] | undefined {
  const uses = content.filter((c) => c.type === "tool_use");
  if (!uses.length) return undefined;
  return uses.map((c) => ({
    id: c.id ?? "",
    name: c.name ?? "",
    arguments: JSON.stringify(c.input ?? {}),
  }));
}

/** Fetch client for the Anthropic Messages API. */
export function createAnthropic(opts: { apiKey: string; model: string }): LLM {
  const endpoint = "https://api.anthropic.com/v1/messages";
  const headers = {
    "x-api-key": opts.apiKey,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
  };

  const buildBody = (messages: ChatMessage[], o?: LLMCallOptions) => {
    const system = messages.filter((m) => m.role === "system").map((m) => m.content).join("\n");
    const body: Record<string, unknown> = {
      model: opts.model,
      max_tokens: o?.maxTokens ?? 1024,
      system: system || undefined,
      messages: toAnthropicMessages(messages),
    };
    if (o?.temperature !== undefined) body.temperature = o.temperature;
    if (o?.tools?.length) {
      body.tools = o.tools.map((t) => ({ name: t.name, description: t.description, input_schema: t.parameters }));
    }
    return body;
  };

  const openStream = async (body: Record<string, unknown>, signal?: AbortSignal) => {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { ...headers, accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) {
      throw new Error(`Anthropic HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
    }
    if (!res.body) throw new Error("Anthropic stream: response had no body");
    return readBody(res.body);
  };

  return {
    async complete(messages, o) {
      const res = await fetch(endpoint, {
        method: "POST",
        headers,
        body: JSON.stringify(buildBody(messages, o)),
        signal: o?.signal,
      });
      if (!res.ok) {
        throw new Error(`Anthropic HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
      }
      const data = (await res.json()) as {
        content: AnthropicBlock[];
        usage?: { input_tokens: number; output_tokens: number };
      };
      const content = data.content ?? [];
      return {
        text: content.filter((c) => c.type === "text").map((c) => c.text ?? "").join(""),
        toolCalls: anthropicToolCalls(content),
        usage: data.usage
          ? { input: data.usage.input_tokens, output: data.usage.output_tokens }
          : undefined,
      };
    },

    async *stream(messages, o) {
      yield* anthropicDeltas(await openStream({ ...buildBody(messages, o), stream: true }, o?.signal));
    },

    async *streamEvents(messages, o) {
      yield* anthropicStreamEvents(await openStream({ ...buildBody(messages, o), stream: true }, o?.signal));
    },
  };
}
