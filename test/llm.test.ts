import { test } from "node:test";
import assert from "node:assert/strict";
import { createAnthropic, createOpenAICompatible, toAnthropicMessages } from "../src/llm.ts";
import type { ChatMessage, LLMStreamEvent } from "../src/llm.ts";

function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) controller.enqueue(encoder.encode(frame));
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

test("toAnthropicMessages turns assistant tool calls into tool_use blocks", () => {
  const messages: ChatMessage[] = [
    { role: "system", content: "be helpful" },
    { role: "user", content: "what is 6*7?" },
    {
      role: "assistant",
      content: "",
      toolCalls: [{ id: "toolu_1", name: "multiply", arguments: '{"a":6,"b":7}' }],
    },
    { role: "tool", toolCallId: "toolu_1", content: '{"ok":true,"result":42}' },
  ];

  const out = toAnthropicMessages(messages);
  // system is hoisted out of the message list by the caller
  assert.equal(out.length, 3);
  assert.deepEqual(out[0], { role: "user", content: "what is 6*7?" });

  const assistant = out[1];
  assert.equal(assistant.role, "assistant");
  assert.deepEqual(assistant.content, [
    { type: "tool_use", id: "toolu_1", name: "multiply", input: { a: 6, b: 7 } },
  ]);

  const result = out[2];
  assert.equal(result.role, "user");
  assert.deepEqual(result.content, [
    { type: "tool_result", tool_use_id: "toolu_1", content: '{"ok":true,"result":42}' },
  ]);
});

test("toAnthropicMessages groups sibling tool results into one user turn", () => {
  const messages: ChatMessage[] = [
    { role: "user", content: "go" },
    {
      role: "assistant",
      content: "working",
      toolCalls: [
        { id: "a", name: "one", arguments: "{}" },
        { id: "b", name: "two", arguments: "{}" },
      ],
    },
    { role: "tool", toolCallId: "a", content: "1" },
    { role: "tool", toolCallId: "b", content: "2" },
  ];

  const out = toAnthropicMessages(messages);
  assert.equal(out.length, 3);
  // text block first, then both tool_use blocks, in call order
  assert.deepEqual(out[1].content, [
    { type: "text", text: "working" },
    { type: "tool_use", id: "a", name: "one", input: {} },
    { type: "tool_use", id: "b", name: "two", input: {} },
  ]);
  // both results ride in a single user message
  assert.equal((out[2].content as unknown[]).length, 2);
});

test("toAnthropicMessages tolerates misshapen tool arguments", () => {
  const out = toAnthropicMessages([
    { role: "user", content: "go" },
    { role: "assistant", content: "", toolCalls: [{ id: "x", name: "t", arguments: "not json" }] },
  ]);
  assert.deepEqual(out[1].content, [{ type: "tool_use", id: "x", name: "t", input: {} }]);
});

test("createOpenAICompatible passes on the billed cost when the provider reports it", async (t) => {
  const reply = (usage: object) =>
    new Response(JSON.stringify({ choices: [{ message: { content: "ok" } }], usage }), { status: 200 });
  const replies = [
    reply({ prompt_tokens: 100, completion_tokens: 20, cost: 0.00042 }),
    reply({ prompt_tokens: 100, completion_tokens: 20 }),
  ];
  t.mock.method(globalThis, "fetch", async () => replies.shift()!);
  const llm = createOpenAICompatible({ baseUrl: "https://example.test/v1", apiKey: "k", model: "m" });

  assert.deepEqual((await llm.complete([{ role: "user", content: "hi" }])).usage, { input: 100, output: 20, cost: 0.00042 });
  assert.deepEqual((await llm.complete([{ role: "user", content: "hi" }])).usage, { input: 100, output: 20 });
});

test("createOpenAICompatible.streamEvents sends include_usage and yields events", async (t) => {
  let seenUrl = "";
  let seenHeaders: Record<string, string> | undefined;
  let seenBody: Record<string, unknown> | undefined;

  t.mock.method(globalThis, "fetch", async (url: string | URL | Request, init?: RequestInit) => {
    seenUrl = String(url);
    seenHeaders = init?.headers as Record<string, string>;
    seenBody = JSON.parse(String(init?.body));
    return sseResponse([
      `data: ${JSON.stringify({ choices: [{ delta: { content: "Hi " } }] })}\n`,
      `data: ${JSON.stringify({
        choices: [{ delta: { tool_calls: [{ index: 0, id: "call_9", function: { name: "lookup", arguments: '{"id":' } }] } }],
      })}\n`,
      `data: ${JSON.stringify({
        choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: "7}" } }] } }],
      })}\n`,
      `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 12, completion_tokens: 8, cost: 0.0001 } })}\n`,
      "data: [DONE]\n",
    ]);
  });

  const llm = createOpenAICompatible({ baseUrl: "https://example.test/v1/", apiKey: "sk-test", model: "gpt-test" });
  const events: LLMStreamEvent[] = [];
  for await (const ev of llm.streamEvents!([{ role: "user", content: "hi" }])) events.push(ev);

  assert.equal(seenUrl, "https://example.test/v1/chat/completions");
  assert.equal(seenHeaders?.accept, "text/event-stream");
  assert.equal(seenBody?.stream, true);
  assert.deepEqual(seenBody?.stream_options, { include_usage: true });
  assert.deepEqual(events, [
    { type: "text_delta", text: "Hi " },
    { type: "tool_call_delta", index: 0, id: "call_9", name: "lookup", argumentsDelta: '{"id":' },
    { type: "tool_call_delta", index: 0, argumentsDelta: "7}" },
    {
      type: "reply",
      reply: {
        text: "Hi ",
        toolCalls: [{ id: "call_9", name: "lookup", arguments: '{"id":7}' }],
        usage: { input: 12, output: 8, cost: 0.0001 },
      },
    },
  ]);
});

test("createOpenAICompatible.streamEvents throws on non-ok HTTP status", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response("bad request", { status: 400 }));
  const llm = createOpenAICompatible({ baseUrl: "https://example.test/v1", apiKey: "k", model: "m" });
  await assert.rejects(
    async () => {
      for await (const _ of llm.streamEvents!([{ role: "user", content: "hi" }])) {
        // drain
      }
    },
    /LLM HTTP 400: bad request/,
  );
});

test("createAnthropic.streamEvents posts stream:true and yields text, tool_use, and usage", async (t) => {
  let seenUrl = "";
  let seenHeaders: Record<string, string> | undefined;
  let seenBody: Record<string, unknown> | undefined;

  t.mock.method(globalThis, "fetch", async (url: string | URL | Request, init?: RequestInit) => {
    seenUrl = String(url);
    seenHeaders = init?.headers as Record<string, string>;
    seenBody = JSON.parse(String(init?.body));
    return sseResponse([
      `data: ${JSON.stringify({ type: "message_start", message: { usage: { input_tokens: 30 } } })}\n`,
      `data: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}\n`,
      `data: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "OK" } })}\n`,
      `data: ${JSON.stringify({ type: "content_block_start", index: 1, content_block: { type: "tool_use", id: "tu_1", name: "now", input: {} } })}\n`,
      `data: ${JSON.stringify({ type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"tz":"UTC"}' } })}\n`,
      `data: ${JSON.stringify({ type: "message_delta", usage: { output_tokens: 14 } })}\n`,
      `data: ${JSON.stringify({ type: "message_stop" })}\n`,
    ]);
  });

  const llm = createAnthropic({ apiKey: "ak-test", model: "claude-test" });
  const events: LLMStreamEvent[] = [];
  for await (const ev of llm.streamEvents!([
    { role: "system", content: "sys" },
    { role: "user", content: "hi" },
  ])) {
    events.push(ev);
  }

  assert.equal(seenUrl, "https://api.anthropic.com/v1/messages");
  assert.equal(seenHeaders?.accept, "text/event-stream");
  assert.equal(seenHeaders?.["x-api-key"], "ak-test");
  assert.equal(seenBody?.stream, true);
  assert.equal(seenBody?.system, "sys");
  assert.deepEqual(events, [
    { type: "text_delta", text: "OK" },
    { type: "tool_call_delta", index: 0, id: "tu_1", name: "now", argumentsDelta: "" },
    { type: "tool_call_delta", index: 0, argumentsDelta: '{"tz":"UTC"}' },
    {
      type: "reply",
      reply: {
        text: "OK",
        toolCalls: [{ id: "tu_1", name: "now", arguments: '{"tz":"UTC"}' }],
        usage: { input: 30, output: 14 },
      },
    },
  ]);
});

test("createAnthropic.streamEvents throws on non-ok HTTP status", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response("unauthorized", { status: 401 }));
  const llm = createAnthropic({ apiKey: "bad", model: "m" });
  await assert.rejects(
    async () => {
      for await (const _ of llm.streamEvents!([{ role: "user", content: "hi" }])) {
        // drain
      }
    },
    /Anthropic HTTP 401: unauthorized/,
  );
});
