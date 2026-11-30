import { test } from "node:test";
import assert from "node:assert/strict";
import {
  anthropicDeltas,
  anthropicStreamEvents,
  openAIDeltas,
  openAIStreamEvents,
  sseData,
  streamLLMReply,
  streamToString,
} from "../src/llm.ts";
import type { LLM, LLMStreamEvent } from "../src/llm.ts";

/** A mocked SSE body — an async iterable of string chunks, no network. */
async function* chunks(...parts: string[]): AsyncGenerator<string> {
  for (const p of parts) yield p;
}

async function collectEvents(stream: AsyncIterable<LLMStreamEvent>): Promise<LLMStreamEvent[]> {
  const events: LLMStreamEvent[] = [];
  for await (const e of stream) events.push(e);
  return events;
}

const openAIDelta = (content: string) =>
  `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n`;

const anthropicDelta = (text: string) =>
  `data: ${JSON.stringify({ type: "content_block_delta", delta: { type: "text_delta", text } })}\n`;

test("openAIDeltas yields text deltas in order", async () => {
  const stream = openAIDeltas(chunks(openAIDelta("Hello"), openAIDelta(", "), openAIDelta("world")));
  assert.equal(await streamToString(stream), "Hello, world");
});

test("openAIDeltas skips empty and absent deltas", async () => {
  const stream = openAIDeltas(
    chunks(
      openAIDelta("a"),
      openAIDelta(""), // empty string delta — must not be yielded
      `data: ${JSON.stringify({ choices: [{ delta: {} }] })}\n`, // role-only opener
      `data: ${JSON.stringify({ choices: [{ delta: { content: null } }] })}\n`,
      "data: {not json}\n", // a malformed frame must not kill the stream
      ": keep-alive comment\n",
      "\n",
      openAIDelta("b"),
    ),
  );
  const out: string[] = [];
  for await (const piece of stream) out.push(piece);
  assert.deepEqual(out, ["a", "b"]);
});

test("openAIDeltas stops at [DONE] and ignores anything after", async () => {
  const stream = openAIDeltas(
    chunks(openAIDelta("kept"), "data: [DONE]\n", openAIDelta("never emitted")),
  );
  assert.equal(await streamToString(stream), "kept");
});

test("sseData reassembles a payload split across chunks", async () => {
  // A real network chunk boundary can land mid-JSON; buffering is what keeps
  // half a token from being dropped.
  const frame = openAIDelta("split me");
  const cut = Math.floor(frame.length / 2);
  const stream = openAIDeltas(chunks(frame.slice(0, cut), frame.slice(cut)));
  assert.equal(await streamToString(stream), "split me");
});

test("sseData emits a trailing frame with no final newline", async () => {
  const out: string[] = [];
  for await (const payload of sseData(chunks('data: {"a":1}'))) out.push(payload);
  assert.deepEqual(out, ['{"a":1}']);
});

test("anthropicDeltas yields content_block_delta text only", async () => {
  const stream = anthropicDeltas(
    chunks(
      `data: ${JSON.stringify({ type: "message_start", message: { id: "m" } })}\n`,
      `data: ${JSON.stringify({ type: "content_block_start", index: 0 })}\n`,
      anthropicDelta("Nice "),
      anthropicDelta("to meet you"),
      `data: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n`,
    ),
  );
  assert.equal(await streamToString(stream), "Nice to meet you");
});

test("anthropicDeltas stops at message_stop", async () => {
  const stream = anthropicDeltas(
    chunks(
      anthropicDelta("kept"),
      `data: ${JSON.stringify({ type: "message_stop" })}\n`,
      anthropicDelta("never emitted"),
    ),
  );
  assert.equal(await streamToString(stream), "kept");
});

test("anthropicDeltas skips empty text and non-text deltas", async () => {
  const stream = anthropicDeltas(
    chunks(
      anthropicDelta("a"),
      anthropicDelta(""),
      // input_json_delta belongs to a tool call, not the text stream
      `data: ${JSON.stringify({ type: "content_block_delta", delta: { type: "input_json_delta", partial_json: '{"x":' } })}\n`,
      `data: ${JSON.stringify({ type: "ping" })}\n`,
      anthropicDelta("b"),
    ),
  );
  const out: string[] = [];
  for await (const piece of stream) out.push(piece);
  assert.deepEqual(out, ["a", "b"]);
});

test("streamToString collects an empty stream to an empty string", async () => {
  assert.equal(await streamToString(chunks()), "");
});

test("openAIStreamEvents streams text deltas, fragmented tool call JSON across chunk boundaries, and final usage with choices: []", async () => {
  const frame1 = `data: ${JSON.stringify({ choices: [{ delta: { content: "Let me " } }], usage: null })}\n`;
  const frame2 = `data: ${JSON.stringify({ choices: [{ delta: { content: "check." } }], usage: null })}\n`;
  const tcOpen = `data: ${JSON.stringify({
    choices: [{ delta: { tool_calls: [{ index: 0, id: "call_1", function: { name: "get_weather", arguments: '{"city":' } }] } }],
    usage: null,
  })}\n`;
  const tcPart = `data: ${JSON.stringify({
    choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '"Madrid"}' } }] } }],
    usage: null,
  })}\n`;
  const usageFrame = `data: ${JSON.stringify({
    choices: [],
    usage: { prompt_tokens: 42, completion_tokens: 17, cost: 0.00123 },
  })}\n`;

  // Split tcOpen and tcPart across arbitrary chunk boundaries (including mid-UTF8/JSON)
  const cut1 = Math.floor(tcOpen.length / 2);
  const cut2 = Math.floor(tcPart.length / 3);
  const events = await collectEvents(
    openAIStreamEvents(
      chunks(
        frame1,
        frame2,
        tcOpen.slice(0, cut1),
        tcOpen.slice(cut1) + tcPart.slice(0, cut2),
        tcPart.slice(cut2),
        usageFrame,
        "data: [DONE]\n",
        openAIDelta("ignored after done"),
      ),
    ),
  );

  assert.deepEqual(events, [
    { type: "text_delta", text: "Let me " },
    { type: "text_delta", text: "check." },
    { type: "tool_call_delta", index: 0, id: "call_1", name: "get_weather", argumentsDelta: '{"city":' },
    { type: "tool_call_delta", index: 0, argumentsDelta: '"Madrid"}' },
    {
      type: "reply",
      reply: {
        text: "Let me check.",
        toolCalls: [{ id: "call_1", name: "get_weather", arguments: '{"city":"Madrid"}' }],
        usage: { input: 42, output: 17, cost: 0.00123 },
      },
    },
  ]);
});

test("openAIStreamEvents orders multiple tool calls by numeric index and emits reply at EOF without [DONE]", async () => {
  const events = await collectEvents(
    openAIStreamEvents(
      chunks(
        `data: ${JSON.stringify({
          choices: [{ delta: { tool_calls: [{ index: 1, id: "c2", function: { name: "two", arguments: '{"b":' } }] } }],
        })}\n`,
        `data: ${JSON.stringify({
          choices: [{ delta: { tool_calls: [{ index: 0, id: "c1", function: { name: "one", arguments: '{"a":1}' } }] } }],
        })}\n`,
        `data: ${JSON.stringify({
          choices: [{ delta: { tool_calls: [{ index: 1, function: { arguments: "2}" } }] } }],
        })}\n`,
        `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 5 } })}\n`,
      ),
    ),
  );

  assert.deepEqual(events, [
    { type: "tool_call_delta", index: 1, id: "c2", name: "two", argumentsDelta: '{"b":' },
    { type: "tool_call_delta", index: 0, id: "c1", name: "one", argumentsDelta: '{"a":1}' },
    { type: "tool_call_delta", index: 1, argumentsDelta: "2}" },
    {
      type: "reply",
      reply: {
        text: "",
        toolCalls: [
          { id: "c1", name: "one", arguments: '{"a":1}' },
          { id: "c2", name: "two", arguments: '{"b":2}' },
        ],
        usage: { input: 10, output: 5 },
      },
    },
  ]);
});

test("anthropicStreamEvents handles text + multiple tool_use blocks, fragmented input_json_delta, empty input, and usage", async () => {
  const events = await collectEvents(
    anthropicStreamEvents(
      chunks(
        `data: ${JSON.stringify({ type: "message_start", message: { id: "msg_1", usage: { input_tokens: 55 } } })}\n`,
        `data: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}\n`,
        anthropicDelta("Thinking..."),
        `data: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n`,
        // Block index 1 maps to toolOrdinal 0
        `data: ${JSON.stringify({
          type: "content_block_start",
          index: 1,
          content_block: { type: "tool_use", id: "toolu_1", name: "search", input: {} },
        })}\n`,
        `data: ${JSON.stringify({
          type: "content_block_delta",
          index: 1,
          delta: { type: "input_json_delta", partial_json: '{"q":"hel' },
        })}\n`,
        `data: ${JSON.stringify({
          type: "content_block_delta",
          index: 1,
          delta: { type: "input_json_delta", partial_json: 'lo"}' },
        })}\n`,
        `data: ${JSON.stringify({ type: "content_block_stop", index: 1 })}\n`,
        // Block index 2 maps to toolOrdinal 1 with no input_json_delta (empty {} tool input)
        `data: ${JSON.stringify({
          type: "content_block_start",
          index: 2,
          content_block: { type: "tool_use", id: "toolu_2", name: "get_time", input: {} },
        })}\n`,
        `data: ${JSON.stringify({ type: "content_block_stop", index: 2 })}\n`,
        // Block index 3 maps to toolOrdinal 2 with non-empty initialInput and no input_json_delta
        `data: ${JSON.stringify({
          type: "content_block_start",
          index: 3,
          content_block: { type: "tool_use", id: "toolu_3", name: "ping", input: { target: "db" } },
        })}\n`,
        `data: ${JSON.stringify({ type: "content_block_stop", index: 3 })}\n`,
        `data: ${JSON.stringify({ type: "message_delta", usage: { output_tokens: 29 } })}\n`,
        `data: ${JSON.stringify({ type: "message_stop" })}\n`,
        anthropicDelta("ignored"),
      ),
    ),
  );

  assert.deepEqual(events, [
    { type: "text_delta", text: "Thinking..." },
    { type: "tool_call_delta", index: 0, id: "toolu_1", name: "search", argumentsDelta: "" },
    { type: "tool_call_delta", index: 0, argumentsDelta: '{"q":"hel' },
    { type: "tool_call_delta", index: 0, argumentsDelta: 'lo"}' },
    { type: "tool_call_delta", index: 1, id: "toolu_2", name: "get_time", argumentsDelta: "" },
    { type: "tool_call_delta", index: 2, id: "toolu_3", name: "ping", argumentsDelta: "" },
    {
      type: "reply",
      reply: {
        text: "Thinking...",
        toolCalls: [
          { id: "toolu_1", name: "search", arguments: '{"q":"hello"}' },
          { id: "toolu_2", name: "get_time", arguments: "{}" },
          { id: "toolu_3", name: "ping", arguments: '{"target":"db"}' },
        ],
        usage: { input: 55, output: 29 },
      },
    },
  ]);
});

test("streamLLMReply falls back to complete() on complete-only mocks", async () => {
  const mockWithText: LLM = {
    async complete() {
      return {
        text: "full answer",
        toolCalls: [{ id: "t1", name: "fn", arguments: "{}" }],
        usage: { input: 3, output: 4 },
      };
    },
  };
  assert.deepEqual(await collectEvents(streamLLMReply(mockWithText, [{ role: "user", content: "hi" }])), [
    { type: "text_delta", text: "full answer" },
    {
      type: "reply",
      reply: {
        text: "full answer",
        toolCalls: [{ id: "t1", name: "fn", arguments: "{}" }],
        usage: { input: 3, output: 4 },
      },
    },
  ]);

  const mockEmptyText: LLM = {
    async complete() {
      return { text: "", toolCalls: [{ id: "t2", name: "fn2", arguments: "{}" }] };
    },
  };
  assert.deepEqual(await collectEvents(streamLLMReply(mockEmptyText, [{ role: "user", content: "hi" }])), [
    {
      type: "reply",
      reply: {
        text: "",
        toolCalls: [{ id: "t2", name: "fn2", arguments: "{}" }],
      },
    },
  ]);
});

test("streamLLMReply synthesizes reply if custom streamEvents ends without yielding reply", async () => {
  const custom: LLM = {
    async complete() {
      throw new Error("should not call complete");
    },
    async *streamEvents() {
      yield { type: "text_delta", text: "hello " };
      yield { type: "text_delta", text: "world" };
    },
  };
  assert.deepEqual(await collectEvents(streamLLMReply(custom, [{ role: "user", content: "hi" }])), [
    { type: "text_delta", text: "hello " },
    { type: "text_delta", text: "world" },
    { type: "reply", reply: { text: "hello world" } },
  ]);
});
