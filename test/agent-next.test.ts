import { test } from "node:test";
import assert from "node:assert/strict";
import {
  agent,
  agentAsTool,
  agentRun,
  agentStream,
  anthropicStreamEvents,
  Budget,
  defineTool,
  openAIStreamEvents,
  runPreparedToolCall,
  STRUCTURED_SYSTEM_SUFFIX,
  toAnthropicMessages,
  type AgentStreamEvent,
  type ChatMessage,
  type LLM,
  type LLMReply,
  type LLMStreamEvent,
  type ParseSchema,
  type ToolCallResult,
} from "../src/index.ts";

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function scriptedCompleteLLM(replies: LLMReply[]): { llm: LLM; seen: ChatMessage[][] } {
  const seen: ChatMessage[][] = [];
  let i = 0;
  const llm: LLM = {
    async complete(messages) {
      seen.push(structuredClone(messages));
      const reply = replies[Math.min(i, replies.length - 1)];
      i++;
      return reply;
    },
  };
  return { llm, seen };
}

function scriptedEventStreamLLM(steps: LLMStreamEvent[][]): { llm: LLM; seen: ChatMessage[][] } {
  const seen: ChatMessage[][] = [];
  let i = 0;
  const llm: LLM = {
    async complete() {
      throw new Error("complete() should not be called when streamEvents() is implemented");
    },
    async *streamEvents(messages) {
      seen.push(structuredClone(messages));
      const events = steps[Math.min(i, steps.length - 1)];
      i++;
      for (const event of events) {
        await delay(1);
        yield event;
      }
    },
  };
  return { llm, seen };
}

// --- 1. agentStream() end-to-end --------------------------------------------

test("agentStream streams text deltas, tool call deltas, tool events, step_end, done and .result()", async () => {
  const multiply = defineTool<{ a: number; b: number }>({
    name: "multiply",
    description: "Multiply two numbers",
    parameters: {
      type: "object",
      properties: { a: { type: "number" }, b: { type: "number" } },
      required: ["a", "b"],
    },
    run: ({ a, b }) => a * b,
  });

  const { llm } = scriptedEventStreamLLM([
    [
      { type: "tool_call_delta", index: 0, id: "call_1", name: "multiply", argumentsDelta: '{"a":6,' },
      { type: "tool_call_delta", index: 0, argumentsDelta: '"b":7}' },
      {
        type: "reply",
        reply: {
          text: "",
          toolCalls: [{ id: "call_1", name: "multiply", arguments: '{"a":6,"b":7}' }],
          usage: { input: 100, output: 20, cost: 0.001 },
        },
      },
    ],
    [
      { type: "text_delta", text: "The answer " },
      { type: "text_delta", text: "is 42." },
      {
        type: "reply",
        reply: {
          text: "The answer is 42.",
          usage: { input: 150, output: 10, cost: 0.002 },
        },
      },
    ],
  ]);

  const stream = agentStream({
    llm,
    tools: [multiply],
    system: "Use multiply.",
    messages: [{ role: "user", content: "6 * 7?" }],
  });

  const events: AgentStreamEvent[] = [];
  for await (const event of stream) {
    events.push(event);
  }

  const run = await stream.result();
  assert.equal(run.stopReason, "final");
  assert.equal(run.text, "The answer is 42.");
  assert.equal(run.steps.length, 2);
  assert.equal(run.costUsd, 0.003);
  assert.deepEqual(run.usage, { input: 250, output: 30, cost: 0.003 });

  assert.deepEqual(
    events.map((e) => e.type),
    [
      "step_start",
      "tool_call_delta",
      "tool_call_delta",
      "tool_call_start",
      "tool_call_end",
      "step_end",
      "step_start",
      "text_delta",
      "text_delta",
      "step_end",
      "done",
    ],
  );

  const start0 = events[3] as Extract<AgentStreamEvent, { type: "tool_call_start" }>;
  assert.deepEqual(start0, {
    type: "tool_call_start",
    step: 0,
    id: "call_1",
    name: "multiply",
    args: { a: 6, b: 7 },
  });

  const end0 = events[4] as Extract<AgentStreamEvent, { type: "tool_call_end" }>;
  assert.equal(end0.step, 0);
  assert.equal(end0.report.ok, true);
  assert.equal(end0.result, 42);

  const stepEnd0 = events[5] as Extract<AgentStreamEvent, { type: "step_end" }>;
  assert.equal(stepEnd0.step, 0);
  assert.equal(stepEnd0.stepReport.toolCalls.length, 1);
  assert.equal(stepEnd0.stepReport.toolCalls[0].id, "call_1");

  const done = events.at(-1) as Extract<AgentStreamEvent, { type: "done" }>;
  assert.equal(done.run, run);
});

test("agentStream.result() works directly without iterating, when called before iteration, and guards double iteration", async () => {
  const { llm: llm1 } = scriptedEventStreamLLM([
    [
      { type: "text_delta", text: "direct" },
      { type: "reply", reply: { text: "direct", usage: { input: 5, output: 5 } } },
    ],
  ]);

  const direct = agentStream({ llm: llm1, system: "s" });
  const directRun = await direct.result();
  assert.equal(directRun.text, "direct");
  assert.equal(await direct.result(), directRun);
  assert.throws(() => {
    for (const _ of []) {
      // noop
    }
    direct[Symbol.asyncIterator]();
  }, /only be iterated once/);

  const { llm: llm2 } = scriptedEventStreamLLM([
    [
      { type: "text_delta", text: "before" },
      { type: "reply", reply: { text: "before" } },
    ],
  ]);
  const preAttached = agentStream({ llm: llm2, system: "s" });
  const resultPromise = preAttached.result();
  const seenTypes: string[] = [];
  for await (const ev of preAttached) {
    seenTypes.push(ev.type);
  }
  const run2 = await resultPromise;
  assert.equal(run2.text, "before");
  assert.deepEqual(seenTypes, ["step_start", "text_delta", "step_end", "done"]);
  assert.throws(() => preAttached[Symbol.asyncIterator](), /only be iterated once/);
});

test("agentStream handles breaking early on done vs before done", async () => {
  const { llm: llm1 } = scriptedEventStreamLLM([
    [
      { type: "text_delta", text: "ok" },
      { type: "reply", reply: { text: "ok" } },
    ],
  ]);
  const s1 = agentStream({ llm: llm1, system: "s" });
  const p1 = s1.result();
  for await (const ev of s1) {
    if (ev.type === "done") break;
  }
  assert.equal((await p1).text, "ok");

  const { llm: llm2 } = scriptedEventStreamLLM([
    [
      { type: "text_delta", text: "chunk1" },
      { type: "text_delta", text: "chunk2" },
      { type: "reply", reply: { text: "chunk1chunk2" } },
    ],
  ]);
  const s2 = agentStream({ llm: llm2, system: "s" });
  const p2 = s2.result();
  for await (const ev of s2) {
    if (ev.type === "text_delta") break;
  }
  await assert.rejects(p2, /closed before completion/);
});

test("agentStream stops cleanly on Budget ceiling mid-run", async () => {
  const noop = defineTool({
    name: "noop",
    description: "noop",
    parameters: { type: "object", properties: {} },
    run: () => "ok",
  });

  const { llm } = scriptedEventStreamLLM([
    [
      { type: "tool_call_delta", index: 0, id: "1", name: "noop", argumentsDelta: "{}" },
      {
        type: "reply",
        reply: {
          text: "",
          toolCalls: [{ id: "1", name: "noop", arguments: "{}" }],
          usage: { input: 80, output: 40 },
        },
      },
    ],
    [{ type: "reply", reply: { text: "must not reach" } }],
  ]);

  const budget = new Budget({ maxTokens: 100 });
  const events: AgentStreamEvent[] = [];
  const stream = agentStream({ llm, tools: [noop], system: "s", budget });
  for await (const ev of stream) events.push(ev);

  const run = await stream.result();
  assert.equal(run.stopReason, "budget_exceeded");
  assert.match(String(run.budgetExceeded), /Budget exceeded: 120 tokens >= 100/);
  assert.equal(run.steps.length, 1);
  assert.equal(events.filter((e) => e.type === "step_start").length, 1);
  assert.equal(events.at(-1)?.type, "done");
});

test("agentStream handles AbortSignal mid-stream and pre-aborted", async () => {
  const preAborted = new AbortController();
  preAborted.abort();
  const events0: AgentStreamEvent[] = [];
  const stream0 = agentStream({
    llm: {
      async complete() {
        throw new Error("must not call complete");
      },
      async *streamEvents() {
        throw new Error("must not call streamEvents");
      },
    },
    system: "s",
    signal: preAborted.signal,
  });
  for await (const ev of stream0) events0.push(ev);
  assert.equal(events0.length, 1);
  assert.equal(events0[0].type, "done");
  assert.equal((await stream0.result()).stopReason, "aborted");

  const ac = new AbortController();
  let calls = 0;
  const llm: LLM = {
    async complete() {
      throw new Error("unused");
    },
    async *streamEvents() {
      calls++;
      if (calls === 1) {
        yield { type: "text_delta", text: "step0" };
        yield { type: "reply", reply: { text: "step0", toolCalls: [{ id: "1", name: "noop", arguments: "{}" }] } };
        return;
      }
      yield { type: "text_delta", text: "partial" };
      ac.abort();
      throw new DOMException("Aborted mid-stream", "AbortError");
    },
  };
  const noop = defineTool({
    name: "noop",
    description: "noop",
    parameters: { type: "object", properties: {} },
    run: () => "ok",
  });

  const events: AgentStreamEvent[] = [];
  const stream = agentStream({ llm, tools: [noop], system: "s", signal: ac.signal });
  for await (const ev of stream) events.push(ev);
  const run = await stream.result();
  assert.equal(run.stopReason, "aborted");
  assert.equal(run.steps.length, 1);
  assert.equal(events.some((e) => e.type === "text_delta" && e.step === 1 && e.text === "partial"), true);
  assert.equal(events.filter((e) => e.type === "step_end").length, 1);
  assert.equal(events.at(-1)?.type, "done");
});

test("agentStream supports approval_required pause and resume with step:'resumed' events", async () => {
  const gated = defineTool<{ id: string }>({
    name: "charge",
    description: "Charge card",
    parameters: { type: "object", properties: { id: { type: "string" } }, required: ["id"] },
    needsApproval: true,
    run: ({ id }) => `charged:${id}`,
  });
  const ping = defineTool({
    name: "ping",
    description: "Ping",
    parameters: { type: "object", properties: {} },
    run: () => "pong",
  });

  const { llm: pauseLLM } = scriptedEventStreamLLM([
    [
      {
        type: "reply",
        reply: {
          text: "",
          toolCalls: [
            { id: "t1", name: "ping", arguments: "{}" },
            { id: "t2", name: "charge", arguments: '{"id":"ord_1"}' },
          ],
        },
      },
    ],
  ]);

  const pausedEvents: AgentStreamEvent[] = [];
  const pausedStream = agentStream({
    llm: pauseLLM,
    tools: [ping, gated],
    system: "s",
    messages: [{ role: "user", content: "go" }],
  });
  for await (const ev of pausedStream) pausedEvents.push(ev);
  const paused = await pausedStream.result();

  assert.equal(paused.stopReason, "approval_required");
  assert.deepEqual(paused.pendingApprovals, [{ id: "t2", name: "charge", args: { id: "ord_1" } }]);
  assert.equal(
    pausedEvents.filter((e) => e.type === "tool_call_start").length,
    1,
    "only ungated ping started",
  );

  const { llm: resumeLLM } = scriptedEventStreamLLM([
    [
      { type: "text_delta", text: "All settled." },
      { type: "reply", reply: { text: "All settled." } },
    ],
  ]);

  const resumedEvents: AgentStreamEvent[] = [];
  const resumedStream = agentStream({
    llm: resumeLLM,
    tools: [ping, gated],
    system: "s",
    messages: paused.messages,
    approvals: { t2: true },
  });
  for await (const ev of resumedStream) resumedEvents.push(ev);
  const resumed = await resumedStream.result();

  assert.equal(resumed.stopReason, "final");
  assert.equal(resumed.text, "All settled.");
  assert.deepEqual(
    resumed.resumedToolCalls?.map((r) => ({ id: r.id, ok: r.ok })),
    [{ id: "t2", ok: true }],
  );
  assert.deepEqual(
    resumedEvents.map((e) => e.type),
    ["tool_call_start", "tool_call_end", "step_start", "text_delta", "step_end", "done"],
  );
  const resumedStart = resumedEvents[0] as Extract<AgentStreamEvent, { type: "tool_call_start" }>;
  assert.equal(resumedStart.step, "resumed");
  assert.equal(resumedStart.id, "t2");
  const resumedEnd = resumedEvents[1] as Extract<AgentStreamEvent, { type: "tool_call_end" }>;
  assert.equal(resumedEnd.step, "resumed");
  assert.equal(resumedEnd.result, "charged:ord_1");
});

test("agentStream falls back to complete() on complete-only mocks and propagates non-abort errors", async () => {
  const { llm } = scriptedCompleteLLM([
    { text: "", toolCalls: [{ id: "1", name: "missing", arguments: "{}" }] },
    { text: "recovered", usage: { input: 10, output: 5 } },
  ]);

  const events: AgentStreamEvent[] = [];
  const stream = agentStream({ llm, tools: [], system: "s" });
  for await (const ev of stream) events.push(ev);

  const run = await stream.result();
  assert.equal(run.stopReason, "final");
  assert.equal(run.toolErrors, 1);
  assert.equal(run.text, "recovered");
  assert.equal(
    events.some((e) => e.type === "tool_call_end" && e.report.ok === false),
    true,
    "failed-prepare tool emits tool_call_end without tool_call_start",
  );
  assert.equal(events.some((e) => e.type === "tool_call_start"), false);
  assert.equal(events.some((e) => e.type === "text_delta" && e.text === "recovered"), true);

  const failing = agentStream({
    llm: {
      async complete() {
        throw new Error("upstream 500");
      },
    },
    system: "s",
  });
  await assert.rejects(async () => {
    for await (const _ of failing) {
      // consume
    }
  }, /upstream 500/);
  await assert.rejects(failing.result(), /upstream 500/);
});

// --- 2. Structured output in agentRun(), agent(), and agentStream() --------

const summarySchema: ParseSchema<{ total: number; label: string }> = {
  safeParse(value: unknown) {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return { success: false, error: { message: "expected object" } };
    }
    const obj = value as Record<string, unknown>;
    if (typeof obj.total !== "number") {
      return { success: false, error: { message: "total must be a number" } };
    }
    if (typeof obj.label !== "string") {
      return { success: false, error: { message: "label must be a string" } };
    }
    return { success: true, data: { total: obj.total, label: obj.label } };
  },
};

test("structured output in agentRun(), agent(), and agentStream() runs tools first and self-corrects inside Budget", async () => {
  const add = defineTool<{ a: number; b: number }>({
    name: "add",
    description: "Add two numbers",
    parameters: {
      type: "object",
      properties: { a: { type: "number" }, b: { type: "number" } },
      required: ["a", "b"],
    },
    run: ({ a, b }) => a + b,
  });

  const replies: LLMReply[] = [
    { text: "", toolCalls: [{ id: "c1", name: "add", arguments: '{"a":20,"b":22}' }], usage: { input: 50, output: 10 } },
    { text: "not json yet", usage: { input: 60, output: 10 } },
    { text: '```json\n{"total": 42, "label": "answer"}\n```', usage: { input: 70, output: 15 } },
  ];

  const budget = new Budget({ maxTokens: 500, inputCostPerM: 1, outputCostPerM: 2 });
  const { llm, seen } = scriptedCompleteLLM(replies);

  const run = await agentRun({
    llm,
    tools: [add],
    system: "Compute sum.",
    schema: summarySchema,
    budget,
  });

  assert.equal(run.stopReason, "final");
  assert.deepEqual(run.output, { total: 42, label: "answer" });
  assert.equal(run.steps.length, 3, "tool step + failed JSON step + corrected JSON step");
  assert.equal(budget.spent.input + budget.spent.output, 215);
  assert.equal(seen[0][0].content, "Compute sum." + STRUCTURED_SYSTEM_SUFFIX);
  assert.match(seen[2].at(-1)!.content, /not valid JSON/);
  assert.equal(run.messages.some((m) => m.role === "system"), false);

  // Typed agent() returns TOutput directly.
  const directLLM = scriptedCompleteLLM(replies).llm;
  const typedValue: { total: number; label: string } = await agent({
    llm: directLLM,
    tools: [add],
    system: "Compute sum.",
    schema: summarySchema,
  });
  assert.deepEqual(typedValue, { total: 42, label: "answer" });

  // Same flow through agentStream().
  const stream = agentStream({
    llm: scriptedCompleteLLM(replies).llm,
    tools: [add],
    system: "Compute sum.",
    schema: summarySchema,
  });
  const streamedRun = await stream.result();
  assert.equal(streamedRun.stopReason, "final");
  assert.deepEqual(streamedRun.output, { total: 42, label: "answer" });
  assert.equal(streamedRun.steps.length, 3);
});

test("structured output exhaustion returns output_validation_failed on agentRun/agentStream and throws on agent()", async () => {
  const { llm } = scriptedCompleteLLM([
    { text: '{"total":"bad","label":"x"}', usage: { input: 10, output: 10 } },
    { text: '{"total":"still_bad","label":"x"}', usage: { input: 10, output: 10 } },
  ]);

  const run = await agentRun({
    llm,
    system: "Return summary.",
    schema: summarySchema,
    structuredAttempts: 2,
  });
  assert.equal(run.stopReason, "output_validation_failed");
  assert.equal(run.text, "");
  assert.equal(run.output, undefined);
  assert.match(String(run.outputValidationError), /total must be a number/);
  assert.equal(run.steps.length, 2);

  const streamRun = await agentStream({
    llm: scriptedCompleteLLM([
      { text: '{"total":"bad","label":"x"}' },
      { text: '{"total":"still_bad","label":"x"}' },
    ]).llm,
    system: "Return summary.",
    schema: summarySchema,
    structuredAttempts: 2,
  }).result();
  assert.equal(streamRun.stopReason, "output_validation_failed");
  assert.match(String(streamRun.outputValidationError), /total must be a number/);

  await assert.rejects(
    () =>
      agent({
        llm: scriptedCompleteLLM([{ text: "{}" }]).llm,
        system: "Return summary.",
        schema: summarySchema,
        structuredAttempts: 1,
      }),
    /Output validation failed: total must be a number/,
  );
});

test("structured output honors schema precedence, falsy values, and step_limit before valid output", async () => {
  // schema takes precedence over validate
  const out = await agent({
    llm: scriptedCompleteLLM([{ text: "0" }]).llm,
    system: "Return zero.",
    schema: {
      safeParse(v: unknown) {
        return typeof v === "number"
          ? { success: true, data: v }
          : { success: false, error: { message: "not number" } };
      },
    },
    validate: () => ({ ok: false, error: "validate must be ignored" }),
  });
  assert.equal(out, 0, "falsy structured value 0 is returned directly");

  // step_limit reached before structuredAttempts runs out
  const limited = await agentRun({
    llm: scriptedCompleteLLM([{ text: "bad json" }]).llm,
    system: "s",
    schema: summarySchema,
    maxSteps: 1,
    structuredAttempts: 3,
  });
  assert.equal(limited.stopReason, "step_limit");
  assert.equal(limited.text, "bad json");
  assert.equal(limited.output, undefined);
  assert.match(String(limited.outputValidationError), /not valid JSON/);

  await assert.rejects(
    () =>
      agent({
        llm: scriptedCompleteLLM([{ text: "bad json" }]).llm,
        system: "s",
        schema: summarySchema,
        maxSteps: 1,
        structuredAttempts: 3,
      }),
    /Agent stopped \(step_limit\) before producing valid structured output/,
  );

  // validate predicate works standalone without schema
  const validated: number = await agent({
    llm: scriptedCompleteLLM([{ text: "42" }]).llm,
    system: "Return 42.",
    validate: (v) => (typeof v === "number" ? { ok: true, value: v } : { ok: false, error: "expected number" }),
  });
  assert.equal(validated, 42);
});

test("structuredAttempts and toolConcurrency validate invalid values with RangeError", async () => {
  const dummy: LLM = {
    async complete() {
      throw new Error("must not be called");
    },
  };

  for (const bad of [0, -1, 1.5, NaN]) {
    await assert.rejects(() => agentRun({ llm: dummy, system: "s", structuredAttempts: bad }), RangeError);
    await assert.rejects(() => agent({ llm: dummy, system: "s", structuredAttempts: bad }), RangeError);
    await assert.rejects(() => agentStream({ llm: dummy, system: "s", structuredAttempts: bad }).result(), RangeError);

    await assert.rejects(() => agentRun({ llm: dummy, system: "s", toolConcurrency: bad }), RangeError);
    await assert.rejects(() => agent({ llm: dummy, system: "s", toolConcurrency: bad }), RangeError);
    await assert.rejects(() => agentStream({ llm: dummy, system: "s", toolConcurrency: bad }).result(), RangeError);
  }
});

// --- 3. Parallel & hardened tools -------------------------------------------

test("toolConcurrency runs calls concurrently up to the cap while preserving report and message order", async () => {
  let inFlight = 0;
  let maxInFlight = 0;
  let barrierArrived = 0;
  let releaseBarrier!: () => void;
  const barrier = new Promise<void>((resolve) => {
    releaseBarrier = resolve;
  });

  const completionOrder: string[] = [];

  const work = defineTool<{ id: string; delayMs: number; waitBarrier?: boolean }>({
    name: "work",
    description: "Work item",
    parameters: {
      type: "object",
      properties: {
        id: { type: "string" },
        delayMs: { type: "number" },
        waitBarrier: { type: "boolean" },
      },
      required: ["id", "delayMs"],
    },
    run: async ({ id, delayMs, waitBarrier }) => {
      inFlight++;
      maxInFlight = Math.max(maxInFlight, inFlight);
      try {
        if (waitBarrier) {
          barrierArrived++;
          if (barrierArrived === 3) {
            releaseBarrier();
          } else {
            await Promise.race([
              barrier,
              delay(1500).then(() => {
                throw new Error("calls did not run concurrently");
              }),
            ]);
          }
        }
        await delay(delayMs);
        completionOrder.push(id);
        return `done:${id}`;
      } finally {
        inFlight--;
      }
    },
  });

  const calls: ToolCallResult[] = [
    { id: "c1", name: "work", arguments: JSON.stringify({ id: "slow-1", delayMs: 40, waitBarrier: true }) },
    { id: "c2", name: "work", arguments: JSON.stringify({ id: "fast-2", delayMs: 5, waitBarrier: true }) },
    { id: "c3", name: "work", arguments: JSON.stringify({ id: "mid-3", delayMs: 20, waitBarrier: true }) },
    { id: "c4", name: "work", arguments: JSON.stringify({ id: "fourth", delayMs: 5 }) },
  ];

  const { llm } = scriptedCompleteLLM([
    { text: "", toolCalls: calls },
    { text: "all done" },
  ]);

  const stream = agentStream({
    llm,
    tools: [work],
    system: "s",
    toolConcurrency: 3,
  });

  const endOrder: string[] = [];
  for await (const ev of stream) {
    if (ev.type === "tool_call_end") {
      endOrder.push(ev.report.id);
    }
  }
  const run = await stream.result();

  assert.equal(run.stopReason, "final");
  assert.equal(maxInFlight, 3, "never exceeded toolConcurrency: 3, and all 3 hit barrier concurrently");
  assert.notEqual(completionOrder[0], "slow-1", "faster calls completed before slower first call");
  assert.deepEqual(
    endOrder.slice(0, 3).length,
    3,
    "stream emits tool_call_end as each call finishes",
  );
  // Report & message order MUST strictly match original `calls` array order.
  assert.deepEqual(
    run.steps[0].toolCalls.map((r) => r.id),
    ["c1", "c2", "c3", "c4"],
  );
  const toolMessages = run.messages.filter((m) => m.role === "tool");
  assert.deepEqual(
    toolMessages.map((m) => m.toolCallId),
    ["c1", "c2", "c3", "c4"],
  );
  assert.deepEqual(
    toolMessages.map((m) => JSON.parse(m.content).result),
    ["done:slow-1", "done:fast-2", "done:mid-3", "done:fourth"],
  );
});

test("toolTimeoutMs, maxToolOutputChars, and AbortSignal work inside agentRun", async () => {
  let observedSignal: AbortSignal | undefined;
  let observedCallId: string | undefined;

  const slowTool = defineTool({
    name: "slow",
    description: "Slow tool",
    parameters: { type: "object", properties: {} },
    run: (_args, ctx) => {
      observedSignal = ctx?.signal;
      observedCallId = ctx?.callId;
      return new Promise((resolve) => setTimeout(() => resolve("late"), 500));
    },
  });

  const verboseTool = defineTool({
    name: "verbose",
    description: "Verbose tool",
    parameters: { type: "object", properties: {} },
    run: () => "abcdefghijklmnopqrstuvwxyz",
  });

  const { llm, seen } = scriptedCompleteLLM([
    {
      text: "",
      toolCalls: [
        { id: "t_slow", name: "slow", arguments: "{}" },
        { id: "t_verb", name: "verbose", arguments: "{}" },
      ],
    },
    { text: "handled" },
  ]);

  const ac = new AbortController();
  const run = await agentRun({
    llm,
    tools: [slowTool, verboseTool],
    system: "s",
    signal: ac.signal,
    toolConcurrency: Infinity,
    toolTimeoutMs: 25,
    maxToolOutputChars: 10,
  });

  assert.equal(run.stopReason, "final");
  assert.equal(observedCallId, "t_slow");
  assert.equal(observedSignal?.aborted, true, "timeout aborted the tool execution context signal");
  assert.equal(run.toolErrors, 1, "timedOut call counts in toolErrors; truncated call does not");

  const [slowReport, verbReport] = run.steps[0].toolCalls;
  assert.equal(slowReport.ok, false);
  assert.equal(slowReport.timedOut, true);
  assert.equal("truncated" in slowReport, false);

  assert.equal(verbReport.ok, true);
  assert.equal(verbReport.truncated, true);
  assert.equal("timedOut" in verbReport, false);

  const verbResult = JSON.parse(seen[1][3].content).result as string;
  assert.match(verbResult, /^abcdefghij… \[truncated 16 chars\]$/);
});

// --- 4. Context window compaction in agentRun & agentStream ----------------

test("context compaction shrinks history across steps, emits context_compacted, and preserves run.messages integrity", async () => {
  const bigTool = defineTool<{ n: number }>({
    name: "big",
    description: "Returns large text",
    parameters: { type: "object", properties: { n: { type: "number" } }, required: ["n"] },
    run: ({ n }) => `entry-${n}: ` + "x".repeat(400),
  });

  const initialHistory: ChatMessage[] = [{ role: "user", content: "process 3 items" }];
  const initialSnapshot = structuredClone(initialHistory);

  const { llm, seen } = scriptedEventStreamLLM([
    [{ type: "reply", reply: { text: "", toolCalls: [{ id: "1", name: "big", arguments: '{"n":1}' }] } }],
    [{ type: "reply", reply: { text: "", toolCalls: [{ id: "2", name: "big", arguments: '{"n":2}' }] } }],
    [{ type: "reply", reply: { text: "", toolCalls: [{ id: "3", name: "big", arguments: '{"n":3}' }] } }],
    [
      { type: "text_delta", text: "finished" },
      { type: "reply", reply: { text: "finished" } },
    ],
  ]);

  const events: AgentStreamEvent[] = [];
  const stream = agentStream({
    llm,
    tools: [bigTool],
    system: "System prompt.",
    messages: initialHistory,
    context: {
      maxInputTokens: 250,
      keepLastTurns: 1,
      maxToolResultChars: 60,
    },
  });
  for await (const ev of stream) events.push(ev);
  const run = await stream.result();

  assert.deepEqual(initialHistory, initialSnapshot, "caller messages were never mutated");
  assert.equal(run.stopReason, "final");
  assert.equal(run.text, "finished");
  assert.ok((run.contextCompactions ?? 0) >= 1, "at least one compaction occurred");

  const compactionEvents = events.filter(
    (e): e is Extract<AgentStreamEvent, { type: "context_compacted" }> => e.type === "context_compacted",
  );
  assert.equal(compactionEvents.length, run.contextCompactions);
  for (const ce of compactionEvents) {
    assert.equal(ce.report.compacted, true);
    assert.ok(ce.report.tokensAfter < ce.report.tokensBefore);
    const stepStartIdx = events.findIndex((e) => e.type === "step_start" && e.step === ce.step);
    const ceIdx = events.indexOf(ce);
    assert.ok(stepStartIdx >= 0 && ceIdx > stepStartIdx, "context_compacted follows step_start for the same step");
  }

  // Primary system prompt must be stripped from run.messages, while compaction notices / turns stay valid.
  assert.equal(run.messages.some((m) => m.content === "System prompt."), false);
  for (let i = 0; i < seen.length; i++) {
    assert.equal(seen[i][0].role, "system");
    assert.equal(seen[i][0].content, "System prompt.");
    const systemCount = seen[i].filter((m) => m.role === "system").length;
    assert.ok(systemCount <= 2, `call ${i} must have at most 1 compaction notice (got ${systemCount} systems)`);
    const nonSystem = seen[i].filter((m) => m.role !== "system");
    assert.equal(nonSystem[0]?.role, "user", `call ${i} body must start with user`);
    assert.equal(nonSystem[0]?.content, "process 3 items", `call ${i} must preserve original task`);
    assert.equal(toAnthropicMessages(seen[i])[0]?.role, "user", `call ${i} Anthropic wire format starts with user`);
  }

  // Also test 4 consecutive compactions in agentRun: task stays pinned and only 1 notice exists.
  const fourStepLLM = scriptedCompleteLLM([
    { text: "", toolCalls: [{ id: "1", name: "big", arguments: '{"n":1}' }] },
    { text: "", toolCalls: [{ id: "2", name: "big", arguments: '{"n":2}' }] },
    { text: "", toolCalls: [{ id: "3", name: "big", arguments: '{"n":3}' }] },
    { text: "", toolCalls: [{ id: "4", name: "big", arguments: '{"n":4}' }] },
    { text: "all 4 done" },
  ]);
  const fourRun = await agentRun({
    llm: fourStepLLM.llm,
    tools: [bigTool],
    system: "System prompt.",
    messages: [{ role: "user", content: "THE TASK" }],
    context: {
      maxInputTokens: 200,
      keepLastTurns: 1,
      maxToolResultChars: 60,
    },
  });
  assert.equal(fourRun.stopReason, "final");
  assert.ok((fourRun.contextCompactions ?? 0) >= 2);
  for (let k = 0; k < fourStepLLM.seen.length; k++) {
    const msgs = fourStepLLM.seen[k];
    assert.ok(msgs.filter((m) => m.role === "system").length <= 2);
    const body = msgs.filter((m) => m.role !== "system");
    assert.equal(body[0]?.role, "user");
    assert.equal(body[0]?.content, "THE TASK");
    assert.equal(toAnthropicMessages(msgs)[0]?.role, "user");
  }

  // Also test agentRun reporting contextCompactions: 0 when configured but under budget.
  const noCompactRun = await agentRun({
    llm: scriptedCompleteLLM([{ text: "ok" }]).llm,
    system: "s",
    context: { maxInputTokens: 5000 },
  });
  assert.equal(noCompactRun.contextCompactions, 0);
});

// --- 5. Composable subagents: agentAsTool() --------------------------------

test("agentAsTool executes subagent with tools and structured output", async () => {
  const lookup = defineTool<{ key: string }>({
    name: "lookup",
    description: "Lookup key",
    parameters: { type: "object", properties: { key: { type: "string" } }, required: ["key"] },
    run: ({ key }) => `val:${key}`,
  });

  const subSchema: ParseSchema<{ found: string }> = {
    safeParse(v: unknown) {
      if (v && typeof v === "object" && typeof (v as any).found === "string") {
        return { success: true, data: { found: (v as any).found } };
      }
      return { success: false, error: { message: "expected { found: string }" } };
    },
  };

  const childSeen: ChatMessage[][] = [];
  let childStep = 0;
  const childLLM: LLM = {
    async complete(messages) {
      childSeen.push(structuredClone(messages));
      childStep++;
      if (childStep === 1) {
        return {
          text: "",
          toolCalls: [{ id: "k1", name: "lookup", arguments: '{"key":"alpha"}' }],
          usage: { input: 20, output: 10, cost: 0.001 },
        };
      }
      return {
        text: '{"found":"val:alpha"}',
        usage: { input: 30, output: 10, cost: 0.002 },
      };
    },
  };

  const researcher = agentAsTool({
    name: "research",
    description: "Research a topic",
    llm: childLLM,
    system: "Use lookup and return JSON.",
    tools: [lookup],
    schema: subSchema,
  });

  const { llm: parentLLM, seen: parentSeen } = scriptedCompleteLLM([
    {
      text: "",
      toolCalls: [
        {
          id: "p1",
          name: "research",
          arguments: JSON.stringify({ task: "Find alpha", context: "Focus on prod" }),
        },
      ],
      usage: { input: 40, output: 15, cost: 0.004 },
    },
    { text: "Alpha is val:alpha.", usage: { input: 50, output: 10, cost: 0.005 } },
  ]);

  const run = await agentRun({
    llm: parentLLM,
    tools: [researcher],
    system: "Delegate to research.",
  });

  assert.equal(run.stopReason, "final");
  assert.equal(run.text, "Alpha is val:alpha.");
  assert.ok(Math.abs(run.costUsd - 0.009) < 1e-12, "parent costUsd only counts parent model calls");
  assert.match(childSeen[0][1].content, /^Context:\nFocus on prod\n\nTask:\nFind alpha$/);

  const toolOutcome = JSON.parse(parentSeen[1][2].content);
  assert.equal(toolOutcome.ok, true);
  assert.deepEqual(toolOutcome.result, {
    text: '{"found":"val:alpha"}',
    output: { found: "val:alpha" },
    stopReason: "final",
    steps: 2,
    usage: { input: 50, output: 20, cost: 0.003 },
    costUsd: 0.003,
  });
});

test("agentAsTool shares Budget ceiling across parent and child and propagates parent AbortSignal", async () => {
  const sharedBudget = new Budget({ maxTokens: 100 });

  // Child takes 2 steps of 60 tokens each -> crosses 100 after step 1, stops with budget_exceeded on step 2.
  const childLLM: LLM = {
    async complete() {
      return {
        text: "",
        toolCalls: [{ id: "loop", name: "ping", arguments: "{}" }],
        usage: { input: 40, output: 20 },
      };
    },
  };
  const ping = defineTool({
    name: "ping",
    description: "ping",
    parameters: { type: "object", properties: {} },
    run: () => "pong",
  });

  const worker = agentAsTool({
    name: "worker",
    description: "Run work",
    llm: childLLM,
    system: "Work.",
    tools: [ping],
    budget: sharedBudget,
    maxSteps: 4,
  });

  const { llm: parentLLM, seen: parentSeen } = scriptedCompleteLLM([
    {
      text: "",
      toolCalls: [{ id: "w1", name: "worker", arguments: '{"task":"go"}' }],
      usage: { input: 30, output: 20 }, // 50 tokens used by parent before calling worker
    },
    { text: "should not be called because sharedBudget is exhausted" },
  ]);

  const run = await agentRun({
    llm: parentLLM,
    tools: [worker],
    system: "Parent.",
    budget: sharedBudget,
  });

  assert.equal(run.stopReason, "budget_exceeded");
  assert.equal(run.steps.length, 1, "parent did not make a second model call after child blew budget");
  assert.equal(run.toolErrors, 1, "child budget stop surfaced as failed tool call");
  assert.match(JSON.parse(run.messages[1].content).result, /Budget exceeded/);
  assert.equal(parentSeen.length, 1);

  // Parent AbortSignal / toolTimeoutMs cancels nested subagent run.
  let childSignalObserved: AbortSignal | undefined;
  const slowChild = agentAsTool({
    name: "slow_child",
    description: "Slow child",
    llm: {
      async complete(_msgs, o) {
        childSignalObserved = o?.signal;
        return await new Promise<LLMReply>((_resolve, reject) => {
          o?.signal?.addEventListener(
            "abort",
            () => reject(new DOMException("Child aborted", "AbortError")),
            { once: true },
          );
        });
      },
    },
    system: "Child.",
  });

  const ac = new AbortController();
  setTimeout(() => ac.abort(), 20);

  const abortedRun = await agentRun({
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "sc1", name: "slow_child", arguments: '{"task":"wait"}' }] },
      { text: "unreachable" },
    ]).llm,
    tools: [slowChild],
    system: "Parent.",
    signal: ac.signal,
  });

  assert.equal(abortedRun.stopReason, "aborted");
  assert.equal(childSignalObserved?.aborted, true);
  assert.equal(abortedRun.toolErrors, 1);
  assert.equal(abortedRun.steps.length, 1);
});

test("agentAsTool maps step_limit cleanly and throws on loop_detected / output_validation_failed / approval_required", async () => {
  const gated = defineTool({
    name: "danger",
    description: "Dangerous",
    parameters: { type: "object", properties: {} },
    needsApproval: true,
    run: () => "ok",
  });

  const stepLimitedChild = agentAsTool({
    name: "limited",
    description: "Limited",
    llm: scriptedCompleteLLM([
      { text: "partial", toolCalls: [{ id: "1", name: "missing", arguments: "{}" }] },
    ]).llm,
    system: "s",
    maxSteps: 1,
  });

  const gatedChild = agentAsTool({
    name: "gated_child",
    description: "Needs approval",
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "1", name: "danger", arguments: "{}" }] },
    ]).llm,
    system: "s",
    tools: [gated],
  });

  const invalidStructuredChild = agentAsTool({
    name: "bad_json_child",
    description: "Invalid JSON",
    llm: scriptedCompleteLLM([{ text: "not json" }]).llm,
    system: "s",
    schema: summarySchema,
    structuredAttempts: 1,
  });

  const { llm: parentLLM, seen } = scriptedCompleteLLM([
    {
      text: "",
      toolCalls: [
        { id: "1", name: "limited", arguments: '{"task":"a"}' },
        { id: "2", name: "gated_child", arguments: '{"task":"b"}' },
        { id: "3", name: "bad_json_child", arguments: '{"task":"c"}' },
      ],
    },
    { text: "done" },
  ]);

  const run = await agentRun({
    llm: parentLLM,
    tools: [stepLimitedChild, gatedChild, invalidStructuredChild],
    system: "s",
  });

  assert.equal(run.stopReason, "final");
  assert.equal(run.toolErrors, 2);

  const limitedMsg = JSON.parse(seen[1][2].content);
  assert.equal(limitedMsg.ok, true);
  assert.equal(limitedMsg.result.stopReason, "step_limit");
  assert.equal(limitedMsg.result.text, "partial");

  const gatedMsg = JSON.parse(seen[1][3].content);
  assert.equal(gatedMsg.ok, false);
  assert.match(gatedMsg.result, /Approval required/);

  const badJsonMsg = JSON.parse(seen[1][4].content);
  assert.equal(badJsonMsg.ok, false);
  assert.match(badJsonMsg.result, /Output validation failed/);
});

test("agentStream handles loop_detected and stopped_by_callback, and agent() throws when structured stops via onStep", async () => {
  const noop = defineTool({
    name: "noop",
    description: "noop",
    parameters: { type: "object", properties: {} },
    run: () => "ok",
  });

  const loopStream = agentStream({
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "1", name: "noop", arguments: "{}" }] },
      { text: "", toolCalls: [{ id: "2", name: "noop", arguments: "{}" }] },
    ]).llm,
    tools: [noop],
    system: "s",
    maxIdenticalToolCalls: 1,
  });
  const loopEvents: AgentStreamEvent[] = [];
  for await (const ev of loopStream) loopEvents.push(ev);
  const loopRun = await loopStream.result();
  assert.equal(loopRun.stopReason, "loop_detected");
  assert.equal(loopRun.steps[1].toolCalls[0].skipped, true);
  assert.equal(loopEvents.at(-1)?.type, "done");

  const cbStream = agentStream({
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "1", name: "noop", arguments: "{}" }] },
    ]).llm,
    tools: [noop],
    system: "s",
    onStep: () => true,
  });
  const cbRun = await cbStream.result();
  assert.equal(cbRun.stopReason, "stopped_by_callback");

  await assert.rejects(
    () =>
      agent({
        llm: scriptedCompleteLLM([{ text: '{"total":1,"label":"x"}' }]).llm,
        system: "s",
        schema: summarySchema,
        onStep: () => true,
      }),
    /Agent stopped \(stopped_by_callback\) before producing valid structured output/,
  );
});

test("agentAsTool propagates parent toolTimeoutMs and loop_detected errors", async () => {
  const ping = defineTool({
    name: "ping",
    description: "ping",
    parameters: { type: "object", properties: {} },
    run: () => "pong",
  });

  const slowChild = agentAsTool({
    name: "slow_sub",
    description: "Slow subagent",
    llm: {
      async complete(_msgs, o) {
        return await new Promise<LLMReply>((_resolve, reject) => {
          o?.signal?.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted by timeout", "AbortError")),
            { once: true },
          );
        });
      },
    },
    system: "s",
  });

  const loopingChild = agentAsTool({
    name: "loop_sub",
    description: "Looping subagent",
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "1", name: "ping", arguments: "{}" }] },
      { text: "", toolCalls: [{ id: "2", name: "ping", arguments: "{}" }] },
    ]).llm,
    tools: [ping],
    system: "s",
    maxIdenticalToolCalls: 1,
  });

  const { llm: parentLLM, seen } = scriptedCompleteLLM([
    {
      text: "",
      toolCalls: [
        { id: "c1", name: "slow_sub", arguments: '{"task":"hang"}' },
        { id: "c2", name: "loop_sub", arguments: '{"task":"loop"}' },
      ],
    },
    { text: "recovered" },
  ]);

  const run = await agentRun({
    llm: parentLLM,
    tools: [slowChild, loopingChild],
    system: "s",
    toolTimeoutMs: 25,
  });

  assert.equal(run.stopReason, "final");
  assert.equal(run.toolErrors, 2);
  assert.equal(run.steps[0].toolCalls[0].timedOut, true);
  assert.match(JSON.parse(seen[1][3].content).result, /Loop detected/);
});

test("public index exports all Wave 1 and Wave 2 runtime symbols", async () => {
  const pkg = await import("../src/index.ts");
  for (const name of [
    "openAIStreamEvents",
    "anthropicStreamEvents",
    "streamLLMReply",
    "resolveValidator",
    "parseStructuredReply",
    "structuredCorrectionPrompt",
    "STRUCTURED_SYSTEM_SUFFIX",
    "prepareToolCall",
    "runPreparedToolCall",
    "compactMessages",
    "estimateTokens",
    "estimateMessageTokens",
    "estimateMessagesTokens",
    "agent",
    "agentRun",
    "agentStream",
    "agentAsTool",
  ]) {
    assert.ok(name in pkg, `missing export ${name} from src/index.ts`);
  }
});

test("non-serializable tool results (circular objects and BigInt) fail safely instead of crashing", async () => {
  const circularTool = defineTool({
    name: "circular",
    description: "Returns circular object",
    parameters: { type: "object", properties: {} },
    run: () => {
      const obj: Record<string, unknown> = { ok: 1 };
      obj.self = obj;
      return obj;
    },
  });

  const bigintTool = defineTool({
    name: "bigint_tool",
    description: "Returns BigInt",
    parameters: { type: "object", properties: {} },
    run: () => BigInt(42),
  });

  const { llm, seen } = scriptedCompleteLLM([
    {
      text: "",
      toolCalls: [
        { id: "c1", name: "circular", arguments: "{}" },
        { id: "c2", name: "bigint_tool", arguments: "{}" },
      ],
    },
    { text: "recovered cleanly" },
  ]);

  const events: AgentStreamEvent[] = [];
  const stream = agentStream({
    llm,
    tools: [circularTool, bigintTool],
    system: "s",
    maxToolOutputChars: 100, // Even with maxToolOutputChars set, circular/BigInt must not crash
  });
  for await (const ev of stream) events.push(ev);
  const run = await stream.result();

  assert.equal(run.stopReason, "final");
  assert.equal(run.text, "recovered cleanly");
  assert.equal(run.toolErrors, 2);
  assert.equal(run.steps[0].toolCalls[0].ok, false);
  assert.equal(run.steps[0].toolCalls[1].ok, false);

  const endEvents = events.filter((e): e is Extract<AgentStreamEvent, { type: "tool_call_end" }> => e.type === "tool_call_end");
  assert.equal(endEvents[0].report.ok, false);
  assert.equal(endEvents[1].report.ok, false);

  const msg0 = JSON.parse(seen[1][2].content);
  assert.equal(msg0.ok, false);
  assert.match(msg0.result, /Tool circular returned a non-serializable result:/);
  const msg1 = JSON.parse(seen[1][3].content);
  assert.equal(msg1.ok, false);
  assert.match(msg1.result, /Tool bigint_tool returned a non-serializable result:/);
});

test("openAIStreamEvents and anthropicStreamEvents throw on provider error frames instead of returning partial text", async () => {
  async function* chunks(...parts: string[]) {
    for (const p of parts) yield p;
  }

  const openaiErr = openAIStreamEvents(
    chunks(
      `data: ${JSON.stringify({ choices: [{ delta: { content: "Hal" } }] })}\n`,
      `data: ${JSON.stringify({ error: { message: "Rate limit exceeded", type: "rate_limit_error" } })}\n`,
    ),
  );
  await assert.rejects(async () => {
    for await (const _ of openaiErr) {
      // drain
    }
  }, /Rate limit exceeded/);

  const anthropicErr = anthropicStreamEvents(
    chunks(
      `data: ${JSON.stringify({ type: "content_block_delta", delta: { type: "text_delta", text: "Hal" } })}\n`,
      `data: ${JSON.stringify({ type: "error", error: { type: "overloaded_error" } })}\n`,
    ),
  );
  await assert.rejects(async () => {
    for await (const _ of anthropicErr) {
      // drain
    }
  }, /overloaded_error/);

  // Verify agentStream rejects instead of stopping "final" with truncated "Hal" text.
  const failingStream = agentStream({
    llm: {
      async complete() {
        throw new Error("unused");
      },
      async *streamEvents() {
        yield* anthropicStreamEvents(
          chunks(
            `data: ${JSON.stringify({ type: "content_block_delta", delta: { type: "text_delta", text: "Hal" } })}\n`,
            `data: ${JSON.stringify({ type: "error", error: { type: "overloaded_error" } })}\n`,
          ),
        );
      },
    },
    system: "s",
  });
  await assert.rejects(failingStream.result(), /overloaded_error/);
});

test("AbortSignal interrupts a tool that ignores ctx.signal promptly", async () => {
  const uncooperative = defineTool({
    name: "ignore_abort",
    description: "Ignores ctx.signal and waits 1500ms",
    parameters: { type: "object", properties: {} },
    run: () =>
      new Promise((resolve) => {
        const t = setTimeout(() => resolve("too late"), 1500);
        t.unref();
      }),
  });

  const ac1 = new AbortController();
  setTimeout(() => ac1.abort(), 30);
  const start1 = performance.now();
  const outcome = await runPreparedToolCall(uncooperative, {}, { signal: ac1.signal });
  const elapsed1 = performance.now() - start1;
  assert.equal(outcome.ok, false);
  assert.equal(outcome.result, "Tool ignore_abort aborted");
  assert.ok(elapsed1 < 300, `expected prompt abort, took ${elapsed1}ms`);

  const ac2 = new AbortController();
  setTimeout(() => ac2.abort(), 30);
  const start2 = performance.now();
  const run = await agentRun({
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "1", name: "ignore_abort", arguments: "{}" }] },
      { text: "unreachable" },
    ]).llm,
    tools: [uncooperative],
    system: "s",
    signal: ac2.signal,
  });
  const elapsed2 = performance.now() - start2;
  assert.equal(run.stopReason, "aborted");
  assert.equal(run.toolErrors, 1);
  assert.ok(elapsed2 < 300, `expected agentRun abort before 1500ms tool resolved, took ${elapsed2}ms`);
});

test("2-turn agentRun continuation with compaction keeps Anthropic user-first and strictly alternating roles", async () => {
  const tool = defineTool<{ q: string }>({
    name: "lookup",
    description: "Lookup",
    parameters: { type: "object", properties: { q: { type: "string" } }, required: ["q"] },
    run: ({ q }) => `result:${q}:` + "z".repeat(200),
  });

  const run1 = await agentRun({
    llm: scriptedCompleteLLM([
      { text: "", toolCalls: [{ id: "1", name: "lookup", arguments: '{"q":"one"}' }] },
      { text: "Long first answer " + "a".repeat(300) },
    ]).llm,
    tools: [tool],
    system: "Sys",
    messages: [{ role: "user", content: "Turn 1" }],
  });

  const turn2 = scriptedCompleteLLM([{ text: "Turn 2 answer" }]);
  const run2 = await agentRun({
    llm: turn2.llm,
    tools: [tool],
    system: "Sys",
    messages: [...run1.messages, { role: "user", content: "Turn 2" }],
    context: { maxInputTokens: 90, keepLastTurns: 1, maxToolResultChars: 50 },
  });

  assert.equal(run2.stopReason, "final");
  assert.ok((run2.contextCompactions ?? 0) >= 1);
  const anthropic = toAnthropicMessages(turn2.seen[0]);
  assert.ok(anthropic.length >= 1);
  assert.equal(anthropic[0].role, "user");
  for (let i = 1; i < anthropic.length; i++) {
    assert.notEqual(anthropic[i].role, anthropic[i - 1].role);
  }
});

test("abort during tool execution on maxSteps:1 or resumed maxSteps:0 stops aborted and skips queued tools", async () => {
  let t2Runs = 0;
  const ac1 = new AbortController();
  const t1 = defineTool({
    name: "t1",
    description: "aborts mid-run",
    parameters: { type: "object", properties: {} },
    run: () => {
      ac1.abort();
      return "t1-done";
    },
  });
  const t2 = defineTool({
    name: "t2",
    description: "must not run after abort",
    parameters: { type: "object", properties: {} },
    run: () => {
      t2Runs++;
      return "t2-side-effect";
    },
  });

  const run1 = await agentRun({
    llm: scriptedCompleteLLM([
      {
        text: "partial",
        toolCalls: [
          { id: "1", name: "t1", arguments: "{}" },
          { id: "2", name: "t2", arguments: "{}" },
        ],
      },
    ]).llm,
    tools: [t1, t2],
    system: "s",
    maxSteps: 1,
    toolConcurrency: 1,
    signal: ac1.signal,
  });

  assert.equal(run1.stopReason, "aborted");
  assert.equal(run1.text, "");
  assert.equal(t2Runs, 0, "queued tool t2 must not execute side effects after abort");
  assert.equal(run1.steps[0].toolCalls[1].ok, false);
  assert.equal(run1.messages.filter((m) => m.role === "tool").length, 2);
  assert.match(JSON.parse(run1.messages.at(-1)!.content).result, /Tool t2 aborted/);

  // agent() on maxSteps: 1 when aborted during tool execution throws AbortError instead of returning partial text.
  const ac2 = new AbortController();
  const slow = defineTool({
    name: "slow",
    description: "aborts",
    parameters: { type: "object", properties: {} },
    run: () => {
      ac2.abort();
      return "ok";
    },
  });
  await assert.rejects(
    () =>
      agent({
        llm: scriptedCompleteLLM([
          { text: "partial", toolCalls: [{ id: "1", name: "slow", arguments: "{}" }] },
        ]).llm,
        tools: [slow],
        system: "s",
        maxSteps: 1,
        signal: ac2.signal,
      }),
    (err: unknown) => err instanceof Error && err.name === "AbortError",
  );

  // maxSteps: 0 after resumedToolCalls that aborted also reports "aborted".
  const ac3 = new AbortController();
  const resumedAbortRun = await agentRun({
    llm: {
      async complete() {
        throw new Error("must not call");
      },
    },
    tools: [
      defineTool({
        name: "res_abort",
        description: "aborts on resume",
        parameters: { type: "object", properties: {} },
        run: () => {
          ac3.abort();
          return "done";
        },
      }),
    ],
    system: "s",
    maxSteps: 0,
    signal: ac3.signal,
    messages: [{ role: "assistant", content: "", toolCalls: [{ id: "r1", name: "res_abort", arguments: "{}" }] }],
  });
  assert.equal(resumedAbortRun.stopReason, "aborted");
});
