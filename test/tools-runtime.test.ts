import { test } from "node:test";
import assert from "node:assert/strict";
import {
  defineTool,
  executeTool,
  runPreparedToolCall,
  type ToolExecutionContext,
} from "../src/tools.ts";

test("runPreparedToolCall clears timeout timer when tool settles promptly", async () => {
  const fast = defineTool<{ x: number }>({
    name: "fast",
    description: "fast",
    parameters: { type: "object", properties: { x: { type: "number" } }, required: ["x"] },
    run: async ({ x }) => x + 1,
  });

  // Huge timeout would hang the test runner if the timer were not cleared in finally.
  const outcome = await runPreparedToolCall(fast, { x: 41 }, { timeoutMs: 60_000 });
  assert.deepEqual(outcome, { ok: true, result: 42 });
  assert.equal("timedOut" in outcome, false);
  assert.equal("truncated" in outcome, false);
});

test("runPreparedToolCall times out on non-cooperative hanging promises and aborts context.signal", async () => {
  let receivedCtx: ToolExecutionContext | undefined;
  const hanging = defineTool({
    name: "hanging",
    description: "never resolves",
    parameters: { type: "object" },
    run: (_args, ctx) => {
      receivedCtx = ctx;
      return new Promise(() => {
        // Intentionally ignores ctx.signal and never settles.
      });
    },
  });

  const outcome = await runPreparedToolCall(hanging, {}, { timeoutMs: 20 });
  assert.equal(outcome.ok, false);
  assert.equal(outcome.timedOut, true);
  assert.equal(outcome.result, "Tool hanging timed out after 20ms");
  assert.equal(receivedCtx?.signal?.aborted, true);
  assert.match(String(receivedCtx?.signal?.reason), /Tool hanging timed out after 20ms/);
});

test("runPreparedToolCall swallows late rejection of orphaned timed-out tool promise", async () => {
  let rejectOrphaned!: (err: Error) => void;
  const lateReject = defineTool({
    name: "late_reject",
    description: "rejects after timeout",
    parameters: { type: "object" },
    run: () =>
      new Promise((_, reject) => {
        rejectOrphaned = reject;
      }),
  });

  const outcome = await runPreparedToolCall(lateReject, {}, { timeoutMs: 15 });
  assert.equal(outcome.ok, false);
  assert.equal(outcome.timedOut, true);

  // Trigger late rejection and yield so Node would surface any UnhandledPromiseRejection.
  rejectOrphaned(new Error("late boom"));
  await new Promise((r) => setTimeout(r, 20));
});

test("runPreparedToolCall returns timedOut even when abort listener rejects synchronously on timeout", async () => {
  const abortRejecting = defineTool({
    name: "abort_rejecting",
    description: "rejects on abort",
    parameters: { type: "object" },
    run: (_args, ctx) =>
      new Promise((_, reject) => {
        ctx?.signal?.addEventListener("abort", () => reject(ctx.signal?.reason), { once: true });
      }),
  });

  const outcome = await runPreparedToolCall(abortRejecting, {}, { timeoutMs: 15 });
  assert.equal(outcome.ok, false);
  assert.equal(outcome.timedOut, true);
  assert.equal(outcome.result, "Tool abort_rejecting timed out after 15ms");
});

test("non-positive timeoutMs times out immediately without running tool", async () => {
  let ran = false;
  const t = defineTool({
    name: "instant_timeout",
    description: "t",
    parameters: { type: "object" },
    run: () => {
      ran = true;
      return "ok";
    },
  });

  const zero = await runPreparedToolCall(t, {}, { timeoutMs: 0 });
  assert.deepEqual(zero, { ok: false, result: "Tool instant_timeout timed out after 0ms", timedOut: true });
  assert.equal(ran, false);

  const negative = await executeTool([t], "instant_timeout", "{}", { timeoutMs: -5 });
  assert.deepEqual(negative, { ok: false, result: "Tool instant_timeout timed out after -5ms", timedOut: true });
  assert.equal(ran, false);
});

test("per-tool timeoutMs and maxOutputChars take precedence over RunToolOptions", async () => {
  const shortTimeout = defineTool({
    name: "short_timeout",
    description: "per-tool timeout overrides longer opts timeout",
    parameters: { type: "object" },
    timeoutMs: 15,
    run: () => new Promise((r) => setTimeout(() => r("done"), 100)),
  });
  const t1 = await runPreparedToolCall(shortTimeout, {}, { timeoutMs: 5_000 });
  assert.equal(t1.ok, false);
  assert.equal(t1.timedOut, true);
  assert.equal(t1.result, "Tool short_timeout timed out after 15ms");

  const longTimeout = defineTool({
    name: "long_timeout",
    description: "per-tool timeout overrides shorter opts timeout",
    parameters: { type: "object" },
    timeoutMs: 200,
    run: () => new Promise((r) => setTimeout(() => r("completed"), 25)),
  });
  const t2 = await runPreparedToolCall(longTimeout, {}, { timeoutMs: 5 });
  assert.deepEqual(t2, { ok: true, result: "completed" });

  const perToolCap = defineTool({
    name: "capped",
    description: "per-tool maxOutputChars wins",
    parameters: { type: "object" },
    maxOutputChars: 4,
    run: () => "abcdefgh",
  });
  const c1 = await runPreparedToolCall(perToolCap, {}, { maxOutputChars: 100 });
  assert.deepEqual(c1, { ok: true, result: "abcd… [truncated 4 chars]", truncated: true });

  const largerPerToolCap = defineTool({
    name: "larger_cap",
    description: "larger per-tool cap wins over smaller opts cap",
    parameters: { type: "object" },
    maxOutputChars: 10,
    run: () => "abcdefgh",
  });
  const c2 = await runPreparedToolCall(largerPerToolCap, {}, { maxOutputChars: 3 });
  assert.deepEqual(c2, { ok: true, result: "abcdefgh" });
});

test("AbortSignal forwarding works for pre-aborted and mid-flight signals and cleans up listeners", async () => {
  const pre = new AbortController();
  pre.abort("already cancelled");

  let observedPreAborted = false;
  let observedPreReason: unknown;
  const checkPre = defineTool({
    name: "check_pre",
    description: "checks signal",
    parameters: { type: "object" },
    run: (_args, ctx) => {
      observedPreAborted = ctx?.signal?.aborted ?? false;
      observedPreReason = ctx?.signal?.reason;
      return "ok";
    },
  });
  const preRes = await runPreparedToolCall(checkPre, {}, { signal: pre.signal });
  assert.deepEqual(preRes, { ok: true, result: "ok" });
  assert.equal(observedPreAborted, true);
  assert.equal(observedPreReason, "already cancelled");

  // Mid-flight abort forwarding
  const mid = new AbortController();
  const midTool = defineTool({
    name: "mid",
    description: "aborts mid-flight",
    parameters: { type: "object" },
    run: (_args, ctx) =>
      new Promise((_, reject) => {
        ctx?.signal?.addEventListener("abort", () => reject(new Error(String(ctx.signal?.reason))), { once: true });
      }),
  });
  const pending = runPreparedToolCall(midTool, {}, { signal: mid.signal });
  mid.abort("user stopped");
  const midRes = await pending;
  assert.deepEqual(midRes, { ok: false, result: "Tool mid failed: user stopped" });

  // Listener cleanup check across success and failure
  const cleanController = new AbortController();
  let added = 0;
  let removed = 0;
  const origAdd = cleanController.signal.addEventListener.bind(cleanController.signal);
  const origRemove = cleanController.signal.removeEventListener.bind(cleanController.signal);
  cleanController.signal.addEventListener = ((...args: Parameters<AbortSignal["addEventListener"]>) => {
    added++;
    return origAdd(...args);
  }) as AbortSignal["addEventListener"];
  cleanController.signal.removeEventListener = ((...args: Parameters<AbortSignal["removeEventListener"]>) => {
    removed++;
    return origRemove(...args);
  }) as AbortSignal["removeEventListener"];

  const okTool = defineTool({
    name: "ok_tool",
    description: "ok",
    parameters: { type: "object" },
    run: () => "ok",
  });
  const failTool = defineTool({
    name: "fail_tool",
    description: "throws",
    parameters: { type: "object" },
    run: () => {
      throw new Error("boom");
    },
  });

  await runPreparedToolCall(okTool, {}, { signal: cleanController.signal });
  await runPreparedToolCall(failTool, {}, { signal: cleanController.signal });
  assert.equal(added, 2);
  assert.equal(removed, 2);
});

test("callId is forwarded when supplied and omitted when undefined", async () => {
  let seenContext: ToolExecutionContext | undefined;
  const inspect = defineTool({
    name: "inspect",
    description: "inspects context",
    parameters: { type: "object" },
    run: (_args, ctx) => {
      seenContext = ctx;
      return "ok";
    },
  });

  await runPreparedToolCall(inspect, {}, { callId: "call_123" });
  assert.equal(seenContext?.callId, "call_123");
  assert.ok(seenContext?.signal instanceof AbortSignal);

  await runPreparedToolCall(inspect, {});
  assert.equal("callId" in (seenContext ?? {}), false);
  assert.ok(seenContext?.signal instanceof AbortSignal);
});

test("maxOutputChars caps long strings and serialized JSON objects without modifying short or undefined results", async () => {
  const strTool = defineTool<{ text: string }>({
    name: "str",
    description: "returns string",
    parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"] },
    run: ({ text }) => text,
  });

  const exact = await executeTool([strTool], "str", JSON.stringify({ text: "12345" }), { maxOutputChars: 5 });
  assert.deepEqual(exact, { ok: true, result: "12345" });
  assert.equal("truncated" in exact, false);

  const over = await executeTool([strTool], "str", JSON.stringify({ text: "123456789" }), { maxOutputChars: 5 });
  assert.deepEqual(over, { ok: true, result: "12345… [truncated 4 chars]", truncated: true });

  const objTool = defineTool({
    name: "obj",
    description: "returns object",
    parameters: { type: "object" },
    run: () => ({ alpha: 1, beta: "long-value" }),
  });

  const objWithin = await executeTool([objTool], "obj", "{}", { maxOutputChars: 100 });
  assert.deepEqual(objWithin, { ok: true, result: { alpha: 1, beta: "long-value" } });
  assert.equal("truncated" in objWithin, false);

  const serialized = JSON.stringify({ alpha: 1, beta: "long-value" });
  const objOver = await executeTool([objTool], "obj", "{}", { maxOutputChars: 10 });
  assert.deepEqual(objOver, {
    ok: true,
    result: `${serialized.slice(0, 10)}… [truncated ${serialized.length - 10} chars]`,
    truncated: true,
  });

  const undefTool = defineTool({
    name: "undef",
    description: "returns undefined",
    parameters: { type: "object" },
    run: () => undefined,
  });
  const undefOutcome = await executeTool([undefTool], "undef", "{}", { maxOutputChars: 5 });
  assert.deepEqual(undefOutcome, { ok: true, result: undefined });
  assert.equal("truncated" in undefOutcome, false);
});

test("executeTool forwards RunToolOptions and preserves backward compatibility for missing/invalid tools", async () => {
  let gotCallId: string | undefined;
  const echo = defineTool<{ msg: string }>({
    name: "echo",
    description: "echoes",
    parameters: { type: "object", properties: { msg: { type: "string" } }, required: ["msg"] },
    run: ({ msg }, ctx) => {
      gotCallId = ctx?.callId;
      return msg;
    },
  });

  const ok = await executeTool([echo], "echo", '{"msg":"hello world"}', {
    callId: "c-42",
    maxOutputChars: 5,
  });
  assert.equal(gotCallId, "c-42");
  assert.deepEqual(ok, { ok: true, result: "hello… [truncated 6 chars]", truncated: true });

  const unknown = await executeTool([echo], "missing", "{}", { callId: "c-43" });
  assert.deepEqual(unknown, { ok: false, result: "Unknown tool: missing" });
});
