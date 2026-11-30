import type { ChatMessage, ToolCallResult } from "../llm.ts";
import { prepareToolCall, runPreparedToolCall, type Tool } from "../tools.ts";
import { decideApproval, deniedResult, type ApprovalSource, type ToolApprovalRequest } from "./approval.ts";
import { SKIPPED_RESULT } from "./loop-guard.ts";
import type { ToolCallReport } from "./types.ts";

// Everything the loop does with a reply's tool calls. Each call that is settled
// gets a report entry and a `tool` message answering it in the history.

/** Where tool calls are looked up, decided, reported and answered. */
export interface ToolCallContext extends ApprovalSource {
  tools: Tool<any, unknown>[];
  /** The history; each settled call is answered here. */
  messages: ChatMessage[];
  /** Each settled call is reported here. */
  reports: ToolCallReport[];
  /** Max concurrent approved tool executions within this batch (default 1). */
  concurrency?: number;
  /** Propagated cancellation signal for tool execution. */
  signal?: AbortSignal;
  /** Default per-call timeout in ms when a tool does not set its own `timeoutMs`. */
  toolTimeoutMs?: number;
  /** Default output char cap when a tool does not set its own `maxOutputChars`. */
  maxToolOutputChars?: number;
  /** Fired right as each approved tool call starts executing. */
  onToolCallStart?: (info: { id: string; name: string; args: Record<string, unknown> }) => void;
  /** Fired as each settled call finishes (including failed-prepare and denied calls). */
  onToolCallEnd?: (report: ToolCallReport, result: unknown) => void;
}

interface SettledCall {
  report: ToolCallReport;
  result: unknown;
  content: string;
}

interface ApprovedCall {
  index: number;
  call: ToolCallResult;
  tool: Tool<any, unknown>;
  args: Record<string, unknown>;
}

function serializeToolPayload(
  name: string,
  ok: boolean,
  result: unknown,
): { ok: boolean; result: unknown; content: string } {
  try {
    return { ok, result, content: JSON.stringify({ ok, result }) };
  } catch (err) {
    const msg = `Tool ${name} returned a non-serializable result: ${err instanceof Error ? err.message : String(err)}`;
    return { ok: false, result: msg, content: JSON.stringify({ ok: false, result: msg }) };
  }
}

/**
 * Settle tool calls: prepare & decide approvals in original order, run approved
 * calls with bounded concurrency, and commit reports & tool messages in strict
 * original `calls` order. Returns calls still waiting for an approval — those
 * are left unanswered in the history so a later run can pick them up.
 */
export async function settleToolCalls(calls: ToolCallResult[], ctx: ToolCallContext): Promise<ToolApprovalRequest[]> {
  const limit = ctx.concurrency ?? 1;
  if (!(limit === Infinity || (Number.isInteger(limit) && limit >= 1))) {
    throw new RangeError("toolConcurrency must be an integer >= 1 or Infinity");
  }

  const pending: ToolApprovalRequest[] = [];
  const settled: (SettledCall | undefined)[] = Array.from({ length: calls.length });
  const approvedQueue: ApprovedCall[] = [];

  // Phase 1: prepare and resolve approvals in original `calls` order.
  for (let i = 0; i < calls.length; i++) {
    const call = calls[i];
    const prepared = prepareToolCall(ctx.tools, call.name, call.arguments);
    if (!prepared.ok) {
      const serialized = serializeToolPayload(call.name, false, prepared.result);
      const report: ToolCallReport = { name: call.name, ok: serialized.ok, ms: 0, id: call.id };
      settled[i] = { report, result: serialized.result, content: serialized.content };
      ctx.onToolCallEnd?.(report, serialized.result);
      continue;
    }

    const request: ToolApprovalRequest = { id: call.id, name: call.name, args: prepared.args };
    const verdict = await decideApproval(prepared.tool, request, ctx);
    if (verdict.status === "pending") {
      pending.push(request);
    } else if (verdict.status === "denied") {
      const serialized = serializeToolPayload(call.name, false, deniedResult(verdict.reason));
      const report: ToolCallReport = { name: call.name, ok: serialized.ok, ms: 0, id: call.id, denied: true };
      settled[i] = { report, result: serialized.result, content: serialized.content };
      ctx.onToolCallEnd?.(report, serialized.result);
    } else {
      approvedQueue.push({ index: i, call, tool: prepared.tool, args: prepared.args });
    }
  }

  // Phase 2: execute approved calls with bounded concurrency.
  if (approvedQueue.length > 0) {
    let next = 0;
    const worker = async (): Promise<void> => {
      while (next < approvedQueue.length) {
        const { index, call, tool, args } = approvedQueue[next++];
        if (ctx.signal?.aborted) {
          const serialized = serializeToolPayload(call.name, false, `Tool ${call.name} aborted`);
          const report: ToolCallReport = {
            name: call.name,
            ok: false,
            ms: 0,
            id: call.id,
          };
          settled[index] = { report, result: serialized.result, content: serialized.content };
          ctx.onToolCallEnd?.(report, serialized.result);
          continue;
        }
        ctx.onToolCallStart?.({ id: call.id, name: call.name, args });
        const started = performance.now();
        const outcome = await runPreparedToolCall(tool, args, {
          signal: ctx.signal,
          callId: call.id,
          timeoutMs: ctx.toolTimeoutMs,
          maxOutputChars: ctx.maxToolOutputChars,
        });
        const serialized = serializeToolPayload(call.name, outcome.ok, outcome.result);
        const report: ToolCallReport = {
          name: call.name,
          ok: serialized.ok,
          ms: Math.round(performance.now() - started),
          id: call.id,
          ...(outcome.timedOut ? { timedOut: true } : {}),
          ...(outcome.truncated ? { truncated: true } : {}),
        };
        settled[index] = { report, result: serialized.result, content: serialized.content };
        ctx.onToolCallEnd?.(report, serialized.result);
      }
    };
    const workerCount = Math.min(limit, approvedQueue.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
  }

  // Phase 3: commit reports and tool messages in strict original `calls` order.
  for (const entry of settled) {
    if (!entry) continue;
    answer(ctx, entry.report, entry.content);
  }

  return pending;
}

/** Answer every call without running it, so the history stays valid to continue from. */
export function skipToolCalls(calls: ToolCallResult[], ctx: Pick<ToolCallContext, "messages" | "reports">): void {
  for (const call of calls) {
    const serialized = serializeToolPayload(call.name, false, SKIPPED_RESULT);
    answer(ctx, { name: call.name, ok: false, ms: 0, id: call.id, skipped: true }, serialized.content);
  }
}

/**
 * The tool calls at the end of a history that nothing answered yet: the last
 * assistant message's calls, minus those with a `tool` message after it. That is
 * how a run paused for approval (or stopped by `onStep`) leaves its history.
 */
export function unansweredToolCalls(messages: ChatMessage[]): ToolCallResult[] {
  const answered = new Set<string | undefined>();
  let i = messages.length - 1;
  for (; i >= 0 && messages[i].role === "tool"; i--) answered.add(messages[i].toolCallId);
  const last = messages[i];
  if (last?.role !== "assistant" || !last.toolCalls?.length) return [];
  return last.toolCalls.filter((call) => !answered.has(call.id));
}

function answer(
  ctx: Pick<ToolCallContext, "messages" | "reports">,
  report: ToolCallReport,
  content: string,
): void {
  ctx.reports.push(report);
  ctx.messages.push({ role: "tool", toolCallId: report.id, content });
}
