import { compactMessages } from "../context.ts";
import { streamLLMReply, type ChatMessage, type LLMReply, type ToolCallResult } from "../llm.ts";
import {
  STRUCTURED_SYSTEM_SUFFIX,
  parseStructuredReply,
  resolveValidator,
  structuredCorrectionPrompt,
} from "../structured.ts";
import { toolSchema } from "../tools.ts";
import type { Budget } from "../budget.ts";
import type { ToolApprovalRequest } from "./approval.ts";
import { LoopGuard, type RepeatedToolCall } from "./loop-guard.ts";
import { runTotals } from "./report.ts";
import { settleToolCalls, skipToolCalls, unansweredToolCalls, type ToolCallContext } from "./tool-calls.ts";
import type { AgentOptions, AgentRun, AgentStream, AgentStreamEvent, RunStep, StopReason, ToolCallReport } from "./types.ts";

const DEFAULT_MAX_STEPS = 8;

/** A finished loop: the report, plus the error behind the stop when there was one. */
export interface LoopOutcome<TOutput = unknown> {
  run: AgentRun<TOutput>;
  /** What was thrown to cause a `"budget_exceeded"` or `"aborted"` stop, exactly
   *  as thrown, so `agent()` can rethrow it. Unset when the signal was found
   *  aborted between steps: nothing threw. */
  cause?: unknown;
}

/**
 * Run the agent loop and resolve once it finishes with its full `LoopOutcome`.
 */
export async function runLoop<TOutput = unknown>(opts: AgentOptions<TOutput>): Promise<LoopOutcome<TOutput>> {
  const gen = executeLoop(opts, false, opts.signal);
  while (true) {
    const next = await gen.next();
    if (next.done) return next.value;
  }
}

/**
 * Run the same agent loop while streaming `AgentStreamEvent`s as each step,
 * compaction, token delta, and tool call unfolds.
 */
export function streamLoop<TOutput = unknown>(opts: AgentOptions<TOutput>): AgentStream<TOutput> {
  let started = false;
  let finished = false;
  let settledRun: AgentRun<TOutput> | undefined;
  let settledError: unknown;
  let hasError = false;
  let waiters: Array<{ resolve: (run: AgentRun<TOutput>) => void; reject: (err: unknown) => void }> = [];

  const notifyWaiters = () => {
    const list = waiters;
    waiters = [];
    for (const waiter of list) {
      if (hasError) waiter.reject(settledError);
      else if (settledRun !== undefined) waiter.resolve(settledRun);
      else waiter.reject(new Error("AgentStream closed before completion"));
    }
  };

  const drive = async function* (): AsyncGenerator<AgentStreamEvent<TOutput>> {
    const streamController = new AbortController();
    const userSignal = opts.signal;
    if (userSignal?.aborted) {
      streamController.abort(userSignal.reason);
    }
    const onUserAbort =
      userSignal && !userSignal.aborted
        ? () => streamController.abort(userSignal.reason)
        : undefined;
    if (userSignal && onUserAbort) {
      userSignal.addEventListener("abort", onUserAbort, { once: true });
    }

    const gen = executeLoop(opts, true, streamController.signal, (outcome) => {
      settledRun = outcome.run;
    });

    try {
      for await (const event of gen) {
        yield event;
      }
      finished = true;
      notifyWaiters();
    } catch (err) {
      hasError = true;
      settledError = err;
      finished = true;
      notifyWaiters();
      throw err;
    } finally {
      if (userSignal && onUserAbort) {
        userSignal.removeEventListener("abort", onUserAbort);
      }
      if (!finished) {
        if (settledRun === undefined && !hasError && !streamController.signal.aborted) {
          streamController.abort();
        }
        finished = true;
        notifyWaiters();
      }
    }
  };

  let resultPromise: Promise<AgentRun<TOutput>> | undefined;

  return {
    [Symbol.asyncIterator]() {
      if (started) {
        throw new Error("AgentStream can only be iterated once");
      }
      started = true;
      return drive();
    },
    result() {
      if (resultPromise) return resultPromise;
      resultPromise = (async () => {
        // Yield a microtask so callers can call `stream.result()` right before `for await (const ev of stream)`.
        await Promise.resolve();
        if (finished) {
          if (hasError) throw settledError;
          if (settledRun !== undefined) return settledRun;
          throw new Error("AgentStream closed before completion");
        }
        if (!started) {
          started = true;
          for await (const _ of drive()) {
            // drain
          }
          if (hasError) throw settledError;
          if (settledRun !== undefined) return settledRun;
          throw new Error("AgentStream closed before completion");
        }
        return await new Promise<AgentRun<TOutput>>((resolve, reject) => {
          waiters.push({ resolve, reject });
        });
      })();
      return resultPromise;
    },
  };
}

/**
 * Shared agent loop core used by `agentRun`, `agent`, and `agentStream`:
 * system → pre-step checks & context compaction → model → onStep →
 * structured validation or tool calls → repeat.
 */
async function* executeLoop<TOutput = unknown>(
  opts: AgentOptions<TOutput>,
  streaming: boolean,
  signal: AbortSignal | undefined,
  onOutcome?: (outcome: LoopOutcome<TOutput>) => void,
): AsyncGenerator<AgentStreamEvent<TOutput>, LoopOutcome<TOutput>> {
  if (
    opts.structuredAttempts !== undefined &&
    (!Number.isInteger(opts.structuredAttempts) || opts.structuredAttempts < 1)
  ) {
    throw new RangeError("structuredAttempts must be an integer >= 1");
  }
  if (
    opts.toolConcurrency !== undefined &&
    !(opts.toolConcurrency === Infinity || (Number.isInteger(opts.toolConcurrency) && opts.toolConcurrency >= 1))
  ) {
    throw new RangeError("toolConcurrency must be an integer >= 1 or Infinity");
  }

  const maxSteps = opts.maxSteps ?? DEFAULT_MAX_STEPS;
  const guard = opts.maxIdenticalToolCalls === undefined ? undefined : new LoopGuard(opts.maxIdenticalToolCalls);
  const structuredMode = opts.schema !== undefined || opts.validate !== undefined;
  const validator = structuredMode
    ? resolveValidator<TOutput>({ schema: opts.schema, validate: opts.validate })
    : undefined;
  const maxStructuredAttempts = opts.structuredAttempts ?? 2;

  const system: ChatMessage = {
    role: "system",
    content: validator ? opts.system + STRUCTURED_SYSTEM_SUFFIX : opts.system,
  };
  const messages: ChatMessage[] = [system, ...(opts.messages ?? [])];
  const steps: RunStep[] = [];
  const resumedToolCalls: ToolCallReport[] = [];
  let contextCompactions = 0;

  const toolCallCtx = (reports: ToolCallReport[]): Omit<ToolCallContext, "onToolCallStart" | "onToolCallEnd"> => ({
    tools: opts.tools ?? [],
    messages,
    reports,
    approvals: opts.approvals,
    approveToolCall: opts.approveToolCall,
    concurrency: opts.toolConcurrency,
    signal,
    toolTimeoutMs: opts.toolTimeoutMs,
    maxToolOutputChars: opts.maxToolOutputChars,
  });

  async function* finish(
    stopReason: StopReason,
    text: string,
    detail: {
      cause?: unknown;
      budgetExceeded?: string;
      repeatedToolCall?: RepeatedToolCall;
      pendingApprovals?: ToolApprovalRequest[];
      output?: TOutput;
      hasOutput?: boolean;
      outputValidationError?: string;
    } = {},
  ): AsyncGenerator<AgentStreamEvent<TOutput>, LoopOutcome<TOutput>> {
    const run: AgentRun<TOutput> = {
      text,
      steps,
      ...runTotals(steps, resumedToolCalls),
      stopReason,
      ...(detail.budgetExceeded !== undefined ? { budgetExceeded: detail.budgetExceeded } : {}),
      // Dropped by identity, not position: `onStep` is handed the live array.
      messages: messages.filter((message) => message !== system),
      ...(detail.repeatedToolCall ? { repeatedToolCall: detail.repeatedToolCall } : {}),
      ...(detail.pendingApprovals ? { pendingApprovals: detail.pendingApprovals } : {}),
      ...(resumedToolCalls.length ? { resumedToolCalls } : {}),
      ...(detail.hasOutput ? { output: detail.output } : {}),
      ...(detail.outputValidationError !== undefined ? { outputValidationError: detail.outputValidationError } : {}),
      ...(opts.context ? { contextCompactions } : {}),
    };
    const outcome: LoopOutcome<TOutput> = {
      run,
      ...(detail.cause !== undefined ? { cause: detail.cause } : {}),
    };
    onOutcome?.(outcome);
    if (streaming) {
      yield { type: "done", run };
    }
    return outcome;
  }

  const unanswered = unansweredToolCalls(messages);
  if (unanswered.length) {
    if (signal?.aborted) return yield* finish("aborted", "");
    const pendingApprovals = yield* settleWithEvents("resumed", unanswered, toolCallCtx(resumedToolCalls), streaming);
    if (pendingApprovals.length) return yield* finish("approval_required", "", { pendingApprovals });
    if (signal?.aborted) return yield* finish("aborted", "");
  }

  let lastText = "";
  let validationFailures = 0;
  let lastValidationError: string | undefined;

  for (let index = 0; index < maxSteps; index++) {
    if (signal?.aborted) return yield* finish("aborted", "");
    const exhausted = budgetFailure(opts.budget);
    if (exhausted) {
      return yield* finish("budget_exceeded", "", {
        cause: exhausted.error,
        budgetExceeded: errorMessage(exhausted.error),
      });
    }

    if (streaming) {
      yield { type: "step_start", step: index };
    }

    if (opts.context) {
      const { messages: compacted, report } = await compactMessages(messages, opts.context);
      if (report.compacted) {
        // Keep the live `messages` reference intact; `compacted[0]` remains `system`.
        messages.splice(0, messages.length, ...compacted);
        contextCompactions++;
        if (streaming) {
          yield { type: "context_compacted", step: index, report };
        }
      }
      if (signal?.aborted) return yield* finish("aborted", "");
    }

    const started = performance.now();
    const callOpts = {
      tools: opts.tools?.length ? opts.tools.map(toolSchema) : undefined,
      signal,
    };
    let reply: LLMReply | undefined;
    let sawReply = false;
    try {
      if (streaming) {
        for await (const ev of streamLLMReply(opts.llm, messages, callOpts)) {
          if (ev.type === "text_delta") {
            yield { type: "text_delta", step: index, text: ev.text };
          } else if (ev.type === "tool_call_delta") {
            yield {
              type: "tool_call_delta",
              step: index,
              index: ev.index,
              ...(ev.id !== undefined ? { id: ev.id } : {}),
              ...(ev.name !== undefined ? { name: ev.name } : {}),
              argumentsDelta: ev.argumentsDelta,
            };
          } else if (ev.type === "reply") {
            reply = ev.reply;
            sawReply = true;
          }
        }
        if (signal?.aborted && !sawReply) {
          return yield* finish("aborted", "");
        }
        reply ??= { text: "" };
      } else {
        reply = await opts.llm.complete(messages, callOpts);
      }
    } catch (err) {
      // An abort during the call ends the run; any other failure is the caller's to handle.
      if (signal?.aborted) return yield* finish("aborted", "", { cause: err });
      throw err;
    }

    const step: RunStep = {
      index,
      ms: elapsedMs(started),
      usage: reply.usage,
      costUsd: recordSpend(opts.budget, reply.usage),
      toolCalls: [],
      text: reply.text,
    };
    steps.push(step);
    lastText = reply.text;

    messages.push({ role: "assistant", content: reply.text, toolCalls: reply.toolCalls });
    if (opts.onStep?.({ step: index, messages, reply }) === true) {
      if (streaming) yield { type: "step_end", step: index, stepReport: step };
      return yield* finish("stopped_by_callback", "");
    }

    if (!reply.toolCalls?.length) {
      if (!validator) {
        if (streaming) yield { type: "step_end", step: index, stepReport: step };
        return yield* finish("final", reply.text);
      }
      const check = parseStructuredReply(reply.text, validator);
      if (check.ok) {
        if (streaming) yield { type: "step_end", step: index, stepReport: step };
        return yield* finish("final", reply.text, { output: check.value, hasOutput: true });
      }
      validationFailures++;
      lastValidationError = check.error;
      if (validationFailures >= maxStructuredAttempts) {
        if (streaming) yield { type: "step_end", step: index, stepReport: step };
        return yield* finish("output_validation_failed", "", { outputValidationError: check.error });
      }
      if (index === maxSteps - 1) {
        if (streaming) yield { type: "step_end", step: index, stepReport: step };
        break;
      }
      messages.push({ role: "user", content: structuredCorrectionPrompt(check.error) });
      if (streaming) yield { type: "step_end", step: index, stepReport: step };
      continue;
    }

    const repeatedToolCall = guard?.observe(reply.toolCalls);
    if (repeatedToolCall) {
      skipToolCalls(reply.toolCalls, { messages, reports: step.toolCalls });
      if (streaming) yield { type: "step_end", step: index, stepReport: step };
      return yield* finish("loop_detected", "", { repeatedToolCall });
    }

    const pendingApprovals = yield* settleWithEvents(index, reply.toolCalls, toolCallCtx(step.toolCalls), streaming);
    if (streaming) yield { type: "step_end", step: index, stepReport: step };
    if (pendingApprovals.length) {
      return yield* finish("approval_required", "", { pendingApprovals });
    }
  }

  if (signal?.aborted) return yield* finish("aborted", "");

  // Nothing follows the last allowed step, so its text is the best answer we have.
  return yield* finish("step_limit", lastText, {
    ...(lastValidationError !== undefined ? { outputValidationError: lastValidationError } : {}),
  });
}

async function* settleWithEvents<TOutput>(
  step: number | "resumed",
  calls: ToolCallResult[],
  ctx: Omit<ToolCallContext, "onToolCallStart" | "onToolCallEnd">,
  streaming: boolean,
): AsyncGenerator<AgentStreamEvent<TOutput>, ToolApprovalRequest[]> {
  if (!streaming) {
    return await settleToolCalls(calls, ctx);
  }

  const queue: AgentStreamEvent<TOutput>[] = [];
  let wake: (() => void) | undefined;
  let finished = false;
  let pendingApprovals: ToolApprovalRequest[] = [];
  let error: unknown;
  let hasError = false;

  const push = (event: AgentStreamEvent<TOutput>) => {
    queue.push(event);
    const notify = wake;
    wake = undefined;
    notify?.();
  };

  const settledPromise = settleToolCalls(calls, {
    ...ctx,
    onToolCallStart: (info) => push({ type: "tool_call_start", step, ...info }),
    onToolCallEnd: (report, result) => push({ type: "tool_call_end", step, report, result }),
  }).then(
    (pending) => {
      pendingApprovals = pending;
      finished = true;
      const notify = wake;
      wake = undefined;
      notify?.();
    },
    (err) => {
      hasError = true;
      error = err;
      finished = true;
      const notify = wake;
      wake = undefined;
      notify?.();
    },
  );

  while (!finished || queue.length > 0) {
    if (queue.length > 0) {
      yield queue.shift()!;
    } else {
      await new Promise<void>((resolve) => {
        wake = resolve;
      });
    }
  }

  await settledPromise;
  if (hasError) throw error;
  return pendingApprovals;
}

/** The error `budget.check()` throws when the budget is at its ceiling, if it is. */
function budgetFailure(budget: Budget | undefined): { error: unknown } | undefined {
  try {
    budget?.check();
    return undefined;
  } catch (error) {
    return { error };
  }
}

/**
 * Record a model call on the budget and return what the call cost. With a
 * budget, that is the change in `spent.cost` across the record — the billed
 * cost when the provider reported one, else the budget's per-token estimate.
 * Without one there are no prices to estimate from, so only a billed cost counts.
 */
function recordSpend(budget: Budget | undefined, usage: LLMReply["usage"]): number {
  if (!budget) return usage?.cost ?? 0;
  const before = budget.spent.cost;
  budget.record(usage ?? { input: 0, output: 0 });
  return budget.spent.cost - before;
}

function elapsedMs(started: number): number {
  return Math.round(performance.now() - started);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
