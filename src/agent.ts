import { runLoop, streamLoop } from "./agent/loop.ts";
import type { AgentOptions, AgentRun, AgentStream } from "./agent/types.ts";
import type { ParseSchema, Validator } from "./structured.ts";

export { agentAsTool } from "./agent/subagent.ts";
export type { SubagentToolArgs, SubagentToolOptions, SubagentToolResult } from "./agent/subagent.ts";
export type {
  AgentOptions,
  AgentRun,
  AgentStream,
  AgentStreamEvent,
  RunStep,
  StopReason,
  ToolCallReport,
} from "./agent/types.ts";
export type { RepeatedToolCall } from "./agent/loop-guard.ts";
export type { ToolApproval, ToolApprovalRequest } from "./agent/approval.ts";

/**
 * Run the agent loop and return what it cost: the answer inside a report with
 * per-step timing, usage and tool calls, plus why the loop stopped.
 *
 * A stop is returned, not thrown. An exhausted budget gives
 * `stopReason: "budget_exceeded"` with the `Budget` error's message in
 * `budgetExceeded`; an aborted signal gives `"aborted"`, whether it was aborted
 * between steps or during a model call. Either way the steps already paid for
 * are in the report. Any other error from the model call is rethrown as is.
 */
export async function agentRun<TOutput = unknown>(opts: AgentOptions<TOutput>): Promise<AgentRun<TOutput>> {
  return (await runLoop(opts)).run;
}

/**
 * Run the agent loop and stream typed `AgentStreamEvent`s as each step,
 * compaction, token delta, and tool call unfolds. Call `await stream.result()`
 * to retrieve the final `AgentRun` report.
 */
export function agentStream<TOutput = unknown>(opts: AgentOptions<TOutput>): AgentStream<TOutput> {
  return streamLoop(opts);
}

/**
 * The same loop, for callers that only want the answer. Where `agentRun()`
 * reports a stop, this throws: the `Budget` error itself on a budget stop, an
 * `AbortError` on an aborted signal (the provider's own when the abort landed
 * during a model call), a `Loop detected` error on a repeated tool call, an
 * `Approval required` error when a tool needs an approval and there is no
 * `approveToolCall` to ask, and an `Output validation failed` error when
 * `schema` or `validate` fails.
 */
export async function agent<TOutput>(
  opts: AgentOptions<TOutput> & ({ schema: ParseSchema<TOutput> } | { validate: Validator<TOutput> }),
): Promise<TOutput>;
export async function agent(opts: AgentOptions<unknown>): Promise<string>;
export async function agent<TOutput = unknown>(opts: AgentOptions<TOutput>): Promise<TOutput | string> {
  const { run, cause } = await runLoop(opts);
  const isStructured = opts.schema !== undefined || opts.validate !== undefined;

  switch (run.stopReason) {
    case "budget_exceeded":
      throw cause;
    case "aborted":
      throw cause ?? new DOMException("The operation was aborted.", "AbortError");
    case "loop_detected": {
      const { name, count } = run.repeatedToolCall!;
      throw new Error(`Loop detected: tool ${name} was requested ${count} times with the same arguments`);
    }
    case "approval_required": {
      const names = run.pendingApprovals!.map((request) => request.name).join(", ");
      throw new Error(
        `Approval required: ${names} needs approval. Pass approveToolCall, or use agentRun() to pause and resume`,
      );
    }
    case "output_validation_failed":
      throw new Error(`Output validation failed: ${run.outputValidationError}`);
    default:
      if (isStructured && run.stopReason !== "final") {
        throw new Error(`Agent stopped (${run.stopReason}) before producing valid structured output`);
      }
      return isStructured ? (run.output as TOutput) : run.text;
  }
}
