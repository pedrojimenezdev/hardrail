import { defineTool, type Tool } from "../tools.ts";
import { runLoop } from "./loop.ts";
import type { AgentOptions, StopReason } from "./types.ts";

export interface SubagentToolOptions<TOutput = unknown>
  extends Omit<AgentOptions<TOutput>, "messages" | "approvals" | "signal"> {
  name: string;
  description: string;
}

export interface SubagentToolArgs {
  task: string;
  context?: string;
}

export interface SubagentToolResult<TOutput = unknown> {
  text: string;
  output?: TOutput;
  stopReason: StopReason;
  steps: number;
  usage: { input: number; output: number; cost: number };
  costUsd: number;
}

/**
 * Wrap an agent loop as a typed `Tool` that can be handed to a parent agent.
 * Shares `Budget` instances and propagates cancellation from the parent's `AbortSignal`.
 */
export function agentAsTool<TOutput = unknown>(
  opts: SubagentToolOptions<TOutput>,
): Tool<SubagentToolArgs, SubagentToolResult<TOutput>> {
  const { name, description, ...agentOpts } = opts;

  return defineTool<SubagentToolArgs, SubagentToolResult<TOutput>>({
    name,
    description,
    parameters: {
      type: "object",
      properties: {
        task: { type: "string", minLength: 1, description: "The task or question to delegate." },
        context: { type: "string", description: "Optional supporting context." },
      },
      required: ["task"],
      additionalProperties: false,
    },
    async run({ task, context }, execCtx) {
      const prompt = context ? `Context:\n${context}\n\nTask:\n${task}` : task;
      const { run: subRun, cause } = await runLoop({
        ...agentOpts,
        messages: [{ role: "user", content: prompt }],
        signal: execCtx?.signal,
      });

      switch (subRun.stopReason) {
        case "budget_exceeded":
          throw new Error(subRun.budgetExceeded ?? "Subagent budget exceeded");
        case "aborted":
          throw new Error(cause instanceof Error ? cause.message : "Subagent run aborted");
        case "loop_detected": {
          const { name: toolName, count } = subRun.repeatedToolCall!;
          throw new Error(`Loop detected: tool ${toolName} was requested ${count} times with the same arguments`);
        }
        case "approval_required": {
          const names = subRun.pendingApprovals!.map((request) => request.name).join(", ");
          throw new Error(`Approval required: ${names} needs approval`);
        }
        case "output_validation_failed":
          throw new Error(`Output validation failed: ${subRun.outputValidationError}`);
        default:
          return {
            text: subRun.text,
            ...(subRun.output !== undefined ? { output: subRun.output } : {}),
            stopReason: subRun.stopReason,
            steps: subRun.steps.length,
            usage: subRun.usage,
            costUsd: subRun.costUsd,
          };
      }
    },
  });
}
