# hardrail

> **The agent loop that can't run away with your bill.**

[![npm](https://img.shields.io/npm/v/hardrail.svg)](https://www.npmjs.com/package/hardrail)
[![CI](https://github.com/pedrojimenezdev/hardrail/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pedrojimenezdev/hardrail/actions/workflows/ci.yml)
[![license](https://img.shields.io/npm/l/hardrail.svg)](LICENSE)

A small, dependency-free toolkit for building production AI agents in
TypeScript — budget guardrails, streaming agent loops (`agentStream`),
structured output in the loop, parallel & hardened tool execution, context
window compaction, composable subagents (`agentAsTool`), and tenant-safe
retrieval — zero runtime dependencies. Extracted from real client work and
released for anyone building agents to use, break, and improve.

**Status:** actively maintained, and will keep growing. See
[CHANGELOG.md](CHANGELOG.md) for what's shipped, the [Modules](#modules) table
below for what exists today, and [Contributing](#contributing) if you'd like
to help shape what's next.

## The problem

Frameworks make the demo easy; production is where agents actually break.

- **Runaway cost.** A model that loops on a tool call turns into a four-figure
  invoice overnight, and a `maxSteps` cap alone won't catch it — cost is
  tokens, not iterations. `Budget` is a hard ceiling checked *before* every
  call, so the worst case is bounded by construction.
- **Unreliable structured output.** Ask for JSON and you'll get prose, a
  markdown fence, or a field of the wrong type. `structured()` strips the
  wrapping, validates against your schema, and re-asks with the exact error
  until it parses or gives up loudly.
- **Tool calls the model got wrong.** A tool declares `{ n: number }` and the
  model sends `{ n: "21" }` — a type `JSON.parse` can't catch. `executeTool`
  checks every call against the tool's own JSON Schema before `run()` ever
  sees it, and reports *what* was wrong so the model can correct the call.
- **Cross-tenant data leaks.** Isolation that's a `.filter()` someone forgot
  is isolation that eventually fails. `VectorStore.search(scope, …)` never
  sees another tenant's chunks in the first place.
- **Provider lock-in.** A rewrite you pay for later. One `LLM` interface
  covers Anthropic, DeepSeek, OpenAI, anything OpenAI-compatible, and your
  test mocks.

## Quickstart

```ts
import { createOpenAICompatible, agent, defineTool, Budget } from "hardrail";

const llm = createOpenAICompatible({
  baseUrl: "https://api.deepseek.com", // or OpenRouter, vLLM, OpenAI…
  apiKey: process.env.DEEPSEEK_API_KEY!,
  model: "deepseek-chat",
});

const multiply = defineTool<{ a: number; b: number }>({
  name: "multiply",
  description: "Multiply two numbers and return the product.",
  parameters: { type: "object", properties: { a: { type: "number" }, b: { type: "number" } } },
  run: ({ a, b }) => a * b,
});

const answer = await agent({
  llm,
  tools: [multiply],
  system: "Use the multiply tool for arithmetic. Answer in one short sentence.",
  maxSteps: 6,
  budget: new Budget({ maxTokens: 4000, maxCostUsd: 0.2 }),
});
console.log(answer); // → "6 times 7 is 42."
```

Structured output with any Zod-compatible schema (Zod itself stays out of your
dependency tree — `hardrail` only needs `safeParse`):

```ts
import { structured } from "hardrail";
import { z } from "zod";

const profile = await structured(llm, {
  system: "Extract the person's name and what they are building.",
  messages: (s) => [
    { role: "system", content: s },
    { role: "user", content: "I'm Ana and I'm building a booking site for villas." },
  ],
  schema: z.object({ name: z.string(), project: z.string() }),
});
```

Streaming, when you want tokens as they arrive:

```ts
for await (const delta of llm.stream!([{ role: "user", content: "Write a haiku." }])) {
  process.stdout.write(delta);
}
```

## Run reports

`agent()` returns the answer and nothing else. In production the answer is only
half of what you log — you also need to know what it cost and where the time
went. `agentRun()` runs the same loop and returns both:

```ts
import { agentRun, Budget } from "hardrail";

const budget = new Budget({ maxTokens: 4000, maxCostUsd: 0.2 });
const run = await agentRun({ llm, tools: [multiply], system, maxSteps: 6, budget });

run.text;       // → "6 times 7 is 42." — the same string agent() would return
run.stopReason; // "final" | "step_limit" | "stopped_by_callback" | "aborted" | "budget_exceeded" | "loop_detected" | "approval_required" | "output_validation_failed"
run.costUsd;    // billed or estimated cost of the run's model calls
run.usage;      // { input, output, cost } summed over every model call
run.toolErrors; // calls the model got wrong (the loop kept going and let it correct)
run.steps;      // per model call, in order:
//   { index, ms, usage, costUsd, text, toolCalls: [{ id, name, ok, ms, skipped?, denied?, timedOut?, truncated? }] }
```

Each step's `costUsd` is the difference in `budget.spent.cost` before and after
the call, so provider-billed costs (v0.4.0) are attributed to the step that
incurred them. `ms` is wall-clock time rounded to milliseconds. With no
`Budget` passed, a step's cost is the provider's billed `usage.cost` when the
provider reports one (OpenRouter does); otherwise there are no prices to
estimate from and `costUsd` is `0`. The report covers the loop's own model
calls: if a tool spends on the same `Budget` (a nested `agent()`, say), that
spend counts toward the ceiling but not toward `costUsd`.

When the budget is at its ceiling as a step is about to begin — exhausted
before the run, or spent past by the previous step — the run does not throw. It
stops before that model call with `stopReason: "budget_exceeded"`, the `Budget`
error's message in `budgetExceeded` and an empty `text`, so a request handler
can log the reason and decide what to return. A budget crossed on the last
allowed step stops nothing, since no model call would follow: the run ends with
`"step_limit"` and that step's text.

An aborted signal likewise stops the run with `"aborted"`, whether it is aborted
between steps or during a model call, and the steps already paid for stay in the
report. Any other error from a model call is rethrown as is. Callers that want
an exception back can `throw` on `run.stopReason`.

`agent()` throws where `agentRun()` reports a stop: the `Budget` error itself on
a budget stop, and an `AbortError` on an aborted signal.

## Loop guard

A model that keeps asking for the same tool call is only stopped by `maxSteps`
or the budget — after the money is spent. `maxIdenticalToolCalls` stops the run
as soon as one call (same name, same arguments) is requested more times than
allowed:

```ts
const run = await agentRun({ llm, tools: [multiply], system, maxIdenticalToolCalls: 2 });
```

The option is off by default. The call that crosses the limit is never run, and
the run stops with `stopReason: "loop_detected"` and the offending call in
`repeatedToolCall` (`{ name, arguments, count }`). `agent()` throws a
`Loop detected` error instead of returning text.

The calls of the stopping step appear in `run.steps` with `skipped: true` and are not counted in `toolErrors`; identical calls within one reply count too; counts start at zero for each run, so calls in `messages` passed in from an earlier run are not counted; and a loop stop takes priority over the budget and the step limit for that step.

## Tool approval

Some tools should not run on the model's say-so alone: a refund, an email, a
delete. Mark the tool with `needsApproval` — `true`, or a function of the
validated arguments — and the loop asks before it runs:

```ts
const refund = defineTool<{ orderId: string; amount: number }>({
  name: "refund",
  description: "Refund an order",
  parameters: { type: "object", properties: { orderId: { type: "string" }, amount: { type: "number" } }, required: ["orderId", "amount"] },
  needsApproval: ({ amount }) => amount > 100, // small refunds go straight through
  run: ({ orderId, amount }) => issueRefund(orderId, amount),
});
```

**Ask inline.** When whoever approves can answer while the run waits — a CLI
prompt, a policy check — pass `approveToolCall`:

```ts
const run = await agentRun({
  llm, tools: [refund], system,
  approveToolCall: async ({ name, args }) => (await confirm(`Run ${name}(${JSON.stringify(args)})?`)) || { approved: false, reason: "declined by the operator" },
});
```

A denied call is not run. The model is told it was denied (with the reason, if
you give one) and the loop goes on, so it can explain or try something else.

**Pause and resume.** When the approver is a person who answers later — a button
in a web app, a message in Slack — leave `approveToolCall` out. The run stops
with `stopReason: "approval_required"` and the waiting calls in
`pendingApprovals`. Store `run.messages`, show the calls, and when the decision
arrives pass both back:

```ts
const run = await agentRun({ llm, tools: [refund], system, messages });

if (run.stopReason === "approval_required") {
  run.pendingApprovals; // [{ id: "call_1", name: "refund", args: { orderId: "A7", amount: 250 } }]
  await save(conversationId, run.messages);
}

// later, in another request:
const resumed = await agentRun({
  llm, tools: [refund], system,
  messages: await load(conversationId),
  approvals: { call_1: true }, // or false, or { approved: false, reason }
});
```

The resumed run settles the waiting calls first, reports them in
`resumedToolCalls`, then calls the model. Nothing is held in memory between the
two runs: the history is the whole state, so it survives a restart or a
different server. Keep that history on your side — the approval is for the call
as stored, so a client must not be able to change its arguments in between.

The other calls of the paused step run right away, only the gated ones wait. A
call with unknown or invalid arguments fails as usual without asking anyone.
Denied calls show up with `denied: true` and are not counted in `toolErrors`.
`agent()` cannot pause: with no `approveToolCall` it throws `Approval required`.

## Conversations

Pass the conversation so far as `messages` and the loop sends it after the
system prompt; the run report hands it back without the system prompt, so a
follow-up continues where the last run stopped:

```ts
const run = await agentRun({ llm, system, messages: [{ role: "user", content: "What is the tallest peak in Spain?" }] });

const next = await agentRun({ llm, system, messages: [...run.messages, { role: "user", content: "And in Portugal?" }] });
```

After a run that stopped with `"stopped_by_callback"` or `"approval_required"`,
the last assistant message may have tool calls with no results. Passing that
history back is fine: the next run settles those calls before it calls the model.

## Streaming

`agentStream(opts)` runs the full agent loop — tools, `Budget`,
`maxIdenticalToolCalls`, `needsApproval` pause-and-resume, `context`, and
`schema` — and yields typed `AgentStreamEvent`s as each step unfolds:

```ts
import { agentStream, Budget } from "hardrail";

const stream = agentStream({
  llm,
  tools: [multiply],
  system: "Use the multiply tool for arithmetic.",
  budget: new Budget({ maxTokens: 4000, maxCostUsd: 0.2 }),
});

for await (const event of stream) {
  if (event.type === "text_delta") process.stdout.write(event.text);
  if (event.type === "tool_call_start") console.log("→", event.name, event.args);
}

const run = await stream.result(); // full AgentRun report
```

Events emitted in order: `step_start`, `context_compacted` (when compaction
runs), `text_delta`, `tool_call_delta`, `tool_call_start`, `tool_call_end`,
`step_end`, and `done` (carrying the full `AgentRun` report). Calling
`await stream.result()` resolves to the same `AgentRun` whether you drain the
async iterable or await it directly.

Underneath, `createOpenAICompatible` and `createAnthropic` implement
`llm.streamEvents(messages, opts)` (also exposed standalone as
`openAIStreamEvents`, `anthropicStreamEvents`, and `streamLLMReply`). Both
providers reassemble streamed tool calls and capture streamed token usage and
provider-billed cost — via `stream_options: { include_usage: true }` on
OpenAI-compatible APIs and `message_start` / `message_delta` on Anthropic — so
`Budget` meters streamed runs as accurately as non-streamed ones. Any
`complete`-only mock `LLM` still works with `agentStream` automatically.

## Structured output in the agent loop

Pass a Zod-compatible `schema` (anything with `safeParse`) or a `validate`
predicate directly to `agent()`, `agentRun()`, or `agentStream()`:

```ts
import { agent, agentRun } from "hardrail";
import { z } from "zod";

const Summary = z.object({ total: z.number(), explanation: z.string() });

// agent() returns Promise<T> directly (throws on "output_validation_failed"):
const result = await agent({
  llm,
  tools: [multiply],
  system: "Compute the total and return JSON.",
  schema: Summary,
  structuredAttempts: 2, // optional, defaults to 2
});

// agentRun() returns run.output: T | undefined (or stopReason: "output_validation_failed"):
const run = await agentRun({ llm, tools: [multiply], system, schema: Summary });
if (run.stopReason === "final") run.output; // typed as { total: number; explanation: string } | undefined
```

The agent uses tools freely first. Once it answers without tool calls,
`hardrail` strips markdown fences, parses JSON, validates against `schema`, and
on a miss re-asks with the exact validation error. Every retry counts as a
normal step and is metered against `Budget`. If attempts run out, `agentRun()`
stops with `stopReason: "output_validation_failed"` and `outputValidationError`,
while `agent()` throws. Standalone `structured()` also accepts `budget?: Budget`.

## Parallel & hardened tools

A `Tool` can bound its own runtime and output size and receive an `AbortSignal`:

```ts
const fetchOrder = defineTool<{ id: string }>({
  name: "fetch_order",
  description: "Fetch an order record",
  parameters: { type: "object", properties: { id: { type: "string" } }, required: ["id"] },
  timeoutMs: 3000,
  maxOutputChars: 8000,
  run: async ({ id }, context) => {
    // context?: { signal?: AbortSignal; callId?: string }
    const res = await fetch(`https://api.example.com/orders/${id}`, { signal: context?.signal });
    return res.json();
  },
});
```

On `AgentOptions`:

- `toolConcurrency` runs independent tool calls within a step concurrently while
  recording tool results and `ToolCallReport`s in deterministic call order.
- `toolTimeoutMs` and `maxToolOutputChars` set loop-wide defaults when a tool
  does not specify its own `timeoutMs` or `maxOutputChars`.

A call that exceeds its timeout or output cap is flagged on `ToolCallReport`
with `timedOut: true` or `truncated: true`.

## Context window guardrails

Long tool-heavy runs blow past context limits or rack up quadratic input-token
bills. Pass `context` on `AgentOptions` to compact history automatically before
each model call:

```ts
const run = await agentRun({
  llm,
  tools: [fetchOrder],
  system,
  context: {
    maxInputTokens: 16_000,
    keepLastTurns: 4,          // optional
    maxToolResultChars: 2000,  // optional
    summarize: async (evicted) => `Earlier summary (${evicted.length} messages)`, // optional
  },
});

run.contextCompactions; // number of compactions performed
```

Compaction runs in two stages: Stage 1 prunes bulky older tool results in-place;
if the history is still over `maxInputTokens`, Stage 2 evicts whole atomic turn
groups — never splitting an `assistant` message's tool calls from their `tool`
results, keeping OpenAI and Anthropic histories valid — and inserts a compaction
summary. `compactMessages`, `estimateTokens`, and `estimateMessagesTokens` are
also exported standalone.

## Subagents

`agentAsTool` wraps an agent loop as a typed
`Tool<{ task: string; context?: string }, SubagentToolResult<T>>`:

```ts
import { agentAsTool, agentRun, Budget } from "hardrail";

const budget = new Budget({ maxTokens: 20_000, maxCostUsd: 0.5 });

const researcher = agentAsTool({
  name: "research",
  description: "Look up facts and return a concise brief.",
  llm,
  system: "You are a research subagent.",
  tools: [fetchOrder],
  budget,
  maxSteps: 5,
});

const run = await agentRun({
  llm,
  tools: [researcher],
  system: "Delegate order lookups to research.",
  budget,
});
```

Sharing a `Budget` instance bounds the parent and every subagent under one hard
ceiling. Parent `AbortSignal`s and tool timeouts propagate automatically to
cancel nested subagent runs.

## Modules

| Module | What it does |
|---|---|
| `agent()` | The loop: system → model → execute tool calls → append → repeat, capped by `maxSteps` + `Budget`; supports `schema` for typed output |
| `agentRun()` | The same loop, returning the answer (and typed `output` when `schema` is set) plus a report: per-step timing, tokens, cost, tool calls, `contextCompactions`, and why it stopped |
| `agentStream()` | Streaming agent loop yielding typed `AgentStreamEvent`s (`step_start`, `context_compacted`, `text_delta`, `tool_call_delta`, `tool_call_start`, `tool_call_end`, `step_end`, `done`) and `await stream.result()` |
| `agentAsTool()` | Wrap an agent loop as a typed `Tool<{ task: string; context?: string }, SubagentToolResult<T>>` with shared `Budget` and cancellation propagation |
| `structured()` | JSON out of an LLM, validated, self-corrected on miss (strip fences, re-ask with the error), with optional `budget?: Budget` |
| `compactMessages` / `estimateTokens` / `estimateMessagesTokens` | Two-stage context window compaction (tool-result pruning + atomic turn eviction) and token estimation |
| `needsApproval` / `approveToolCall` / `approvals` | Human-in-the-loop: gate a tool behind an approval, asked inline or by pausing the run and resuming it later |
| `defineTool` / `executeTool` | Typed tool registry with `timeoutMs`, `maxOutputChars`, `AbortSignal` context, and JSON + JSON Schema validation before `run()` sees a call |
| `validateSchema` | The zero-dependency JSON Schema validator behind tool argument checking — usable standalone |
| `rag` (`chunk`, `retrieve`, `inMemoryStore`, `groundPrompt`) | Pluggable vector store + deterministic chunker; search is scoped per tenant |
| `Budget` / `retry` | Token + cost ceilings, exponential backoff with jitter |
| `env` / `redact` | Type-safe env parsing with secret-stripping and redaction |
| `createOpenAICompatible` / `createAnthropic` | fetch-based providers — no SDK dependency |
| `stream()` / `streamEvents()` / `streamToString` | SSE text and rich event streaming (`openAIStreamEvents`, `anthropicStreamEvents`, `streamLLMReply`) with tool-call reassembly and usage/cost metering |

## How it compares

### vs LangChain

- **Less magic.** No chains, no runnables, no callback manager. `agent()` is a
  `for` loop you can read in one sitting — when it misbehaves you debug your
  own code, not a framework's abstraction stack.
- **Hard guarantees over breadth.** LangChain integrates with far more than
  this does. What it doesn't give you is a cost ceiling that throws *before*
  the call, or retrieval where tenant isolation is structural rather than a
  filter.
- **Nothing to install.** Zero runtime dependencies against a tree of
  hundreds — which matters most when you're the one auditing it for a client.

### vs the raw SDK

- **The SDK gives you one call; production needs the loop around it.** Tool
  dispatch, argument parsing that survives a malformed model response,
  retries, budget accounting — you will write all of it. This is that,
  already tested.
- **Provider-portable by default.** The same `agent()` and `structured()` run
  against Anthropic, DeepSeek, or a mock. Swapping is one line, not a
  migration.
- **Still just `fetch` underneath.** No SDK to pin, no version skew, no
  vendored transport. Drop to the raw API whenever you want — nothing here
  hides it.

## Design principles

- **Zero runtime deps** — `fetch` + `node:test`. TypeScript is the only dev dependency.
- **Strings in, validation out** — model-supplied JSON is never trusted; a malformed
  tool call surfaces as a readable error the model can correct.
- **Hard ceilings, not soft** — `Budget.check()` throws *before* the next call, so
  the worst case is bounded by construction.
- **Isolation by scope, not filter** — `VectorStore.search(scope, …)` never sees
  another tenant's chunks.

## Install

```bash
npm i hardrail
```

Formerly `railguard`. That name on npm belongs to an unrelated package, so
`npm i railguard` does **not** install this library.

To install straight from GitHub instead, pin a release tag; the `prepare` script
compiles the package on install (under pnpm 10, allow it with
`"pnpm": { "onlyBuiltDependencies": ["hardrail"] }`):

```bash
npm i github:pedrojimenezdev/hardrail#v0.6.0
```

Requires Node.js 20 or newer. It ships both ES modules (`import`) and CommonJS
(`require`), so CommonJS apps work on every Node 20 release, including the ones
before `require()` of ES modules was supported.

## Contributing

`hardrail` is created and maintained by [@pedrojimenezdev](https://github.com/pedrojimenezdev) — bug reports, feature ideas, and pull requests are welcome.

### Development

```bash
npm ci
npm test            # native TypeScript execution — needs Node 22.6+
npm run test:compiled   # same suite, compiled first — runs on Node 20
npm run typecheck
npm run build
```

`npm test` uses Node's `--experimental-strip-types`, which does not exist before
Node 22.6. On Node 20, use `npm run test:compiled`; CI runs it on every version
in the matrix so the suite is genuinely verified against the oldest supported Node.

### Branching & release

- **`main`** is the released state of the package — every commit on it is
  something that could be tagged and published to npm. Nothing is pushed to it
  directly; it only moves forward via a PR from `dev`.
- **`dev`** is the integration branch. Feature and fix branches open PRs against
  `dev`, not `main`.
- **The gate:** both branches require CI (`npm run typecheck`, the compiled test
  suite, and `npm run build`, across Node 20 and 22) to pass before a PR can
  merge — enforced as required status checks in each branch's ruleset, named
  `Node 20` and `Node 22`. A red check blocks the merge button.
- Cut a release by opening a PR from `dev` into `main`; once it merges, tag and
  publish from `main`.

### Guidelines

- Keep the zero-runtime-dependency rule. If a change needs a package at
  runtime, it likely belongs as a separate, opt-in integration rather than in
  the core.
- Add tests for new behavior — the suite is fast enough to run on every save,
  and should stay that way.
- Open small, focused PRs against `dev`. They're easier to review and easier
  to revert if something's wrong.

## Author

Created and maintained by **Pedro Jimenez** ([@pedrojimenezdev](https://github.com/pedrojimenezdev)).

## License

MIT — see [LICENSE](LICENSE).
