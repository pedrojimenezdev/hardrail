import { test } from "node:test";
import assert from "node:assert/strict";
import { Budget } from "../src/budget.ts";
import {
  STRUCTURED_SYSTEM_SUFFIX,
  extractJson,
  parseStructuredReply,
  resolveValidator,
  structured,
  structuredCorrectionPrompt,
} from "../src/structured.ts";
import type { LLM } from "../src/llm.ts";

test("extractJson strips fences and prose", () => {
  assert.deepEqual(JSON.parse(extractJson('```json\n{"a":1}\n```')), { a: 1 });
  assert.deepEqual(JSON.parse(extractJson('Here you go: {"a":1} thanks')), { a: 1 });
  assert.deepEqual(JSON.parse(extractJson("[1,2]")), [1, 2]);
});

function mockLLM(responses: string[]): LLM {
  let i = 0;
  return {
    async complete() {
      const text = responses[Math.min(i, responses.length - 1)];
      i++;
      return { text, usage: { input: 10, output: 5 } };
    },
  };
}

interface User {
  name: string;
  age: number;
}

test("structured returns a validated value on first try", async () => {
  const llm = mockLLM(['{"name":"Pedro","age":30}']);
  const value = await structured<User>(llm, {
    system: "Return a user.",
    messages: (system) => [{ role: "system", content: system }, { role: "user", content: "x" }],
    validate: (v) =>
      v && typeof v === "object" && typeof (v as { name?: unknown }).name === "string"
        ? { ok: true, value: v as User }
        : { ok: false, error: "missing name" },
  });
  assert.equal(value.name, "Pedro");
});

test("structured self-corrects once, then gives up", async () => {
  const llm = mockLLM(['"not json', '{"ok":1}']);
  const value = await structured<{ ok: number }>(llm, {
    system: "s",
    messages: (system) => [{ role: "system", content: system }],
    validate: (v) => ({ ok: true, value: v as { ok: number } }),
  });
  assert.deepEqual(value, { ok: 1 });
});

/** A Zod-shaped schema — structurally compatible, but not Zod. The point is
 *  that hardrail never imports a validation library. */
function fakeUserSchema(): {
  safeParse(v: unknown): { success: true; data: User } | { success: false; error: { message: string } };
} {
  return {
    safeParse(v: unknown) {
      const o = v as Partial<User> | null;
      if (!o || typeof o !== "object") {
        return { success: false as const, error: { message: "Expected object, received " + typeof v } };
      }
      if (typeof o.name !== "string") {
        return { success: false as const, error: { message: "name: Expected string" } };
      }
      if (typeof o.age !== "number") {
        return { success: false as const, error: { message: "age: Expected number" } };
      }
      return { success: true as const, data: { name: o.name, age: o.age } };
    },
  };
}

test("structured accepts a Zod-compatible schema", async () => {
  const llm = mockLLM(['{"name":"Pedro","age":30}']);
  const value = await structured<User>(llm, {
    system: "Return a user.",
    messages: (system) => [{ role: "system", content: system }, { role: "user", content: "x" }],
    schema: fakeUserSchema(),
  });
  assert.deepEqual(value, { name: "Pedro", age: 30 });
});

test("structured self-corrects using the schema's error message", async () => {
  const seen: string[] = [];
  let i = 0;
  const responses = ['{"name":"Pedro"}', '{"name":"Pedro","age":30}'];
  const llm: LLM = {
    async complete(messages) {
      seen.push(messages[messages.length - 1].content);
      return { text: responses[Math.min(i++, responses.length - 1)] };
    },
  };

  const value = await structured<User>(llm, {
    system: "Return a user.",
    messages: (system) => [{ role: "system", content: system }, { role: "user", content: "x" }],
    schema: fakeUserSchema(),
  });

  assert.deepEqual(value, { name: "Pedro", age: 30 });
  // The corrective turn quotes the schema's own message back at the model.
  assert.match(seen[1], /age: Expected number/);
});

test("structured throws with the schema error after exhausting attempts", async () => {
  const llm = mockLLM(['{"name":"Pedro"}']);
  await assert.rejects(
    () =>
      structured<User>(llm, {
        system: "s",
        messages: (system) => [{ role: "system", content: system }],
        schema: fakeUserSchema(),
        attempts: 2,
      }),
    /exhausted 2 attempts — age: Expected number/,
  );
});

test("schema wins when both schema and validate are passed", async () => {
  const llm = mockLLM(['{"name":"Pedro","age":30}']);
  await assert.rejects(
    () =>
      structured<User>(llm, {
        system: "s",
        messages: (system) => [{ role: "system", content: system }],
        schema: {
          safeParse: () => ({ success: false as const, error: { message: "schema said no" } }),
        },
        // validate would accept — it must be ignored in favour of the schema
        validate: (v) => ({ ok: true as const, value: v as User }),
        attempts: 1,
      }),
    /schema said no/,
  );
});

test("structured refuses a call with neither schema nor validate", async () => {
  const llm = mockLLM(["{}"]);
  await assert.rejects(
    () =>
      structured<User>(llm, {
        system: "s",
        messages: (system) => [{ role: "system", content: system }],
      }),
    /pass either a `schema` or a `validate` function/,
  );
});

test("structured tracks token usage on budget across retries and stops when ceiling is reached", async () => {
  const budget = new Budget({ maxTokens: 20 });
  let calls = 0;
  const llm: LLM = {
    async complete() {
      calls++;
      return calls === 1
        ? { text: "not json", usage: { input: 6, output: 4 } }
        : { text: '{"name":"Pedro","age":30}', usage: { input: 6, output: 4 } };
    },
  };

  const value = await structured<User>(llm, {
    system: "Return a user.",
    messages: (system) => [{ role: "system", content: system }],
    schema: fakeUserSchema(),
    budget,
  });
  assert.deepEqual(value, { name: "Pedro", age: 30 });
  assert.equal(calls, 2);
  assert.equal(budget.spent.input, 12);
  assert.equal(budget.spent.output, 8);

  // Now budget is at 20 / 20 — a further structured() call must throw before calling llm.complete.
  let calledAfterCeiling = false;
  await assert.rejects(
    () =>
      structured<User>(
        {
          async complete() {
            calledAfterCeiling = true;
            return { text: '{"name":"Pedro","age":30}' };
          },
        },
        {
          system: "s",
          messages: (system) => [{ role: "system", content: system }],
          schema: fakeUserSchema(),
          budget,
        },
      ),
    /Budget exceeded: 20 tokens >= 20/,
  );
  assert.equal(calledAfterCeiling, false);
});

test("structured throws on retry if first attempt exhausted the budget", async () => {
  const budget = new Budget({ maxTokens: 15 });
  let calls = 0;
  const llm: LLM = {
    async complete() {
      calls++;
      return { text: '{"name":"Pedro"}', usage: { input: 10, output: 10 } };
    },
  };

  await assert.rejects(
    () =>
      structured<User>(llm, {
        system: "s",
        messages: (system) => [{ role: "system", content: system }],
        schema: fakeUserSchema(),
        attempts: 3,
        budget,
      }),
    /Budget exceeded: 20 tokens >= 15/,
  );
  assert.equal(calls, 1);
});

test("resolveValidator, parseStructuredReply, structuredCorrectionPrompt, and STRUCTURED_SYSTEM_SUFFIX work as reusable helpers", () => {
  const validate = resolveValidator<User>({ schema: fakeUserSchema() });

  const ok = parseStructuredReply('```json\n{"name":"Ada","age":36}\n```', validate);
  assert.deepEqual(ok, { ok: true, value: { name: "Ada", age: 36 } });

  const badJson = parseStructuredReply("{bad", validate);
  assert.equal(badJson.ok, false);
  if (!badJson.ok) assert.match(badJson.error, /^not valid JSON \(/);

  const badShape = parseStructuredReply('{"name":"Ada"}', validate);
  assert.deepEqual(badShape, { ok: false, error: "age: Expected number" });

  const fallback = parseStructuredReply("{}", () => ({ ok: false }));
  assert.deepEqual(fallback, { ok: false, error: "failed validation" });

  const prompt = structuredCorrectionPrompt("age: Expected number");
  assert.match(prompt, /age: Expected number/);
  assert.match(prompt, /Return ONLY a corrected JSON value\./);
  assert.match(STRUCTURED_SYSTEM_SUFFIX, /Response rules: return ONLY a single valid JSON value/);
});
