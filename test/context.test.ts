import { test } from "node:test";
import assert from "node:assert/strict";
import {
  compactMessages,
  estimateMessagesTokens,
  estimateMessageTokens,
  estimateTokens,
} from "../src/context.ts";
import { toAnthropicMessages, type ChatMessage } from "../src/llm.ts";

test("estimateTokens uses UTF-8 byte length and returns 0 for empty string", () => {
  assert.equal(estimateTokens(""), 0);
  assert.equal(estimateTokens("abcd"), 1);
  assert.equal(estimateTokens("abcde"), 2);
  // 4-byte UTF-8 emoji: 1 token even though string.length is 2
  assert.equal(estimateTokens("😀"), 1);
  // 3-byte UTF-8 char x 2 = 6 bytes -> ceil(6/4) = 2 tokens
  assert.equal(estimateTokens("你好"), 2);
});

test("estimateMessageTokens and estimateMessagesTokens account for framing, toolCalls, and toolCallId", () => {
  const userMsg: ChatMessage = { role: "user", content: "hello" }; // 4 + ceil(5/4)=2 => 6
  assert.equal(estimateMessageTokens(userMsg), 6);

  const assistantToolMsg: ChatMessage = {
    role: "assistant",
    content: "ok", // ceil(2/4) = 1
    toolCalls: [{ id: "tc_1", name: "read", arguments: '{"p":"a"}' }],
  };
  // 4 + 1 + (4 + 1 + 1 + ceil(9/4)=3) = 14
  assert.equal(estimateMessageTokens(assistantToolMsg), 14);

  const toolMsg: ChatMessage = { role: "tool", toolCallId: "tc_1", content: "done" };
  // 4 + 1 + 1 = 6
  assert.equal(estimateMessageTokens(toolMsg), 6);

  assert.equal(estimateMessagesTokens([userMsg, assistantToolMsg, toolMsg]), 26);
});

test("compactMessages is a no-op when already within budget", async () => {
  const messages: ChatMessage[] = [
    { role: "system", content: "Be concise." },
    { role: "user", content: "hi" },
    { role: "assistant", content: "hello!" },
  ];
  const tokens = estimateMessagesTokens(messages);

  const res = await compactMessages(messages, { maxInputTokens: tokens });
  assert.notEqual(res.messages, messages);
  assert.deepEqual(res.messages, messages);
  assert.deepEqual(res.report, {
    compacted: false,
    tokensBefore: tokens,
    tokensAfter: tokens,
    prunedToolResults: 0,
    droppedMessages: 0,
  });
});

test("compactMessages never mutates input messages or nested objects", async () => {
  const toolCalls = [{ id: "c1", name: "fetch", arguments: '{"url":"https://example.com"}' }];
  const bigOk = JSON.stringify({ ok: true, result: "x".repeat(2000) });
  const messages: ChatMessage[] = [
    { role: "system", content: "sys" },
    { role: "user", content: "turn 1" },
    { role: "assistant", content: "", toolCalls },
    { role: "tool", toolCallId: "c1", content: bigOk },
    { role: "user", content: "turn 2" },
    { role: "assistant", content: "reply 2" },
    { role: "user", content: "turn 3" },
  ];
  const snapshot = structuredClone(messages);

  const res = await compactMessages(messages, { maxInputTokens: 180, maxToolResultChars: 100 });
  assert.equal(res.report.compacted, true);
  assert.deepEqual(messages, snapshot);
  assert.equal(messages[2].toolCalls, toolCalls);
});

test("Stage 1 prunes older tool outputs, preserves ok flags, protects tail turns, and stops early", async () => {
  const longOk = JSON.stringify({ ok: true, result: "A".repeat(1600) });
  const longFail = JSON.stringify({ ok: false, result: "B".repeat(1600) });
  const longPlain = "C".repeat(1600);
  const tailToolContent = JSON.stringify({ ok: true, result: "D".repeat(1600) });

  const messages: ChatMessage[] = [
    { role: "user", content: "step 1" },
    { role: "assistant", content: "", toolCalls: [{ id: "t1", name: "run", arguments: "{}" }] },
    { role: "tool", toolCallId: "t1", content: longOk },
    { role: "assistant", content: "", toolCalls: [{ id: "t2", name: "run", arguments: "{}" }] },
    { role: "tool", toolCallId: "t2", content: longFail },
    { role: "assistant", content: "", toolCalls: [{ id: "t3", name: "run", arguments: "{}" }] },
    { role: "tool", toolCallId: "t3", content: longPlain },
    // Last 2 atomic turn groups (protected by default keepLastTurns=2):
    { role: "assistant", content: "", toolCalls: [{ id: "t4", name: "run", arguments: "{}" }] },
    { role: "tool", toolCallId: "t4", content: tailToolContent },
    { role: "user", content: "final question" },
  ];

  // Pick a budget achievable after pruning the first two tool messages (t1, t2) so t3 stays untouched.
  const twoPrunedTokens =
    estimateMessagesTokens(messages) -
    (estimateMessageTokens(messages[2]) + estimateMessageTokens(messages[4])) +
    2 * 55; // approximate pruned message cost

  const res = await compactMessages(messages, {
    maxInputTokens: twoPrunedTokens,
    maxToolResultChars: 100,
  });

  assert.equal(res.report.compacted, true);
  assert.equal(res.report.prunedToolResults, 2);
  assert.equal(res.report.droppedMessages, 0);
  assert.ok(res.report.tokensAfter <= twoPrunedTokens);

  const p1 = JSON.parse(res.messages[2].content);
  assert.equal(p1.ok, true);
  assert.equal(p1.compacted, true);
  assert.ok(p1.preview.includes(`[pruned ${longOk.length - 100} chars]`));

  const p2 = JSON.parse(res.messages[4].content);
  assert.equal(p2.ok, false);
  assert.equal(p2.compacted, true);

  // t3 was not pruned because Stage 1 stopped early once within budget
  assert.equal(res.messages[6].content, longPlain);
  // Protected tail tool output untouched
  assert.equal(res.messages[8].content, tailToolContent);
});

test("Stage 1 omits ok when tool content is plain text and can be disabled via maxToolResultChars", async () => {
  const plainLong = "P".repeat(1500);
  const messages: ChatMessage[] = [
    { role: "assistant", content: "", toolCalls: [{ id: "t1", name: "cat", arguments: "{}" }] },
    { role: "tool", toolCallId: "t1", content: plainLong },
    { role: "user", content: "u2" },
    { role: "user", content: "u3" },
  ];

  const pruned = await compactMessages(messages, { maxInputTokens: 150, maxToolResultChars: 80 });
  assert.equal(pruned.report.prunedToolResults, 1);
  const parsed = JSON.parse(pruned.messages[1].content);
  assert.equal("ok" in parsed, false);
  assert.equal(parsed.compacted, true);
  assert.ok(parsed.preview.startsWith("P".repeat(80)));

  // Disabled via Infinity -> goes straight to Stage 2 eviction
  const disabledInf = await compactMessages(messages, { maxInputTokens: 150, maxToolResultChars: Infinity });
  assert.equal(disabledInf.report.prunedToolResults, 0);
  assert.ok(disabledInf.report.droppedMessages > 0);

  // Disabled via <= 0
  const disabledZero = await compactMessages(messages, { maxInputTokens: 150, maxToolResultChars: 0 });
  assert.equal(disabledZero.report.prunedToolResults, 0);
  assert.ok(disabledZero.report.droppedMessages > 0);
});

test("Stage 2 evicts atomic turn groups without orphaning assistant.toolCalls or tool messages", async () => {
  const messages: ChatMessage[] = [
    { role: "system", content: "System prompt 1" },
    { role: "system", content: "System prompt 2" },
    { role: "user", content: "First ask " + "x".repeat(200) },
    {
      role: "assistant",
      content: "Calling two tools",
      toolCalls: [
        { id: "c1", name: "a", arguments: '{"x":1}' },
        { id: "c2", name: "b", arguments: '{"y":2}' },
      ],
    },
    { role: "tool", toolCallId: "c1", content: "res1 " + "y".repeat(200) },
    { role: "tool", toolCallId: "c2", content: "res2 " + "z".repeat(200) },
    { role: "assistant", content: "Follow up answer" },
    {
      role: "assistant",
      content: "Calling latest tool",
      toolCalls: [{ id: "c3", name: "c", arguments: '{"z":3}' }],
    },
    { role: "tool", toolCallId: "c3", content: "res3" },
    { role: "user", content: "Latest prompt" },
  ];

  // Budget allows leading systems + notice + task + latest turns, forcing eviction of earlier turns.
  const res = await compactMessages(messages, {
    maxInputTokens: 135,
    maxToolResultChars: Infinity,
  });

  assert.equal(res.report.compacted, true);
  assert.ok(res.report.droppedMessages >= 4);
  assert.ok(res.report.tokensAfter <= 135);

  // Leading system messages preserved verbatim at start, followed by compaction system notice
  assert.equal(res.messages[0].role, "system");
  assert.equal(res.messages[0].content, "System prompt 1");
  assert.equal(res.messages[1].role, "system");
  assert.equal(res.messages[1].content, "System prompt 2");
  assert.equal(res.messages[2].role, "system");
  assert.match(res.messages[2].content, /Context compacted:/);

  // Verify no orphaned tool messages or unanswered assistant toolCalls remain
  for (let i = 0; i < res.messages.length; i++) {
    const m = res.messages[i];
    if (m.role === "assistant" && m.toolCalls?.length) {
      const expectedIds = m.toolCalls.map((tc) => tc.id);
      const actualIds: string[] = [];
      let j = i + 1;
      while (j < res.messages.length && res.messages[j].role === "tool") {
        actualIds.push(res.messages[j].toolCallId!);
        j++;
      }
      assert.deepEqual(actualIds, expectedIds);
    }
    if (m.role === "tool") {
      // Must be preceded by either another tool message or an assistant with toolCalls
      const prev = res.messages[i - 1];
      assert.ok(prev && (prev.role === "tool" || (prev.role === "assistant" && prev.toolCalls?.length)));
    }
  }
});

test("toAnthropicMessages on compacted history produces valid alternating turns and paired tool blocks", async () => {
  const messages: ChatMessage[] = [
    { role: "system", content: "Be accurate." },
    { role: "user", content: "Turn 1 " + "a".repeat(300) },
    { role: "assistant", content: "Reply 1 " + "b".repeat(300) },
    { role: "user", content: "Turn 2 " + "c".repeat(300) },
    {
      role: "assistant",
      content: "Using tool",
      toolCalls: [
        { id: "id_1", name: "lookup", arguments: '{"q":"foo"}' },
        { id: "id_2", name: "lookup", arguments: '{"q":"bar"}' },
      ],
    },
    { role: "tool", toolCallId: "id_1", content: "val1" },
    { role: "tool", toolCallId: "id_2", content: "val2" },
    { role: "assistant", content: "Got foo and bar." },
    { role: "user", content: "Final question" },
  ];

  const res = await compactMessages(messages, { maxInputTokens: 160, maxToolResultChars: Infinity });
  const anthropic = toAnthropicMessages(res.messages);

  assert.ok(anthropic.length >= 2);
  assert.equal(anthropic[0].role, "user");
  // Compaction notice is role: "system", so no consecutive user string turns are injected
  for (let i = 0; i < anthropic.length; i++) {
    const cur = anthropic[i];
    if (i > 0) {
      assert.notEqual(cur.role, anthropic[i - 1].role);
    }
    if (Array.isArray(cur.content) && cur.content.some((b) => b.type === "tool_result")) {
      const prev = anthropic[i - 1];
      assert.equal(prev?.role, "assistant");
      assert.ok(Array.isArray(prev.content));
      const useIds = prev.content.filter((b) => b.type === "tool_use").map((b) => b.id);
      const resultIds = cur.content.filter((b) => b.type === "tool_result").map((b) => b.tool_use_id);
      assert.deepEqual(resultIds, useIds);
    }
  }

  // Also check when eviction lands right before a user turn (no user-user collision with compaction notice)
  const userTailRes = await compactMessages(
    [
      { role: "system", content: "Be accurate." },
      { role: "user", content: "Old " + "x".repeat(300) },
      { role: "assistant", content: "Old reply " + "y".repeat(300) },
      { role: "user", content: "Latest question" },
      { role: "assistant", content: "Latest reply" },
    ],
    { maxInputTokens: 60 },
  );
  const userTailAnthropic = toAnthropicMessages(userTailRes.messages);
  assert.deepEqual(userTailAnthropic, [
    { role: "user", content: "Latest question" },
    { role: "assistant", content: "Latest reply" },
  ]);
});

test("Stage 2 invokes custom async summarize hook with dropped messages", async () => {
  const messages: ChatMessage[] = [
    { role: "system", content: "sys" },
    { role: "user", content: "one " + "x".repeat(200) },
    { role: "assistant", content: "two " + "y".repeat(200) },
    { role: "user", content: "latest" },
  ];

  let captured: ChatMessage[] = [];
  const res = await compactMessages(messages, {
    maxInputTokens: 60,
    summarize: async (dropped) => {
      captured = dropped;
      return `Summary of ${dropped.length} msgs`;
    },
  });

  assert.equal(res.report.compacted, true);
  assert.equal(res.report.droppedMessages, 2);
  assert.equal(captured.length, 2);
  assert.equal(captured[0].role, "user");
  assert.equal(captured[1].role, "assistant");
  assert.deepEqual(res.messages[1], { role: "system", content: "Summary of 2 msgs" });
  assert.deepEqual(res.messages[2], { role: "user", content: "latest" });
});

test("always keeps the final atomic turn group even under tiny maxInputTokens", async () => {
  const messages: ChatMessage[] = [
    { role: "user", content: "task" },
    { role: "assistant", content: "old turn" },
    {
      role: "assistant",
      content: "calling tool",
      toolCalls: [{ id: "last_1", name: "doIt", arguments: '{"big":"' + "a".repeat(200) + '"}' }],
    },
    { role: "tool", toolCallId: "last_1", content: "result" },
  ];

  const res = await compactMessages(messages, { maxInputTokens: 1 });
  assert.equal(res.report.compacted, true);
  assert.equal(res.report.droppedMessages, 1);
  // Compaction notice + pinned user task + intact 2-message atomic final turn group
  assert.equal(res.messages.length, 4);
  assert.equal(res.messages[0].role, "system");
  assert.equal(res.messages[1].role, "user");
  assert.equal(res.messages[2].role, "assistant");
  assert.equal(res.messages[3].role, "tool");
  assert.equal(res.messages[3].toolCallId, "last_1");
  assert.equal(toAnthropicMessages(res.messages)[0].role, "user");
});

test("pins sole user task when evicting it would leave assistant-first history and replaces prior notices", async () => {
  const initial: ChatMessage[] = [
    { role: "system", content: "sys" },
    { role: "user", content: "THE TASK" },
    { role: "assistant", content: "", toolCalls: [{ id: "1", name: "t", arguments: "{}" }] },
    { role: "tool", toolCallId: "1", content: "a".repeat(200) },
    { role: "assistant", content: "", toolCalls: [{ id: "2", name: "t", arguments: "{}" }] },
    { role: "tool", toolCallId: "2", content: "b".repeat(200) },
  ];

  const pass1 = await compactMessages(initial, { maxInputTokens: 100, keepLastTurns: 1, maxToolResultChars: 50 });
  assert.equal(pass1.report.compacted, true);
  assert.equal(pass1.messages.filter((m) => m.role === "system").length, 2);
  assert.equal(pass1.messages.some((m) => m.role === "user" && m.content === "THE TASK"), true);
  assert.equal(toAnthropicMessages(pass1.messages)[0].role, "user");

  const nextHistory: ChatMessage[] = [
    ...pass1.messages,
    { role: "assistant", content: "", toolCalls: [{ id: "3", name: "t", arguments: "{}" }] },
    { role: "tool", toolCallId: "3", content: "c".repeat(200) },
  ];
  const pass2 = await compactMessages(nextHistory, { maxInputTokens: 100, keepLastTurns: 1, maxToolResultChars: 50 });
  assert.equal(pass2.messages.filter((m) => m.role === "system").length, 2, "prior notice is replaced, not stacked");
  assert.equal(pass2.messages.some((m) => m.role === "user" && m.content === "THE TASK"), true);
  assert.equal(toAnthropicMessages(pass2.messages)[0].role, "user");

  // Also check custom summarize receives the previous summary when folding prior notices.
  let seenInput: ChatMessage[] = [];
  const sum1 = await compactMessages(initial, {
    maxInputTokens: 90,
    keepLastTurns: 1,
    maxToolResultChars: Infinity,
    summarize: (dropped) => `S1(${dropped.length})`,
  });
  const sum2 = await compactMessages(
    [
      ...sum1.messages,
      { role: "assistant", content: "", toolCalls: [{ id: "3", name: "t", arguments: "{}" }] },
      { role: "tool", toolCallId: "3", content: "c".repeat(200) },
    ],
    {
      maxInputTokens: 90,
      keepLastTurns: 1,
      maxToolResultChars: Infinity,
      summarize: (dropped) => {
        seenInput = dropped;
        return `S2(${dropped.length})`;
      },
    },
  );
  assert.equal(sum2.messages.filter((m) => m.role === "system").length, 2);
  assert.equal(seenInput[0].role, "system");
  assert.equal(seenInput[0].content, "S1(2)");
});

test("evicting assistant turn between two user turns never glues consecutive user messages in Anthropic", async () => {
  const messages: ChatMessage[] = [
    { role: "system", content: "Be helpful." },
    { role: "user", content: "First question" },
    { role: "assistant", content: "Long answer " + "a".repeat(400) },
    { role: "user", content: "Follow-up question" },
  ];

  const res = await compactMessages(messages, { maxInputTokens: 80 });
  assert.equal(res.report.compacted, true);

  const anthropic = toAnthropicMessages(res.messages);
  assert.ok(anthropic.length >= 1);
  assert.equal(anthropic[0].role, "user");
  for (let i = 1; i < anthropic.length; i++) {
    assert.notEqual(anthropic[i].role, anthropic[i - 1].role);
  }
});

test("single final group or system-only history over budget keeps all messages without crashing", async () => {
  const singleGroup: ChatMessage[] = [{ role: "user", content: "hello ".repeat(50) }];
  const res1 = await compactMessages(singleGroup, { maxInputTokens: 10 });
  assert.equal(res1.report.compacted, false);
  assert.equal(res1.report.droppedMessages, 0);
  assert.deepEqual(res1.messages, singleGroup);

  const systemOnly: ChatMessage[] = [{ role: "system", content: "sys ".repeat(50) }];
  const res2 = await compactMessages(systemOnly, { maxInputTokens: 10 });
  assert.equal(res2.report.compacted, false);
  assert.equal(res2.report.droppedMessages, 0);
  assert.deepEqual(res2.messages, systemOnly);
});

test("keepLastTurns: 0 allows Stage 1 pruning on the final turn group while Stage 2 still preserves it", async () => {
  const messages: ChatMessage[] = [
    { role: "assistant", content: "", toolCalls: [{ id: "t1", name: "fn", arguments: "{}" }] },
    { role: "tool", toolCallId: "t1", content: JSON.stringify({ ok: true, result: "z".repeat(400) }) },
  ];

  const res = await compactMessages(messages, {
    maxInputTokens: 80,
    keepLastTurns: 0,
    maxToolResultChars: 50,
  });

  assert.equal(res.report.compacted, true);
  assert.equal(res.report.prunedToolResults, 1);
  assert.equal(res.report.droppedMessages, 0);
  assert.equal(res.messages.length, 2);
});

test("throws RangeError for invalid options", async () => {
  const msgs: ChatMessage[] = [{ role: "user", content: "hi" }];

  for (const badMax of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    await assert.rejects(() => compactMessages(msgs, { maxInputTokens: badMax }), RangeError);
  }

  for (const badKeep of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    await assert.rejects(() => compactMessages(msgs, { maxInputTokens: 100, keepLastTurns: badKeep }), RangeError);
  }
});
