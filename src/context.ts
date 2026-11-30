import type { ChatMessage } from "./llm.ts";

export interface ContextGuardOptions {
  /** Maximum estimated input tokens allowed before compaction runs. Must be a positive finite number. */
  maxInputTokens: number;
  /** Number of most-recent non-system atomic turn groups to protect from Stage 1 pruning and prefer keeping in Stage 2 (default 2). */
  keepLastTurns?: number;
  /** Stage 1 compaction: older tool messages whose content exceeds this many chars are shrunk to a preview before whole turns are evicted (default 1200). Set Infinity or <= 0 to disable Stage 1. */
  maxToolResultChars?: number;
  /** Optional hook to summarize evicted messages during Stage 2 compaction. */
  summarize?: (dropped: ChatMessage[]) => string | Promise<string>;
}

export interface ContextCompactionReport {
  compacted: boolean;
  tokensBefore: number;
  tokensAfter: number;
  prunedToolResults: number;
  droppedMessages: number;
}

interface NoticeMeta {
  droppedCount: number;
  droppedToolCalls: number;
}

const COMPACTION_NOTICES = new WeakMap<ChatMessage, NoticeMeta>();
const DEFAULT_NOTICE_RE =
  /^\[Context compacted: (\d+) earlier messages \((\d+) tool calls\) omitted to stay within \d+-token budget\]$/;

function getNoticeMeta(msg: ChatMessage): NoticeMeta | undefined {
  if (msg.role !== "system") return undefined;
  const tracked = COMPACTION_NOTICES.get(msg);
  if (tracked) return tracked;
  const match = DEFAULT_NOTICE_RE.exec(msg.content);
  if (match) {
    return { droppedCount: Number(match[1]), droppedToolCalls: Number(match[2]) };
  }
  return undefined;
}

function createNoticeMessage(content: string, meta: NoticeMeta): ChatMessage {
  const msg: ChatMessage = { role: "system", content };
  COMPACTION_NOTICES.set(msg, meta);
  return msg;
}

/** Deterministic zero-dependency token estimate using UTF-8 byte length (~4 bytes/token). */
export function estimateTokens(text: string): number {
  if (!text) return 0;
  return Math.ceil(Buffer.byteLength(text, "utf8") / 4);
}

/** Estimate token count for a single ChatMessage including framing and tool call metadata. */
export function estimateMessageTokens(message: ChatMessage): number {
  let tokens = 4 + estimateTokens(message.content);
  if (message.toolCalls) {
    for (const tc of message.toolCalls) {
      tokens += 4 + estimateTokens(tc.id) + estimateTokens(tc.name) + estimateTokens(tc.arguments);
    }
  }
  if (message.toolCallId) {
    tokens += estimateTokens(message.toolCallId);
  }
  return tokens;
}

/** Estimate total tokens across a list of ChatMessages. */
export function estimateMessagesTokens(messages: ChatMessage[]): number {
  let total = 0;
  for (const message of messages) {
    total += estimateMessageTokens(message);
  }
  return total;
}

function validateOptions(opts: ContextGuardOptions): void {
  if (!Number.isFinite(opts.maxInputTokens) || opts.maxInputTokens <= 0) {
    throw new RangeError("maxInputTokens must be a positive number");
  }
  if (opts.keepLastTurns !== undefined && (!Number.isInteger(opts.keepLastTurns) || opts.keepLastTurns < 0)) {
    throw new RangeError("keepLastTurns must be a non-negative integer");
  }
}

/**
 * Separate leading system messages from the conversation body and group the body
 * into atomic turn groups so an assistant tool-call message is never separated
 * from its answering tool-result messages.
 */
function groupTurns(messages: ChatMessage[]): { leadingSystem: ChatMessage[]; groups: ChatMessage[][] } {
  let start = 0;
  while (start < messages.length && messages[start].role === "system") {
    start++;
  }
  const leadingSystem = messages.slice(0, start);
  const groups: ChatMessage[][] = [];

  let i = start;
  while (i < messages.length) {
    const msg = messages[i];
    if (msg.role === "assistant" && msg.toolCalls?.length) {
      const group: ChatMessage[] = [msg];
      i++;
      while (i < messages.length && messages[i].role === "tool") {
        group.push(messages[i]);
        i++;
      }
      groups.push(group);
    } else {
      groups.push([msg]);
      i++;
    }
  }

  return { leadingSystem, groups };
}

function parseToolOk(content: string): boolean | undefined {
  try {
    const parsed = JSON.parse(content);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed) && typeof parsed.ok === "boolean") {
      return parsed.ok;
    }
  } catch {
    // Non-JSON tool content omits `ok`.
  }
  return undefined;
}

function pruneToolMessage(msg: ChatMessage, limit: number): ChatMessage {
  const ok = parseToolOk(msg.content);
  const preview = `${msg.content.slice(0, limit)}… [pruned ${msg.content.length - limit} chars]`;
  return {
    ...msg,
    content: JSON.stringify({ ok, compacted: true, preview }),
  };
}

function pruneOlderToolResults(
  groups: ChatMessage[][],
  keepLastTurns: number,
  maxToolResultChars: number,
  initialTokens: number,
  maxInputTokens: number,
): { prunedToolResults: number; totalTokens: number } {
  const olderEnd = Math.max(0, groups.length - keepLastTurns);
  let prunedToolResults = 0;
  let totalTokens = initialTokens;

  for (let g = 0; g < olderEnd; g++) {
    const group = groups[g];
    for (let m = 0; m < group.length; m++) {
      const msg = group[m];
      if (msg.role !== "tool" || msg.content.length <= maxToolResultChars) continue;

      const replacement = pruneToolMessage(msg, maxToolResultChars);
      totalTokens += estimateMessageTokens(replacement) - estimateMessageTokens(msg);
      group[m] = replacement;
      prunedToolResults++;

      if (totalTokens <= maxInputTokens) {
        return { prunedToolResults, totalTokens };
      }
    }
  }

  return { prunedToolResults, totalTokens };
}

function formatDefaultSummary(droppedCount: number, droppedToolCalls: number, maxInputTokens: number): string {
  return `[Context compacted: ${droppedCount} earlier messages (${droppedToolCalls} tool calls) omitted to stay within ${maxInputTokens}-token budget]`;
}

function firstAnthropicRole(messages: ChatMessage[]): "user" | "assistant" | undefined {
  for (const m of messages) {
    if (m.role === "system") continue;
    if (m.role === "tool") return "user";
    if (m.role === "assistant" && m.toolCalls?.length) return "assistant";
    if (m.content) return m.role as "user" | "assistant";
  }
  return undefined;
}

/**
 * Evict the next oldest turn group(s) while preserving the Anthropic `user`-first
 * invariant (never dropping the sole remaining `user` task, never leaving an
 * `assistant` turn at the front when a `user` turn exists, and never splicing an
 * intermediate `assistant` turn in a way that glues two `user` messages together).
 */
function evictNextTurn(
  groups: ChatMessage[][],
  realSystemTokens: number,
  noticeTokens: number,
  maxInputTokens: number,
): ChatMessage[] {
  if (groups.length <= 1) return [];

  const firstUserIdx = groups.findIndex((g) => g[0].role === "user");
  if (firstUserIdx === -1 || firstUserIdx > 0) {
    return groups.shift()!;
  }

  const secondUserIdx = groups.findIndex((g, idx) => idx > 0 && g[0].role === "user");
  if (secondUserIdx === -1) {
    // Only one user turn exists (the original task): evict intermediate turns after it, never the task itself.
    if (groups.length <= 2) return [];
    return groups.splice(1, 1)[0];
  }

  if (
    secondUserIdx === groups.length - 1 &&
    secondUserIdx > 1 &&
    groups.length > 2 &&
    groups[1][0].role !== "user" &&
    firstAnthropicRole(groups.slice(2).flat()) === "assistant" &&
    realSystemTokens +
      noticeTokens +
      estimateMessagesTokens(groups[0]) +
      estimateMessagesTokens(groups[groups.length - 1]) <=
      maxInputTokens
  ) {
    return groups.splice(1, 1)[0];
  }

  return groups.splice(0, secondUserIdx).flat();
}

/**
 * Compact a ChatMessage history to fit within `opts.maxInputTokens` without
 * mutating the input or breaking OpenAI/Anthropic tool-call wire invariants.
 */
export async function compactMessages(
  messages: ChatMessage[],
  opts: ContextGuardOptions,
): Promise<{ messages: ChatMessage[]; report: ContextCompactionReport }> {
  validateOptions(opts);

  const tokensBefore = estimateMessagesTokens(messages);
  if (tokensBefore <= opts.maxInputTokens) {
    return {
      messages: [...messages],
      report: {
        compacted: false,
        tokensBefore,
        tokensAfter: tokensBefore,
        prunedToolResults: 0,
        droppedMessages: 0,
      },
    };
  }

  const { leadingSystem, groups } = groupTurns(messages);
  if (groups.length === 0) {
    return {
      messages: [...leadingSystem],
      report: {
        compacted: false,
        tokensBefore,
        tokensAfter: tokensBefore,
        prunedToolResults: 0,
        droppedMessages: 0,
      },
    };
  }

  const realSystem: ChatMessage[] = [];
  const priorNotices: ChatMessage[] = [];
  let priorCount = 0;
  let priorToolCalls = 0;
  for (const msg of leadingSystem) {
    const meta = getNoticeMeta(msg);
    if (meta) {
      priorNotices.push(msg);
      priorCount += meta.droppedCount;
      priorToolCalls += meta.droppedToolCalls;
    } else {
      realSystem.push(msg);
    }
  }
  const priorNotice = priorNotices.at(-1);

  const keepLastTurns = opts.keepLastTurns ?? 2;
  const maxToolResultChars = opts.maxToolResultChars ?? 1200;

  let totalTokens = tokensBefore;
  let prunedToolResults = 0;

  // Stage 1: shrink oversized tool results in older turn groups before evicting turns.
  if (maxToolResultChars > 0 && Number.isFinite(maxToolResultChars)) {
    const stage1 = pruneOlderToolResults(groups, keepLastTurns, maxToolResultChars, totalTokens, opts.maxInputTokens);
    prunedToolResults = stage1.prunedToolResults;
    totalTokens = stage1.totalTokens;
  }

  // Stage 2: evict oldest atomic turn groups while keeping the task / body user-first and final group intact.
  const newlyDropped: ChatMessage[] = [];
  let newlyDroppedToolCalls = 0;
  let noticeMessage: ChatMessage | undefined = priorNotice;

  const realSystemTokens = estimateMessagesTokens(realSystem);
  const existingNoticeTokens = estimateMessagesTokens(priorNotices);
  let bodyTokens = totalTokens - realSystemTokens - existingNoticeTokens;

  const recordEvicted = (evicted: ChatMessage[]) => {
    for (const msg of evicted) {
      newlyDropped.push(msg);
      newlyDroppedToolCalls += msg.toolCalls?.length ?? 0;
      bodyTokens -= estimateMessageTokens(msg);
    }
  };

  const currentNoticeTokens = () =>
    newlyDropped.length === 0 ? existingNoticeTokens : noticeMessage ? estimateMessageTokens(noticeMessage) : 0;

  if (totalTokens > opts.maxInputTokens && groups.length > 1) {
    while (groups.length > 1) {
      const noticeTokens = currentNoticeTokens();
      if (realSystemTokens + noticeTokens + bodyTokens <= opts.maxInputTokens) {
        break;
      }
      const evicted = evictNextTurn(groups, realSystemTokens, noticeTokens, opts.maxInputTokens);
      if (evicted.length === 0) break;
      recordEvicted(evicted);
      const meta: NoticeMeta = {
        droppedCount: priorCount + newlyDropped.length,
        droppedToolCalls: priorToolCalls + newlyDroppedToolCalls,
      };
      noticeMessage = createNoticeMessage(
        formatDefaultSummary(meta.droppedCount, meta.droppedToolCalls, opts.maxInputTokens),
        meta,
      );
    }

    if (newlyDropped.length > 0 && opts.summarize) {
      const buildSummary = async () => {
        const input = priorNotice ? [priorNotice, ...newlyDropped] : [...newlyDropped];
        const content = await opts.summarize!(input);
        return createNoticeMessage(content, {
          droppedCount: priorCount + newlyDropped.length,
          droppedToolCalls: priorToolCalls + newlyDroppedToolCalls,
        });
      };

      noticeMessage = await buildSummary();
      // If a custom summary still pushes total tokens over budget, evict further while possible.
      while (
        groups.length > 1 &&
        realSystemTokens + estimateMessageTokens(noticeMessage) + bodyTokens > opts.maxInputTokens
      ) {
        const noticeTokens = estimateMessageTokens(noticeMessage);
        const evicted = evictNextTurn(groups, realSystemTokens, noticeTokens, opts.maxInputTokens);
        if (evicted.length === 0) break;
        recordEvicted(evicted);
        noticeMessage = await buildSummary();
      }
    }
  }

  const resultMessages: ChatMessage[] = [
    ...realSystem,
    ...(noticeMessage ? [noticeMessage] : []),
    ...groups.flat(),
  ];
  const tokensAfter = estimateMessagesTokens(resultMessages);

  return {
    messages: resultMessages,
    report: {
      compacted: prunedToolResults > 0 || newlyDropped.length > 0,
      tokensBefore,
      tokensAfter,
      prunedToolResults,
      droppedMessages: newlyDropped.length,
    },
  };
}
