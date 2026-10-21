import type { MemoryCondition } from "./types.js";

const CONDITION_KEYS = ["domain", "task", "object", "audience", "language", "channel"] as const;

export function normalizeMemoryCondition(condition: MemoryCondition): MemoryCondition {
  const normalized: MemoryCondition = {};
  for (const key of CONDITION_KEYS) {
    const value = normalizeSlot(condition[key]);
    if (value) normalized[key] = value;
  }
  const customEntries: Array<[string, string]> = [];
  for (const [key, value] of Object.entries(condition.custom ?? {})) {
    const normalizedKey = normalizeSlot(key);
    const normalizedValue = normalizeSlot(value);
    if (normalizedKey && normalizedValue) customEntries.push([normalizedKey, normalizedValue]);
  }
  customEntries.sort(([a], [b]) => a.localeCompare(b));
  if (customEntries.length > 0) {
    normalized.custom = Object.fromEntries(customEntries);
  }
  return normalized;
}

export function conditionSignature(condition: MemoryCondition): string {
  const normalized = normalizeMemoryCondition(condition);
  const parts: string[] = [];
  for (const key of CONDITION_KEYS) {
    const value = normalized[key];
    if (value) parts.push(`${key}:${value}`);
  }
  for (const [key, value] of Object.entries(normalized.custom ?? {})) {
    parts.push(`${key}:${value}`);
  }
  return parts.length > 0 ? parts.join("|") : "general";
}

export function conditionSimilarity(a: MemoryCondition | string, b: MemoryCondition | string): number {
  const aTokens = conditionTokens(a);
  const bTokens = conditionTokens(b);
  if (aTokens.size === 0 || bTokens.size === 0) return 0;
  let overlap = 0;
  for (const token of aTokens) {
    if (bTokens.has(token)) overlap += 1;
  }
  return (2 * overlap) / (aTokens.size + bTokens.size);
}

export function inferConditionFromText(text: string): MemoryCondition {
  const normalized = normalizeText(text);
  const condition: MemoryCondition = {};
  if (/\b(code|debug|typescript|javascript|python|api|repo|test|build|error)\b/u.test(normalized)) {
    condition.domain = "software_engineering";
  } else if (/\b(paper|research|benchmark|dataset|experiment|ablation|method|model)\b/u.test(normalized)) {
    condition.domain = "academic_research";
  } else if (/\b(email|message|reply|tone|rewrite|writing|draft)\b/u.test(normalized)) {
    condition.domain = "writing";
  }

  if (/\b(explain|definition|concept|theory|why|how)\b/u.test(normalized) || /解释|定义|理论|为什么|如何/u.test(text)) {
    condition.task = "explanation";
  } else if (/\b(review|revise|rewrite|polish|edit)\b/u.test(normalized) || /修改|润色|改写/u.test(text)) {
    condition.task = "revision";
  } else if (/\b(test|evaluate|benchmark|metric|diagnose)\b/u.test(normalized) || /测试|评估|诊断/u.test(text)) {
    condition.task = "evaluation";
  } else if (/\b(plan|design|architecture|implement|build)\b/u.test(normalized) || /设计|实现|架构|计划/u.test(text)) {
    condition.task = "implementation";
  }

  if (/\b(memory|preference|state|condition|retrieval)\b/u.test(normalized) || /记忆|偏好|状态|检索/u.test(text)) {
    condition.object = "memory_system";
  } else if (/\b(prompt|instruction)\b/u.test(normalized) || /提示词|指令/u.test(text)) {
    condition.object = "prompt";
  }

  if (/中文|用中文|Chinese/iu.test(text)) condition.language = "chinese";
  if (/\benglish\b|英文/iu.test(text)) condition.language = "english";
  const temporalScope = inferLocalTemporalScope(text);
  if (temporalScope) condition.custom = { ...(condition.custom ?? {}), temporal_scope: temporalScope };
  return normalizeMemoryCondition(condition);
}

export function inferLocalTemporalScope(text: string): string | undefined {
  const normalized = normalizeText(text);
  if (/\btoday\b/u.test(normalized) || /今天/u.test(text)) return "today";
  if (/\btonight\b/u.test(normalized) || /今晚/u.test(text)) return "tonight";
  if (/\bthis time\b/u.test(normalized) || /这一次|这次/u.test(text)) return "this_time";
  if (/\b(?:for now|right now)\b/u.test(normalized) || /暂时|现在/u.test(text)) return "for_now";
  if (/\bthis session\b/u.test(normalized) || /本次会话/u.test(text)) return "this_session";
  if (/\bfor this task\b/u.test(normalized) || /当前任务|这项任务/u.test(text)) return "current_task";
  return undefined;
}

export function normalizeText(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}_]+/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

export function normalizeSlot(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const normalized = normalizeText(value).replace(/\s+/gu, "_");
  return normalized || undefined;
}

export function memoryStateKey(input: { sessionId: string; conditionSignature: string; axis: string }): string {
  return [
    normalizeSlot(input.sessionId) ?? "session",
    normalizeSlot(input.conditionSignature) ?? "general",
    normalizeSlot(input.axis) ?? "axis",
  ].join("::");
}

function conditionTokens(value: MemoryCondition | string): Set<string> {
  const signature = typeof value === "string" ? value : conditionSignature(value);
  return new Set(
    signature
      .split(/[^a-z0-9_]+/u)
      .map((token) => token.trim())
      .filter((token) => token.length > 0 && !STOPWORDS.has(token)),
  );
}

const STOPWORDS = new Set(["general", "domain", "task", "object", "audience", "language", "channel"]);
