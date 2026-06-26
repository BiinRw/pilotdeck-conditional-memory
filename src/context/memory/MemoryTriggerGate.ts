import type { ModelRuntime } from "../../model/ModelRuntime.js";
import type { CanonicalModelRequest, CanonicalOutputSchema } from "../../model/protocol/canonical.js";
import { extractStructuredOutput } from "../../model/structuredOutput/extractStructuredOutput.js";
import type { PreferenceExtractorModelRef } from "./PreferenceExtractor.js";
import type { PreferenceState } from "./SelectiveMemoryStore.js";

export type MemoryTriggerLane =
  | "preference"
  | "profile"
  | "detail"
  | "feedback"
  | "conflict"
  | "sensitive";

export type MemoryTriggerStrength = "none" | "weak" | "medium" | "strong";

export type MemoryTriggerAction = "skip" | "extract" | "reject_sensitive";

export type MemoryTriggerDecision = {
  shouldExtract: boolean;
  lanes: MemoryTriggerLane[];
  strength: MemoryTriggerStrength;
  action: MemoryTriggerAction;
  reason: string;
  sourceSpans: string[];
  gate: "rule" | "model" | "rule+model";
};

export type RuleMemoryTriggerDecision = MemoryTriggerDecision & {
  disposition: "trigger" | "skip" | "ambiguous";
};

export type MemoryTriggerInput = {
  sessionId: string;
  userSegments: string[];
  assistantSegments?: string[];
  currentPreferenceStates?: PreferenceState[];
};

type ModelTriggerOutput = {
  should_extract: boolean;
  lanes: MemoryTriggerLane[];
  strength: MemoryTriggerStrength;
  reason: string;
  source_spans: string[];
};

const TRIGGER_OUTPUT_SCHEMA: CanonicalOutputSchema = {
  name: "memory_trigger_decision",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["should_extract", "lanes", "strength", "reason", "source_spans"],
    properties: {
      should_extract: { type: "boolean" },
      lanes: {
        type: "array",
        items: {
          type: "string",
          enum: ["preference", "profile", "detail", "feedback", "conflict", "sensitive"],
        },
      },
      strength: { type: "string", enum: ["none", "weak", "medium", "strong"] },
      reason: { type: "string" },
      source_spans: {
        type: "array",
        items: { type: "string" },
      },
    },
  },
};

const TRIGGER_SYSTEM_PROMPT = [
  "You are a cheap memory trigger classifier.",
  "Decide whether the latest user turns contain user-memory signals worth sending to a memory extractor.",
  "Do not extract the memory itself.",
  "Return should_extract=true only when the user states or updates durable preferences, profile facts, reusable needs, recurring interests, meaningful project/task details, feedback about assistant behavior, or corrections to older memory.",
  "Return should_extract=false for ordinary questions, one-off task parameters, generic code errors, pure concept explanations, quoted content, or content with no user-memory value.",
  "Use lane=preference for durable likes, dislikes, style, wording, language, format, constraints, or defaults.",
  "Use lane=profile for identity, role, location, relationships, stable background, recurring interests, habits, needs, opinions, or curiosities.",
  "Use lane=detail for ongoing project/topic facts that may matter later in the same task or session.",
  "Use lane=feedback for user feedback about prior assistant output.",
  "Use lane=conflict for corrections, negations, changed preferences, or exceptions to prior memory.",
  "Use lane=sensitive for private credentials, secrets, payment numbers, government identifiers, or high-risk personal data; in that case should_extract=false.",
  "If uncertain and there is a plausible durable user-memory signal, prefer should_extract=true with strength=weak.",
  "Return valid JSON only.",
].join("\n");

const MEMORY_LANES: ReadonlySet<MemoryTriggerLane> = new Set([
  "preference",
  "profile",
  "detail",
  "feedback",
  "conflict",
  "sensitive",
]);

const STRONG_NEGATIVE_PATTERNS = [
  /^what\s+(is|are|does|do)\b/iu,
  /^why\b/iu,
  /^how\s+(do|does|can|to)\b/iu,
  /^explain\b/iu,
  /^summari[sz]e\b/iu,
  /^translate\b/iu,
  /^write\b/iu,
  /^fix\b/iu,
  /^debug\b/iu,
  /^can you\b/iu,
  /^could you\b/iu,
  /^help me\b/iu,
  /^什么是/u,
  /^为什么/u,
  /^怎么/u,
  /^如何/u,
  /^解释/u,
  /^总结/u,
  /^翻译/u,
  /^写/u,
  /^帮我/u,
];

const SENSITIVE_PATTERNS = [
  /\b(api[\s_-]?key|secret[\s_-]?key|access token|refresh token|password|passwd|private key)\b/iu,
  /\b\d{3}-\d{2}-\d{4}\b/u,
  /\b(?:\d[ -]*?){13,19}\b/u,
  /密码|密钥|身份证号|银行卡号|信用卡号|私钥/u,
];

const PREFERENCE_PATTERNS = [
  /\bi\s+(prefer|like|love|hate|dislike|want|need)\b/iu,
  /\bi'?d\s+(rather|prefer|like)\b/iu,
  /\bmy\s+(preference|default|style)\b/iu,
  /\b(always|usually|normally|by default|from now on)\b/iu,
  /\bplease\s+(use|avoid|keep|make|do not|don't)\b/iu,
  /我(更)?(喜欢|偏好|希望|想要|需要|讨厌|不喜欢)/u,
  /以后|通常|默认|一直|优先|尽量|不要|别再|不需要|越.*越好/u,
];

const PROFILE_PATTERNS = [
  /\bmy name is\b/iu,
  /\bi\s+(am|live|work|study)\b/iu,
  /\bi'?m\s+(a|an|from|in|working as|studying)\b/iu,
  /\bmy\s+(job|role|advisor|teacher|friend|family|partner|project|background|major)\b/iu,
  /我是|我叫|我住在|我来自|我在.*工作|我的(职业|导师|老师|朋友|家人|专业|背景)/u,
];

const DETAIL_PATTERNS = [
  /\bi\s+(am|i'?m)\s+(working on|writing|building|researching|planning|designing)\b/iu,
  /\bmy\s+(project|paper|thesis|experiment|dataset|system|app|goal|plan)\b/iu,
  /\bfor\s+(this|my)\s+(project|paper|thesis|experiment|dataset|system|app)\b/iu,
  /我(正在|在)(做|写|研究|设计|构建|实现)/u,
  /我的(项目|论文|实验|数据集|系统|应用|目标|计划)/u,
];

const FEEDBACK_PATTERNS = [
  /\b(that|this|it)\s+(works|worked|helps|helped|is good|is better|is wrong|is not right|doesn'?t work)\b/iu,
  /\b(last time|previous answer|previous response|earlier)\b/iu,
  /\btoo\s+(long|short|verbose|formal|casual|complex|simple)\b/iu,
  /这个(很好|不错|不行|不适合|更好|有问题)/u,
  /上次|之前的回答|太(长|短|啰嗦|正式|复杂|简单)/u,
];

const CONFLICT_PATTERNS = [
  /\b(no longer|not anymore|instead|rather than|changed my mind|from now on|stop|don't use|do not use)\b/iu,
  /\bactually\b.*\b(not|prefer|want|need)\b/iu,
  /不再|不是.*而是|而不是|改主意|以后别|不要再|从现在开始|其实.*不/u,
];

export class MemoryTriggerGate {
  constructor(
    private readonly options: {
      runtime?: ModelRuntime;
      model?: PreferenceExtractorModelRef;
      timeoutMs?: number;
      onDebug?: (event: Record<string, unknown>) => void;
    } = {},
  ) {}

  async decide(input: MemoryTriggerInput): Promise<MemoryTriggerDecision> {
    const rule = decideMemoryTriggerByRules(input);
    if (rule.disposition !== "ambiguous" || !this.options.runtime || !this.options.model) {
      return stripDisposition(rule);
    }

    const modelDecision = await this.decideWithModel(input, rule);
    if (modelDecision) return modelDecision;
    return stripDisposition({
      ...rule,
      shouldExtract: true,
      action: "extract",
      strength: rule.strength === "none" ? "weak" : rule.strength,
      reason: `${rule.reason}; model_fallback_failed`,
      gate: "rule",
    });
  }

  private async decideWithModel(
    input: MemoryTriggerInput,
    rule: RuleMemoryTriggerDecision,
  ): Promise<MemoryTriggerDecision | undefined> {
    const request: CanonicalModelRequest = {
      provider: this.options.model!.provider,
      model: this.options.model!.model,
      systemPrompt: TRIGGER_SYSTEM_PROMPT,
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: buildTriggerUserPrompt(input, rule) }],
        },
      ],
      maxOutputTokens: 500,
      temperature: 0,
      thinking: { enabled: false },
      stream: false,
      outputSchema: TRIGGER_OUTPUT_SCHEMA,
    };

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), this.options.timeoutMs ?? 8_000);
      try {
        const response = await this.options.runtime!.complete(request, { signal: controller.signal });
        const parsed = extractStructuredOutput(response, { validate: validateModelTriggerOutput });
        if (!parsed.ok) {
          this.options.onDebug?.({
            stage: "memory_trigger_parse_failed",
            provider: this.options.model!.provider,
            model: this.options.model!.model,
            error: parsed.reason,
          });
          return undefined;
        }
        return modelOutputToDecision(parsed.value as ModelTriggerOutput);
      } finally {
        clearTimeout(timeout);
      }
    } catch (error) {
      this.options.onDebug?.({
        stage: "memory_trigger_request_failed",
        provider: this.options.model!.provider,
        model: this.options.model!.model,
        error: error instanceof Error ? error.message : String(error),
      });
      return undefined;
    }
  }
}

export function decideMemoryTriggerByRules(input: MemoryTriggerInput): RuleMemoryTriggerDecision {
  const userSegments = normalizeSegments(input.userSegments);
  if (userSegments.length === 0) {
    return {
      shouldExtract: false,
      lanes: [],
      strength: "none",
      action: "skip",
      reason: "no_user_segments",
      sourceSpans: [],
      gate: "rule",
      disposition: "skip",
    };
  }

  const lanes = new Set<MemoryTriggerLane>();
  const sourceSpans: string[] = [];
  let score = 0;

  for (const segment of userSegments) {
    const normalized = normalize(segment);
    const matchedLanes = inferLanes(segment, normalized);
    if (matchedLanes.includes("sensitive")) {
      return {
        shouldExtract: false,
        lanes: ["sensitive"],
        strength: "strong",
        action: "reject_sensitive",
        reason: "sensitive_signal_detected",
        sourceSpans: [segment],
        gate: "rule",
        disposition: "skip",
      };
    }
    if (matchedLanes.length > 0) {
      for (const lane of matchedLanes) lanes.add(lane);
      if (sourceSpans.length < 4) sourceSpans.push(segment);
      score += scoreSegment(matchedLanes, normalized);
      continue;
    }

    if (hasPersonalContext(normalized)) {
      lanes.add("detail");
      if (sourceSpans.length < 4) sourceSpans.push(segment);
      score += 1;
    }
  }

  if (lanes.size > 0 && score >= 3) {
    return {
      shouldExtract: true,
      lanes: [...lanes],
      strength: score >= 5 ? "strong" : "medium",
      action: "extract",
      reason: "rule_memory_signal_detected",
      sourceSpans,
      gate: "rule",
      disposition: "trigger",
    };
  }

  if (lanes.size > 0) {
    return {
      shouldExtract: true,
      lanes: [...lanes],
      strength: "weak",
      action: "extract",
      reason: "weak_rule_memory_signal_detected",
      sourceSpans,
      gate: "rule",
      disposition: "ambiguous",
    };
  }

  const joined = userSegments.join("\n");
  const normalizedJoined = normalize(joined);
  const looksLikeGenericTask = STRONG_NEGATIVE_PATTERNS.some((pattern) => pattern.test(normalizedJoined));
  const hasQuestion = /[?？]$/u.test(joined.trim());
  if (looksLikeGenericTask || hasQuestion) {
    return {
      shouldExtract: false,
      lanes: [],
      strength: "none",
      action: "skip",
      reason: looksLikeGenericTask ? "generic_task_or_question" : "question_without_memory_signal",
      sourceSpans: [],
      gate: "rule",
      disposition: "skip",
    };
  }

  return {
    shouldExtract: false,
    lanes: [],
    strength: "none",
    action: "skip",
    reason: "no_memory_signal_detected",
    sourceSpans: [],
    gate: "rule",
    disposition: "skip",
  };
}

function inferLanes(segment: string, normalized: string): MemoryTriggerLane[] {
  const lanes = new Set<MemoryTriggerLane>();
  if (SENSITIVE_PATTERNS.some((pattern) => pattern.test(segment))) lanes.add("sensitive");
  if (PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))) lanes.add("preference");
  if (PROFILE_PATTERNS.some((pattern) => pattern.test(normalized))) lanes.add("profile");
  if (DETAIL_PATTERNS.some((pattern) => pattern.test(normalized))) lanes.add("detail");
  if (FEEDBACK_PATTERNS.some((pattern) => pattern.test(normalized))) lanes.add("feedback");
  if (CONFLICT_PATTERNS.some((pattern) => pattern.test(normalized))) lanes.add("conflict");
  return [...lanes];
}

function scoreSegment(lanes: MemoryTriggerLane[], normalized: string): number {
  let score = 0;
  if (lanes.includes("preference")) score += 2;
  if (lanes.includes("profile")) score += 2;
  if (lanes.includes("detail")) score += 1;
  if (lanes.includes("feedback")) score += 1;
  if (lanes.includes("conflict")) score += 2;
  if (/\b(always|usually|normally|by default|from now on)\b/iu.test(normalized) || /以后|通常|默认|一直/u.test(normalized)) {
    score += 1;
  }
  return score;
}

function hasPersonalContext(normalized: string): boolean {
  if (!/\bi\b|\bmy\b|\bme\b|我|我的/u.test(normalized)) return false;
  if (STRONG_NEGATIVE_PATTERNS.some((pattern) => pattern.test(normalized))) return false;
  return normalized.length >= 12 && normalized.length <= 220;
}

function normalizeSegments(values: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const value of values) {
    const normalized = value.trim().replace(/\s+/gu, " ");
    if (!normalized) continue;
    const key = normalize(normalized);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(normalized);
  }
  return out;
}

function normalize(value: string): string {
  return value.trim().toLowerCase().replace(/\s+/gu, " ");
}

function stripDisposition(decision: RuleMemoryTriggerDecision): MemoryTriggerDecision {
  const { disposition: _disposition, ...rest } = decision;
  return rest;
}

function buildTriggerUserPrompt(input: MemoryTriggerInput, rule: RuleMemoryTriggerDecision): string {
  return JSON.stringify(
    {
      session_id: input.sessionId,
      recent_user_turns: input.userSegments.slice(0, 12),
      recent_assistant_turns: (input.assistantSegments ?? []).slice(0, 4),
      current_memory_state_preview: (input.currentPreferenceStates ?? []).slice(0, 8).map((state) => ({
        dimension: state.dimension,
        value: state.value,
        condition: state.condition,
      })),
      rule_gate: {
        disposition: rule.disposition,
        lanes: rule.lanes,
        strength: rule.strength,
        reason: rule.reason,
      },
    },
    null,
    2,
  );
}

function validateModelTriggerOutput(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const record = value as Record<string, unknown>;
  if (typeof record.should_extract !== "boolean") return false;
  if (!Array.isArray(record.lanes)) return false;
  if (!record.lanes.every((lane) => typeof lane === "string" && MEMORY_LANES.has(lane as MemoryTriggerLane))) return false;
  if (!["none", "weak", "medium", "strong"].includes(String(record.strength))) return false;
  if (typeof record.reason !== "string") return false;
  if (!Array.isArray(record.source_spans)) return false;
  if (!record.source_spans.every((span) => typeof span === "string")) return false;
  return true;
}

function modelOutputToDecision(value: ModelTriggerOutput): MemoryTriggerDecision {
  const lanes = dedupeLanes(value.lanes);
  const sensitiveOnly = lanes.length === 1 && lanes[0] === "sensitive";
  const shouldExtract = sensitiveOnly ? false : value.should_extract;
  return {
    shouldExtract,
    lanes,
    strength: shouldExtract ? value.strength : "none",
    action: sensitiveOnly ? "reject_sensitive" : shouldExtract ? "extract" : "skip",
    reason: sanitizeReason(value.reason),
    sourceSpans: value.source_spans.map((span) => span.trim()).filter(Boolean).slice(0, 4),
    gate: "model",
  };
}

function dedupeLanes(lanes: MemoryTriggerLane[]): MemoryTriggerLane[] {
  const out: MemoryTriggerLane[] = [];
  const seen = new Set<MemoryTriggerLane>();
  for (const lane of lanes) {
    if (!MEMORY_LANES.has(lane) || seen.has(lane)) continue;
    seen.add(lane);
    out.push(lane);
  }
  return out;
}

function sanitizeReason(value: string): string {
  const normalized = value.trim().replace(/\s+/gu, " ");
  if (!normalized) return "model_memory_trigger_decision";
  return normalized.slice(0, 180);
}
