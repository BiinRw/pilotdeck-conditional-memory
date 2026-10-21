import { randomUUID } from "node:crypto";
import { jsonrepair } from "jsonrepair";
import type { ModelRuntime } from "../../../model/ModelRuntime.js";
import { extractStructuredOutput } from "../../../model/structuredOutput/extractStructuredOutput.js";
import type { CanonicalModelRequest, CanonicalOutputSchema } from "../../../model/protocol/canonical.js";
import { conditionSignature } from "./conditionSignature.js";
import { conditionFromMaybeObject, normalizeEvent } from "./ConditionalMemoryStore.js";
import type {
  ConditionalMemoryOperationHint,
  ConditionalMemoryPolarity,
  ConditionalMemoryScope,
  ConditionalMemoryState,
  MemoryCondition,
  MemoryEvent,
} from "./types.js";

export type MemoryEventExtractorModelRef = {
  provider: string;
  model: string;
};

export type MemoryEventExtractorInput = {
  sessionId: string;
  recentUserTurns: string[];
  recentAssistantTurns: string[];
  currentStates: ConditionalMemoryState[];
  createdAt: string;
};

type ExtractedMemoryEvent = {
  condition: ExtractedMemoryCondition;
  axis: string;
  value: string;
  polarity: ConditionalMemoryPolarity;
  scope: ConditionalMemoryScope;
  operation_hint: ConditionalMemoryOperationHint;
  evidence: string;
  confidence: number;
};

type ExtractorOutput = {
  events: ExtractedMemoryEvent[];
};

type ExtractedMemoryCondition = Omit<MemoryCondition, "custom"> & {
  custom_key: string | null;
  custom_value: string | null;
  custom?: Record<string, unknown>;
};

const MEMORY_EVENT_SYSTEM_PROMPT = [
  "You extract conditional user-memory events.",
  "The memory model is p | c: under condition c, user information p is useful later.",
  "Only extract events grounded in the user's own turns.",
  "Do not decide final memory state. The program will run a state machine.",
  "",
  "Extract durable or conditionally reusable user facts, preferences, constraints, needs, interests, relationships, habits, plans, and feedback.",
  "Do not extract ordinary questions, one-off task parameters, quoted content, role-play facts, assignment case facts, or assistant behavior unless the user is stating a reusable preference about assistant behavior.",
  "If a signal is useful only in the current session/task, use scope=session or task_local, not long_term.",
  "",
  "condition should be compact and reusable. Use null for unknown slots. If one extra condition slot is needed, use custom_key and custom_value; otherwise set both to null.",
  "axis is the controlled variable under that condition, such as response_style, language, format, topic_interest, occupation, location, relationship, constraint, project_goal.",
  "value is the memory p. Keep it atomic and short. Do not join multiple memories with and/or/semicolons.",
  "operation_hint is only a hint: replace/negate when the user explicitly corrects old memory, reinforce when they repeat an existing state, exception for temporary exceptions, ignore for weak or unsafe candidates.",
  "Return ONLY a JSON object with key events.",
  "Each event must contain: condition, axis, value, polarity, scope, operation_hint, evidence, confidence.",
  "condition must contain: domain, task, object, audience, language, channel, custom_key, custom_value.",
].join("\n");

const MEMORY_EVENT_OUTPUT_SCHEMA: CanonicalOutputSchema = {
  name: "conditional_memory_events",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["events"],
    properties: {
      events: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: ["condition", "axis", "value", "polarity", "scope", "operation_hint", "evidence", "confidence"],
          properties: {
            condition: {
              type: "object",
              additionalProperties: false,
              required: ["domain", "task", "object", "audience", "language", "channel", "custom_key", "custom_value"],
              properties: {
                domain: { type: ["string", "null"] },
                task: { type: ["string", "null"] },
                object: { type: ["string", "null"] },
                audience: { type: ["string", "null"] },
                language: { type: ["string", "null"] },
                channel: { type: ["string", "null"] },
                custom_key: { type: ["string", "null"] },
                custom_value: { type: ["string", "null"] },
              },
            },
            axis: { type: "string" },
            value: { type: "string" },
            polarity: { type: "string", enum: ["prefer", "disprefer", "fact", "need", "interest", "constraint"] },
            scope: { type: "string", enum: ["long_term", "session", "task_local"] },
            operation_hint: {
              type: "string",
              enum: ["create_or_update", "reinforce", "replace", "negate", "exception", "ignore"],
            },
            evidence: { type: "string" },
            confidence: { type: "number" },
          },
        },
      },
    },
  },
};

export class MemoryEventExtractor {
  constructor(
    private readonly options: {
      runtime: ModelRuntime;
      model: MemoryEventExtractorModelRef;
      timeoutMs?: number;
      onDebug?: (event: Record<string, unknown>) => void;
    },
  ) {}

  async extract(input: MemoryEventExtractorInput): Promise<MemoryEvent[]> {
    if (input.recentUserTurns.length === 0) return [];
    const request: CanonicalModelRequest = {
      provider: this.options.model.provider,
      model: this.options.model.model,
      systemPrompt: MEMORY_EVENT_SYSTEM_PROMPT,
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: buildExtractorPrompt(input) }],
        },
      ],
      maxOutputTokens: 1800,
      thinking: { enabled: false },
      stream: false,
      outputSchema: MEMORY_EVENT_OUTPUT_SCHEMA,
    };

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), this.options.timeoutMs ?? 20_000);
      try {
        const response = await this.options.runtime.complete(request, { signal: controller.signal });
        const structured = extractStructuredOutput(response);
        const parsed = structured.ok
          ? coerceExtractorOutput(structured.value)
          : parseExtractorOutput(response.content
          .map((block) => block.type === "text" ? block.text : "")
          .join("")
          .trim());
        if (!parsed) {
          this.options.onDebug?.({
            stage: "conditional_memory_extract_parse_failed",
            error: structured.ok ? "invalid_structured_payload" : structured.reason,
          });
          return [];
        }
        return sanitizeExtractorOutput(parsed, input);
      } finally {
        clearTimeout(timeout);
      }
    } catch (error) {
      this.options.onDebug?.({
        stage: "conditional_memory_extract_failed",
        error: error instanceof Error ? error.message : String(error),
      });
      return [];
    }
  }
}

function buildExtractorPrompt(input: MemoryEventExtractorInput): string {
  return [
    `session_id: ${input.sessionId}`,
    "",
    "Current conditional memory states:",
    JSON.stringify(input.currentStates.slice(0, 12).map(renderStateForPrompt), null, 2),
    "",
    "Recent user turns:",
    JSON.stringify(input.recentUserTurns.slice(-8), null, 2),
    "",
    "Recent assistant turns for context only:",
    JSON.stringify(input.recentAssistantTurns.slice(-4), null, 2),
    "",
    "Output JSON shape:",
    JSON.stringify({
      events: [{
        condition: {
          domain: null,
          task: null,
          object: null,
          audience: null,
          language: null,
          channel: null,
          custom_key: null,
          custom_value: null,
        },
        axis: "response_style",
        value: "prefers concise answers",
        polarity: "prefer",
        scope: "long_term",
        operation_hint: "create_or_update",
        evidence: "user's exact supporting words",
        confidence: 0.8,
      }],
    }, null, 2),
    "",
    'If there are no valid memory events, return exactly: {"events":[]}',
  ].join("\n");
}

function renderStateForPrompt(state: ConditionalMemoryState): Record<string, unknown> {
  return {
    condition: state.condition,
    axis: state.axis,
    value: state.value,
    polarity: state.polarity,
    scope: state.scope,
    status: state.status,
  };
}

function validateExtractorOutput(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const events = (value as { events?: unknown }).events;
  if (!Array.isArray(events)) return false;
  return events.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const row = item as Record<string, unknown>;
    return typeof row.condition === "object" &&
      typeof row.axis === "string" &&
      typeof row.value === "string" &&
      typeof row.polarity === "string" &&
      typeof row.scope === "string" &&
      typeof row.operation_hint === "string" &&
      typeof row.evidence === "string" &&
      typeof row.confidence === "number";
  });
}

function parseExtractorOutput(text: string): ExtractorOutput | null {
  if (!text) return null;
  const candidates = [text];
  const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/iu);
  if (fenced?.[1]) candidates.push(fenced[1]);
  const objectMatch = text.match(/\{[\s\S]*\}/u);
  if (objectMatch?.[0]) candidates.push(objectMatch[0]);
  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate) as unknown;
      const coerced = coerceExtractorOutput(parsed);
      if (coerced) return coerced;
    } catch {
      try {
        const repaired = JSON.parse(jsonrepair(candidate)) as unknown;
        const coerced = coerceExtractorOutput(repaired);
        if (coerced) return coerced;
      } catch {
        // Try the next candidate.
      }
    }
  }
  return null;
}

function coerceExtractorOutput(value: unknown): ExtractorOutput | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const rawEvents = (value as { events?: unknown }).events;
  if (!Array.isArray(rawEvents)) return null;
  const events: ExtractedMemoryEvent[] = [];
  for (const item of rawEvents) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const row = item as Record<string, unknown>;
    const eventValue = firstString(row.value, row.preference, row.fact, row.memory, row.content);
    const axis = firstString(row.axis, row.dimension, row.attribute, row.field, "general");
    const evidence = firstString(row.evidence, row.evidence_text, row.source_span, row.source, eventValue);
    if (!eventValue || !axis || !evidence) continue;
    const condition = row.condition && typeof row.condition === "object" && !Array.isArray(row.condition)
      ? row.condition as ExtractedMemoryCondition
      : {} as ExtractedMemoryCondition;
    events.push({
      condition,
      axis,
      value: eventValue,
      polarity: firstString(row.polarity, row.kind, "fact") as ConditionalMemoryPolarity,
      scope: firstString(row.scope, row.time_scope, "session") as ConditionalMemoryScope,
      operation_hint: firstString(row.operation_hint, row.operation, "create_or_update") as ConditionalMemoryOperationHint,
      evidence,
      confidence: numberFromUnknown(row.confidence, 0.72),
    });
  }
  return { events };
}

function sanitizeExtractorOutput(value: ExtractorOutput, input: MemoryEventExtractorInput): MemoryEvent[] {
  const events: MemoryEvent[] = [];
  for (const raw of value.events) {
    const condition = conditionFromExtracted(raw.condition);
    const axis = raw.axis.trim();
    const eventValue = raw.value.trim();
    const evidence = raw.evidence.trim();
    if (!axis || !eventValue || !evidence) continue;
    const event: MemoryEvent = normalizeEvent({
      eventId: randomUUID(),
      sessionId: input.sessionId,
      sourceRole: "user",
      condition,
      conditionSignature: conditionSignature(condition),
      axis,
      value: eventValue,
      polarity: enumValue(raw.polarity, ["prefer", "disprefer", "fact", "need", "interest", "constraint"], "fact"),
      scope: enumValue(raw.scope, ["long_term", "session", "task_local"], "session"),
      operationHint: enumValue(
        raw.operation_hint,
        ["create_or_update", "reinforce", "replace", "negate", "exception", "ignore"],
        "create_or_update",
      ),
      evidence,
      confidence: clamp01(Number(raw.confidence)),
      createdAt: input.createdAt,
    });
    events.push(event);
  }
  return events.slice(0, 12);
}

function conditionFromExtracted(raw: ExtractedMemoryCondition): MemoryCondition {
  const customKey = typeof raw.custom_key === "string" ? raw.custom_key.trim() : "";
  const customValue = typeof raw.custom_value === "string" ? raw.custom_value.trim() : "";
  return conditionFromMaybeObject({
    domain: raw.domain,
    task: raw.task,
    object: raw.object,
    audience: raw.audience,
    language: raw.language,
    channel: raw.channel,
    custom: customKey && customValue
      ? { [customKey]: customValue }
      : raw.custom && typeof raw.custom === "object" && !Array.isArray(raw.custom)
        ? raw.custom
        : {},
  });
}

function enumValue<T extends string>(value: unknown, allowed: readonly T[], fallback: T): T {
  const normalized = typeof value === "string" ? value.trim().toLowerCase() : "";
  return allowed.includes(normalized as T) ? normalized as T : fallback;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

function firstString(...values: unknown[]): string {
  for (const value of values) {
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return "";
}

function numberFromUnknown(value: unknown, fallback: number): number {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}
