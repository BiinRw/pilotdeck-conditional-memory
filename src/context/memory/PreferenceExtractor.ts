import type { ModelRuntime } from "../../model/ModelRuntime.js";
import type { CanonicalModelRequest, CanonicalOutputSchema } from "../../model/protocol/canonical.js";
import { extractStructuredOutput } from "../../model/structuredOutput/extractStructuredOutput.js";
import type {
  PreferenceDimension,
  PreferenceEvidenceRecord,
  PreferenceState,
  RoutedInformationType,
  RoutedMemoryTarget,
} from "./SelectiveMemoryStore.js";

export type PreferenceExtractorModelRef = {
  provider: string;
  model: string;
};

export type PreferenceExtractorInput = {
  sessionId: string;
  recentUserTurns: string[];
  recentAssistantTurns: string[];
  currentPreferenceStates: PreferenceState[];
};

type ExtractedEvidence = {
  dimension: PreferenceDimension;
  canonical_value: string;
  should_promote_to_state: boolean;
  update_type: "new" | "reinforce" | "replace" | "negate";
  target_previous_value?: string | null;
  promote_reason:
    | "stable_preference"
    | "conditional_preference"
    | "one_off_task_instruction"
    | "self_fact"
    | "not_a_preference";
  condition?: string | null;
  signal_type: "explicit" | "implicit";
  persistence_guess: "stable" | "conditional" | "ephemeral";
  confidence: number;
  evidence_text: string;
};

type ExtractorOutput = {
  evidences: ExtractedEvidence[];
};

const EXTRACTOR_OUTPUT_SCHEMA: CanonicalOutputSchema = {
  name: "preference_extractor_output",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["evidences"],
    properties: {
      evidences: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: [
            "dimension",
            "canonical_value",
            "should_promote_to_state",
            "update_type",
            "target_previous_value",
            "promote_reason",
            "condition",
            "signal_type",
            "persistence_guess",
            "confidence",
            "evidence_text",
          ],
          properties: {
            dimension: {
              type: "string",
              enum: [
                "wording_preference",
                "interaction_preference",
                "language_preference",
                "format_preference",
                "response_style",
                "identity",
                "relationship",
                "interest",
                "habit",
                "need",
                "opinion",
                "curiosity",
                "task_topic",
              ],
            },
            canonical_value: { type: "string" },
            should_promote_to_state: { type: "boolean" },
            update_type: {
              type: "string",
              enum: ["new", "reinforce", "replace", "negate"],
            },
            target_previous_value: { type: ["string", "null"] },
            promote_reason: {
              type: "string",
              enum: [
                "stable_preference",
                "conditional_preference",
                "one_off_task_instruction",
                "self_fact",
                "not_a_preference",
              ],
            },
            condition: { type: ["string", "null"] },
            signal_type: { type: "string", enum: ["explicit", "implicit"] },
            persistence_guess: { type: "string", enum: ["stable", "conditional", "ephemeral"] },
            confidence: { type: "number" },
            evidence_text: { type: "string" },
          },
        },
      },
    },
  },
};

const EXTRACTOR_SYSTEM_PROMPT = [
  "You are a durable user-memory evidence extractor.",
  "Extract only USER memory signals from recent dialogue turns.",
  "Do not extract assistant preferences.",
  "Do not copy long raw sentences as canonical_value. Rewrite them into a short reusable preference, relationship, interest, need, opinion, curiosity, habit, or self-fact statement.",
  "For each candidate, decide whether it should be promoted into persistent user memory state.",
  "Also decide whether the user is introducing a new memory, reinforcing an existing one, replacing an older memory, or negating an older memory.",
  "Use update_type=new for a fresh preference, reinforce for repeated confirmation of the same preference, replace when the user is correcting or changing an earlier preference, and negate when the user is explicitly rejecting a prior preference without clearly replacing it.",
  "If update_type is replace or negate, provide target_previous_value as a short description of the old preference being corrected or negated. Otherwise use null.",
  "Use should_promote_to_state=false for one-off task instructions, generic requests, quoted content, essay text, lyrics, project descriptions, or anything that is not reusable user memory.",
  "Very important: do NOT promote technical design requirements, product requirements, draft rhetoric, presentation content style, essay themes, or project-specific constraints as persistent memory unless the user is explicitly stating a reusable long-term user fact or preference.",
  "For response_style, only promote if the user is explicitly describing how they want assistant answers or revisions delivered (for example concise first, bullet points, key points first, detailed only on request).",
  "If the text is about how a story, report, presentation, OS, AI system, or project itself should be written or designed, usually mark should_promote_to_state=false.",
  "task_topic should almost always remain non-persistent. Only promote task_topic if the same ongoing project/topic is clearly recurring and useful as session-level state; otherwise set should_promote_to_state=false.",
  "Use promote_reason=stable_preference or conditional_preference for reusable preferences.",
  "Use promote_reason=self_fact for stable self facts such as residence, nationality, role, occupation, background, relationships, recurring interests, recurring needs, opinions, or curiosity.",
  "Use promote_reason=one_off_task_instruction for temporary task instructions and ephemeral writing requirements.",
  "Strong cues for replace/negate include phrases like: not really, no longer, instead, rather than, from now on, don't, stop, 不是, 不再, 不用, 而不是, 以后, 优先, 只.",
  "If uncertain, prefer should_promote_to_state=false.",
  "Allowed dimensions: wording_preference, interaction_preference, language_preference, format_preference, response_style, identity, relationship, interest, habit, need, opinion, curiosity, task_topic.",
  "Use condition as one short reusable English phrase in lower_snake_case.",
  "Good examples: english_writing, chinese_analysis, technical_explanation, email_editing, story_outline, academic_writing.",
  "For preference dimensions, canonical_value should usually start with: Prefers ... or No longer prefers ...",
  "For identity, canonical_value should be a short self fact, not a request or question.",
  "Every evidence item must be atomic: one condition, one preference point, one value.",
  "Do not join multiple preferences with semicolons, commas, 'and', or 'or'. Split them into separate evidences instead.",
  "condition should stay minimal and reusable; avoid copying long situation details or whole sentences.",
  "value must be short. Keep only the new durable preference itself. Drop surrounding explanation, contrastive framing, and background rationale.",
  "Return valid JSON only.",
].join("\n");

export class PreferenceExtractor {
  constructor(
    private readonly options: {
      runtime: ModelRuntime;
      model: PreferenceExtractorModelRef;
      timeoutMs?: number;
      onDebug?: (event: Record<string, unknown>) => void;
    },
  ) {}

  async extract(input: PreferenceExtractorInput): Promise<ExtractorOutput> {
    const request: CanonicalModelRequest = {
      provider: this.options.model.provider,
      model: this.options.model.model,
      systemPrompt: EXTRACTOR_SYSTEM_PROMPT,
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: buildExtractorUserPrompt(input) }],
        },
      ],
      maxOutputTokens: 1200,
      temperature: 0,
      thinking: { enabled: false },
      stream: false,
      outputSchema: EXTRACTOR_OUTPUT_SCHEMA,
    };

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), this.options.timeoutMs ?? 20_000);
      try {
        const response = await this.options.runtime.complete(request, { signal: controller.signal });
        this.options.onDebug?.({
          stage: "response",
          provider: this.options.model.provider,
          model: this.options.model.model,
          responsePreview: JSON.stringify(response).slice(0, 2000),
        });
        const parsed = extractStructuredOutput(response, { validate: validateExtractorOutput });
        if (!parsed.ok) {
          this.options.onDebug?.({
            stage: "parse_failed",
            provider: this.options.model.provider,
            model: this.options.model.model,
            error: parsed.reason,
          });
          return { evidences: [] };
        }
        const parsedValue = parsed.value as ExtractorOutput;
        this.options.onDebug?.({
          stage: "parsed_ok",
          provider: this.options.model.provider,
          model: this.options.model.model,
          evidenceCount: parsedValue.evidences.length,
        });
        return sanitizeExtractorOutput(parsedValue);
      } finally {
        clearTimeout(timeout);
      }
    } catch (error) {
      this.options.onDebug?.({
        stage: "request_failed",
        provider: this.options.model.provider,
        model: this.options.model.model,
        error: error instanceof Error ? error.message : String(error),
      });
      return { evidences: [] };
    }
  }
}

export function toEvidenceRecords(input: {
  sessionId: string;
  createdAt: string;
  evidences: ExtractorOutput["evidences"];
  createEvidence: (input: Omit<PreferenceEvidenceRecord, "evidenceId">) => PreferenceEvidenceRecord;
}): PreferenceEvidenceRecord[] {
  return input.evidences
    .map((evidence) => {
      const route = mapDimensionToRoute(evidence.dimension);
      if (!route) return undefined;
      const canonicalValue = sanitizeCanonicalValue(evidence.dimension, evidence.canonical_value);
      const evidenceText = evidence.evidence_text.trim();
      if (!canonicalValue || !evidenceText) return undefined;
      if (!evidence.should_promote_to_state) return undefined;
      if (evidence.dimension === "task_topic") return undefined;
      if (!passesStateAdmission(evidence.dimension, canonicalValue, evidenceText, evidence.promote_reason)) {
        return undefined;
      }
      return input.createEvidence({
        sessionId: input.sessionId,
        sourceRole: "user",
        signalType: evidence.signal_type,
        informationType: route.informationType,
        memoryTarget: route.memoryTarget,
        condition: sanitizeOptionalText(evidence.condition ?? undefined) ?? "",
        preference: {
          dimension: evidence.dimension,
          value: canonicalValue,
        },
        confidence: Math.max(0, Math.min(1, evidence.confidence)),
        persistenceGuess: evidence.persistence_guess,
        updateType: evidence.update_type,
        targetPreviousValue: sanitizeOptionalText(evidence.target_previous_value ?? undefined),
        evidenceText,
        createdAt: input.createdAt,
      });
    })
    .filter((value): value is PreferenceEvidenceRecord => Boolean(value));
}

function mapDimensionToRoute(
  dimension: PreferenceDimension,
): { informationType: RoutedInformationType; memoryTarget: RoutedMemoryTarget } | undefined {
  switch (dimension) {
    case "identity":
      return { informationType: "identity", memoryTarget: "profile" };
    case "relationship":
      return { informationType: "relationship", memoryTarget: "profile" };
    case "interest":
    case "habit":
    case "need":
    case "opinion":
    case "curiosity":
      return { informationType: dimension, memoryTarget: "profile" };
    case "task_topic":
      return { informationType: "task_topic", memoryTarget: "task_memory" };
    case "wording_preference":
    case "interaction_preference":
    case "language_preference":
    case "format_preference":
    case "response_style":
      return { informationType: "stable_preference", memoryTarget: "profile" };
    default:
      return undefined;
  }
}

function buildExtractorUserPrompt(input: PreferenceExtractorInput): string {
  const currentStates = input.currentPreferenceStates.slice(0, 8).map((state) => ({
    dimension: state.dimension,
    value: state.value,
    condition: state.condition,
  }));

  return JSON.stringify(
    {
      session_id: input.sessionId,
      recent_user_turns: input.recentUserTurns.slice(0, 12),
      recent_assistant_turns: input.recentAssistantTurns.slice(0, 6),
      current_preference_states: currentStates,
    },
    null,
    2,
  );
}

function validateExtractorOutput(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const entries = (value as { evidences?: unknown }).evidences;
  if (!Array.isArray(entries)) return false;
  for (const item of entries) {
    if (!item || typeof item !== "object") return false;
    const record = item as Record<string, unknown>;
    if (typeof record.dimension !== "string") return false;
    if (typeof record.canonical_value !== "string") return false;
    if (typeof record.should_promote_to_state !== "boolean") return false;
    if (typeof record.update_type !== "string") return false;
    if (typeof record.promote_reason !== "string") return false;
    if (typeof record.signal_type !== "string") return false;
    if (typeof record.persistence_guess !== "string") return false;
    if (typeof record.confidence !== "number") return false;
    if (typeof record.evidence_text !== "string") return false;
    if (
      typeof record.target_previous_value !== "string" &&
      record.target_previous_value !== null
    ) return false;
  }
  return true;
}

function sanitizeExtractorOutput(value: unknown): ExtractorOutput {
  if (!validateExtractorOutput(value)) return { evidences: [] };
  const records = (value as { evidences: ExtractorOutput["evidences"] }).evidences
    .map((item) => ({
      ...item,
      canonical_value: sanitizeCanonicalValue(item.dimension, item.canonical_value),
      target_previous_value: item.target_previous_value?.trim() || null,
      evidence_text: item.evidence_text.trim(),
      confidence: Math.max(0, Math.min(1, item.confidence)),
    }))
    .filter((item) => item.canonical_value.length > 0 && item.evidence_text.length > 0);
  return { evidences: records };
}

function sanitizeCanonicalValue(_dimension: PreferenceDimension, value: string): string {
  const normalized = value.trim().replace(/\s+/gu, " ");
  if (!normalized) return "";
  if (normalized.length > 160) return "";
  return normalized;
}

function sanitizeOptionalText(value: string | undefined): string | undefined {
  const normalized = value?.trim().replace(/\s+/gu, " ");
  return normalized ? normalized : undefined;
}

function passesStateAdmission(
  dimension: PreferenceDimension,
  canonicalValue: string,
  evidenceText: string,
  promoteReason: ExtractedEvidence["promote_reason"],
): boolean {
  const value = canonicalValue.trim();
  const lower = value.toLowerCase();
  const source = evidenceText.trim().toLowerCase();

  if (value.length > 140) return false;
  if (promoteReason === "one_off_task_instruction" || promoteReason === "not_a_preference") {
    return false;
  }

  if (dimension === "identity") {
    if (promoteReason !== "self_fact") return false;
    if (/^prefers?\s/iu.test(value)) return false;
    if (/[?？]/u.test(value)) return false;
    if (/\b(i want|i need|please|help me|can you|should i)\b/u.test(source)) return false;
    return true;
  }

  if (dimension === "relationship") {
    if (/[?？]/u.test(value)) return false;
    if (/\b(i want|i need|please|help me|can you|should i)\b/u.test(source)) return false;
    return /\b(friend|family|cousin|mother|father|sister|brother|spouse|wife|husband|partner|colleague|classmate)\b/u.test(lower) ||
      /\b(is|are|my|his|her)\b/u.test(lower);
  }

  if (
    dimension === "interest" ||
    dimension === "habit" ||
    dimension === "need" ||
    dimension === "opinion" ||
    dimension === "curiosity"
  ) {
    if (/[?？]/u.test(value)) return false;
    if (/\b(please|help me|can you|write|draft|summarize|translate this)\b/u.test(source)) return false;
    return true;
  }

  if (!/^prefers\s|^no longer prefers\s/iu.test(value)) {
    return false;
  }

  const topicNoise =
    /\b(os|operating system|ai model|linux|ubuntu|vm isolation|script language|product requirement|system requirement)\b/u.test(lower) ||
    /\b(presentation|story|report|essay|paragraph|article|paper)\b/u.test(source) && /\b(write|draft|continue|adapt|paraphrase|format)\b/u.test(source);

  if (topicNoise) return false;

  switch (dimension) {
    case "response_style":
      if (
        !/\b(concise|brief|short|detailed|formal|natural|simple english|plain english|key points first|details on request|bullet)\b/u.test(lower)
      ) {
        return false;
      }
      if (/\b(topic|content creation|presentation content|storyline|plot|audience engagement)\b/u.test(lower)) {
        return false;
      }
      return true;
    case "interaction_preference":
      if (
        !/\b(confirm|confirmation|direct|without analysis|translation|default behavior|reply in|respond in|grammar check|proofread)\b/u.test(lower)
      ) {
        return false;
      }
      if (/\b(os|system|ai chat|model)\b/u.test(lower)) return false;
      return true;
    case "language_preference":
      return /\b(english|chinese|spanish|arabic|french|russian|译)\b/u.test(lower);
    case "format_preference":
      if (!/\b(table|excel|csv|bullet|numbered|template|format|heading|headings|report)\b/u.test(lower)) {
        return false;
      }
      return true;
    case "wording_preference":
      return /\bphrase\b/u.test(lower) || /["'“”‘’]/u.test(value);
    default:
      return true;
  }
}
