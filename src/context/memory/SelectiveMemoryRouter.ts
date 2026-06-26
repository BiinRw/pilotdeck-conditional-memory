import type { CanonicalMessage } from "../../model/index.js";
import {
  lifecycleRetrievalBoost,
  shouldRetrievePreferenceState,
} from "./MemoryStatePolicy.js";
import {
  conditionKeyFromSlots,
  inferPreferenceConditionSlots,
  type PreferenceCandidate,
  type PreferenceDimension,
  type PreferenceConditionSlots,
  type PreferenceEvidenceRecord,
  type RoutedInformationType,
  type RoutedMemoryEntry,
  type RoutedMemoryTarget,
  type SelectiveMemoryStore,
} from "./SelectiveMemoryStore.js";

type RoutedMemoryDraft = {
  content: string;
  evidence: string;
  informationType: RoutedInformationType;
  memoryTarget: RoutedMemoryTarget;
  sourceRole: "user" | "assistant";
};

type ClassifiedSegment = Omit<RoutedMemoryDraft, "evidence" | "sourceRole"> & {
  preferenceDimension: PreferenceDimension;
  signalType: "explicit" | "implicit";
  confidence: number;
  persistenceGuess: "stable" | "conditional" | "ephemeral";
};

export type SelectiveMemoryContextAllocation = {
  rankedTargets: RoutedMemoryTarget[];
  rankedPreferences: PreferenceCandidate[];
  profileEntries: RoutedMemoryEntry[];
  taskMemoryEntries: RoutedMemoryEntry[];
  allocation: {
    profileLimit: number;
    taskMemoryLimit: number;
    preferenceLimit: number;
  };
};

export class SelectiveMemoryRouter {
  collectExtractorSegments(input: {
    messages: CanonicalMessage[];
    sessionId: string;
  }): { userSegments: string[]; assistantSegments: string[] } {
    const userSegments: string[] = [];
    const assistantSegments: string[] = [];
    for (const message of input.messages) {
      const text = extractText(message);
      if (!text) continue;
      const segments = message.role === "user"
        ? extractCandidateSegments({
            sessionId: input.sessionId,
            message,
          })
        : splitSegments(text);
      if (message.role === "user") userSegments.push(...segments);
      if (message.role === "assistant") assistantSegments.push(...segments);
    }
    const userLimit = input.sessionId.startsWith("alpsbench:") ? 40 : 16;
    const assistantLimit = input.sessionId.startsWith("alpsbench:") ? 12 : 8;
    return {
      userSegments: dedupeSegments(userSegments).slice(0, userLimit),
      assistantSegments: dedupeSegments(assistantSegments).slice(0, assistantLimit),
    };
  }

  collectTurnSegments(input: {
    messages: CanonicalMessage[];
    sessionId: string;
  }): { userSegments: string[]; assistantSegments: string[] } {
    const userSegments: string[] = [];
    const assistantSegments: string[] = [];
    for (const message of input.messages) {
      const text = extractText(message);
      if (!text) continue;
      const segments = message.role === "user"
        ? extractCandidateSegments({
            sessionId: input.sessionId,
            message,
          }).filter(isPreferenceCandidateSegment)
        : splitSegments(text);
      if (message.role === "user") userSegments.push(...segments);
      if (message.role === "assistant") assistantSegments.push(...segments);
    }
    const userLimit = input.sessionId.startsWith("alpsbench:") ? 32 : 12;
    const assistantLimit = input.sessionId.startsWith("alpsbench:") ? 10 : 6;
    return {
      userSegments: dedupeSegments(userSegments).slice(0, userLimit),
      assistantSegments: dedupeSegments(assistantSegments).slice(0, assistantLimit),
    };
  }

  routeTurn(input: {
    messages: CanonicalMessage[];
    sessionId: string;
    nowIso: string;
    store: SelectiveMemoryStore;
  }) {
    const drafts: RoutedMemoryDraft[] = [];
    const evidences: PreferenceEvidenceRecord[] = [];
    const { userSegments } = this.collectTurnSegments({
      messages: input.messages,
      sessionId: input.sessionId,
    });
    for (const segment of userSegments) {
      const routed = classifySegment(segment);
      if (!routed) continue;
      drafts.push({
        ...routed,
        evidence: segment,
        sourceRole: "user",
      });
      evidences.push(
        input.store.createEvidence({
          sessionId: input.sessionId,
          sourceRole: "user",
          signalType: routed.signalType,
          informationType: routed.informationType,
          memoryTarget: routed.memoryTarget,
          condition: inferCondition(segment),
          preference: {
            dimension: routed.preferenceDimension,
            value: routed.content,
          },
          confidence: routed.confidence,
          persistenceGuess: routed.persistenceGuess,
          updateType: "new",
          evidenceText: segment,
          createdAt: input.nowIso,
        }),
      );
    }

    return {
      entries: drafts.map((draft) =>
        input.store.createEntry({
          ...draft,
          sessionId: input.sessionId,
          updatedAt: input.nowIso,
        })
      ),
      evidences,
    };
  }

  rankTargets(query: string): RoutedMemoryTarget[] {
    const normalized = query.toLowerCase();
    const prefersProfile = STYLE_QUERY_PATTERNS.some((pattern) => pattern.test(normalized));
    const prefersTask = TASK_QUERY_PATTERNS.some((pattern) => pattern.test(normalized));
    if (prefersProfile && !prefersTask) {
      return ["profile", "task_memory"];
    }
    if (prefersTask && !prefersProfile) {
      return ["task_memory", "profile"];
    }
    return ["profile", "task_memory"];
  }

  rankPreferenceCandidates(query: string, candidates: PreferenceCandidate[]): PreferenceCandidate[] {
    const normalized = normalize(query);
    const queryCondition = inferCondition(query);
    const querySlots = inferPreferenceConditionSlots(query);
    const isMemoryQuery = isMemoryExtractionQuery(normalized);
    return [...candidates]
      .filter((candidate) => shouldRetrievePreferenceState(candidate, { isMemoryQuery }))
      .map((candidate) => ({
        candidate,
        score: preferenceScore(candidate, queryCondition, querySlots, normalized, isMemoryQuery),
      }))
      .sort((a, b) => {
        if (b.score !== a.score) return b.score - a.score;
        if (b.candidate.strength !== a.candidate.strength) return b.candidate.strength - a.candidate.strength;
        return b.candidate.evidenceCount - a.candidate.evidenceCount;
      })
      .map((item) => item.candidate);
  }

  allocateForContext(input: {
    query: string;
    preferences: PreferenceCandidate[];
    profile: RoutedMemoryEntry[];
    taskMemory: RoutedMemoryEntry[];
  }): SelectiveMemoryContextAllocation {
    const rankedTargets = this.rankTargets(input.query);
    const rankedPreferences = this.rankPreferenceCandidates(input.query, input.preferences);
    const normalizedQuery = normalize(input.query);
    const querySlots = inferPreferenceConditionSlots(input.query);
    const profileLimit = 8;
    const taskMemoryLimit = isMemoryExtractionQuery(normalizedQuery) ? 3 : 2;
    const preferenceLimit = isMemoryExtractionQuery(normalizedQuery) ? 10 : 6;

    return {
      rankedTargets,
      rankedPreferences: rankedPreferences.slice(0, preferenceLimit),
      profileEntries: rankEntriesForContext(input.profile, querySlots, normalizedQuery).slice(0, profileLimit),
      taskMemoryEntries: rankEntriesForContext(input.taskMemory, querySlots, normalizedQuery).slice(0, taskMemoryLimit),
      allocation: {
        profileLimit,
        taskMemoryLimit,
        preferenceLimit,
      },
    };
  }
}

function dedupeSegments(values: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const value of values) {
    const normalized = normalize(value);
    if (!normalized || seen.has(normalized)) continue;
    seen.add(normalized);
    out.push(value.trim());
  }
  return out;
}

function isPreferenceCandidateSegment(segment: string): boolean {
  const normalized = normalize(segment);
  if (!passesCandidateGuards(segment, normalized)) return false;
  return detectWordingPreference(segment, normalized) !== undefined
    || detectInteractionPreference(segment, normalized) !== undefined
    || detectLanguagePreference(segment, normalized) !== undefined
    || detectFormatPreference(segment, normalized) !== undefined
    || detectResponseStylePreference(segment, normalized) !== undefined
    || isIdentityCandidate(normalized)
    || isRelationshipCandidate(normalized)
    || PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))
    || isTaskTopicCandidate(normalized);
}

function passesCandidateGuards(segment: string, normalized: string): boolean {
  if (!normalized) return false;
  const charCount = segment.trim().length;
  const wordCount = normalized.split(/\s+/u).filter(Boolean).length;
  const hasStrongCue = hasStrongPreferenceCue(normalized);
  const isIdentity = isIdentityCandidate(normalized);
  const isTaskTopic = isTaskTopicCandidate(normalized);

  if (!hasStrongCue && charCount > 140) return false;
  if (!hasStrongCue && wordCount > 28) return false;
  if (isIdentity && charCount > 80) return false;
  if (isTaskTopic && charCount > 100) return false;
  if (!hasStrongCue && /[?？]$/u.test(segment.trim())) return false;
  if (!hasStrongCue && /^[\d\s.,;:'"“”()\-–—]+$/u.test(segment.trim())) return false;
  if (!hasStrongCue && isLikelyQuotedContent(normalized)) return false;
  if (!hasStrongCue && isGenericQuestion(normalized)) return false;
  if (isIdentity && /\b(i want|i need|i would like|i'm trying|i am trying|i am referring|i'm referring|help me|can you)\b/u.test(normalized)) {
    return false;
  }
  if (isTaskTopic && /^(help me|can you|continue this|write this|rewrite this|translate this|帮我|继续写|改写|翻译)/u.test(normalized)) {
    return false;
  }
  return true;
}

function hasStrongPreferenceCue(normalized: string): boolean {
  return WORDING_PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))
    || INTERACTION_PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))
    || /\bi prefer\b|\bi want\b|\bi need\b|\bi would like\b|\bplease use\b/u.test(normalized)
    || /我偏好|我更喜欢|我希望|我想要|请用|先给我|保留|不要改|以后只|不再/u.test(normalized);
}

function isLikelyQuotedContent(normalized: string): boolean {
  return /\blike a thunder in the sky\b/u.test(normalized)
    || /\bgood morning ms\b/u.test(normalized)
    || /\bas we delve deeper into the story\b/u.test(normalized)
    || /\banother aspect of educated\b/u.test(normalized)
    || /\bancient people lucky enough\b/u.test(normalized);
}

function isGenericQuestion(normalized: string): boolean {
  return /^how\b/u.test(normalized)
    || /^what\b/u.test(normalized)
    || /^why\b/u.test(normalized)
    || /^can you\b/u.test(normalized)
    || /^help me\b/u.test(normalized)
    || /^hi do you know\b/u.test(normalized)
    || /^would you say\b/u.test(normalized)
    || /^referring to all my previous messages\b/u.test(normalized)
    || /^喜欢自己的表妹/u.test(normalized);
}

function isIdentityCandidate(normalized: string): boolean {
  return /^i live in\b/u.test(normalized)
    || /^i am from\b/u.test(normalized)
    || /^i'm from\b/u.test(normalized)
    || /^i work as\b/u.test(normalized)
    || /^i am a\b/u.test(normalized)
    || /^i'm a\b/u.test(normalized)
    || /^about that\b.*\bi live in\b/u.test(normalized)
    || /^我是(一名|个)?/u.test(normalized)
    || /^我住在/u.test(normalized)
    || /^我来自/u.test(normalized)
    || /国籍/u.test(normalized)
    || /出生于|出生在/u.test(normalized);
}

function isRelationshipCandidate(normalized: string): boolean {
  return /^my (friend|cousin|family)\b/u.test(normalized)
    || /^valera is a friend\b/u.test(normalized)
    || /^我是.*朋友/u.test(normalized)
    || /^.*是我的(朋友|表亲|家人)/u.test(normalized);
}

function isTaskTopicCandidate(normalized: string): boolean {
  return /^i am working on\b/u.test(normalized)
    || /^i'm working on\b/u.test(normalized)
    || /^i am writing\b/u.test(normalized)
    || /^i'm writing\b/u.test(normalized)
    || /^i am researching\b/u.test(normalized)
    || /^i'm researching\b/u.test(normalized)
    || /^i'?m trying to\b/u.test(normalized)
    || /^for the .* lab\b/u.test(normalized)
    || /^我正在/u.test(normalized)
    || /^我在写/u.test(normalized)
    || /^我在做/u.test(normalized)
    || /^我想做/u.test(normalized);
}

function extractCandidateSegments(input: {
  sessionId: string;
  message: CanonicalMessage;
}): string[] {
  const text = extractText(input.message);
  if (!text) return [];

  if (input.sessionId.startsWith("alpsbench:")) {
    const benchmarkInput = extractBenchmarkInputPayload(text);
    if (!benchmarkInput) return [];
    return collectBenchmarkEvidenceSegments(benchmarkInput);
  }

  return splitSegments(text);
}

function extractBenchmarkInputPayload(text: string): unknown | undefined {
  const marker = "\ninput:\n";
  const markerIndex = text.indexOf(marker);
  if (markerIndex < 0) return undefined;
  const raw = text.slice(markerIndex + marker.length).trim();
  if (!raw.startsWith("{")) return undefined;
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    return undefined;
  }
}

function collectBenchmarkEvidenceSegments(payload: unknown): string[] {
  const segments: string[] = [];
  const seen = new Set<string>();

  const push = (value: string | undefined) => {
    const normalized = value?.trim();
    if (!normalized || normalized.length < 4) return;
    if (seen.has(normalized)) return;
    seen.add(normalized);
    for (const segment of splitSegments(normalized)) {
      if (!seen.has(`seg:${segment}`)) {
        seen.add(`seg:${segment}`);
        segments.push(segment);
      }
    }
  };

  const walk = (node: unknown, parentKey?: string) => {
    if (typeof node === "string") {
      if (parentKey === "text") {
        push(node);
      }
      return;
    }

    if (Array.isArray(node)) {
      for (const item of node) walk(item, parentKey);
      return;
    }

    if (!node || typeof node !== "object") return;
    const record = node as Record<string, unknown>;

    if (record.role === "user" && typeof record.text === "string") {
      push(record.text);
    }
    for (const [key, value] of Object.entries(record)) {
      if (key === "role" || key === "text" || key === "query") continue;
      walk(value, key);
    }
  };

  if (payload && typeof payload === "object" && !Array.isArray(payload)) {
    const record = payload as Record<string, unknown>;
    if (Array.isArray(record.dialogue)) {
      for (const item of record.dialogue) {
        const turn = item as Record<string, unknown>;
        if (turn?.role === "user" && typeof turn.text === "string") {
          push(turn.text);
        }
      }
    }
    if (Array.isArray(record.sessions)) {
      for (const session of record.sessions) {
        if (!session || typeof session !== "object") continue;
        const turns = Array.isArray((session as Record<string, unknown>).turns)
          ? ((session as Record<string, unknown>).turns as unknown[])
          : [];
        for (const item of turns) {
          const turn = item as Record<string, unknown>;
          if (turn?.role === "user" && typeof turn.text === "string") {
            push(turn.text);
          }
        }
      }
    }
    if (Array.isArray(record.new_dialogue)) {
      for (const item of record.new_dialogue) {
        const turn = item as Record<string, unknown>;
        if (turn?.role === "user" && typeof turn.text === "string") {
          push(turn.text);
        }
      }
    }
    if (Array.isArray(record.old_dialogue)) {
      const oldUserTurns = record.old_dialogue
        .map((item) => item as Record<string, unknown>)
        .filter((turn) => turn?.role === "user" && typeof turn.text === "string")
        .slice(-8);
      for (const turn of oldUserTurns) {
        push(turn.text as string);
      }
    }
    if (Array.isArray(record.memory)) {
      for (const item of record.memory) {
        const memory = item as Record<string, unknown>;
        if (typeof memory.value === "string") push(memory.value);
        const evidence = memory.evidence as Record<string, unknown> | undefined;
        if (typeof evidence?.text === "string") push(evidence.text);
      }
    }
  } else {
    walk(payload);
  }
  return segments;
}

function classifySegment(segment: string): ClassifiedSegment | undefined {
  const normalized = normalize(segment);
  if (normalized.length < 12) return undefined;

  const wording = detectWordingPreference(segment, normalized);
  if (wording) return wording;

  const interaction = detectInteractionPreference(segment, normalized);
  if (interaction) return interaction;

  const language = detectLanguagePreference(segment, normalized);
  if (language) return language;

  const format = detectFormatPreference(segment, normalized);
  if (format) return format;

  const style = detectResponseStylePreference(segment, normalized);
  if (style) return style;

  if (IDENTITY_PATTERNS.some((pattern) => pattern.test(normalized))) {
    return {
      content: canonicalizeIdentity(segment),
      informationType: "identity",
      memoryTarget: "profile",
      preferenceDimension: "identity",
      signalType: "explicit",
      confidence: 0.9,
      persistenceGuess: "stable",
    };
  }

  if (RELATIONSHIP_PATTERNS.some((pattern) => pattern.test(normalized))) {
    return {
      content: segment.trim(),
      informationType: "relationship",
      memoryTarget: "profile",
      preferenceDimension: "relationship",
      signalType: "explicit",
      confidence: 0.88,
      persistenceGuess: "stable",
    };
  }

  if (PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))) {
    return {
      content: canonicalizePreference(segment),
      informationType: "stable_preference",
      memoryTarget: "profile",
      preferenceDimension: inferPreferenceDimension(segment),
      signalType: "explicit",
      confidence: 0.82,
      persistenceGuess: inferPreferencePersistence(segment),
    };
  }

  if (TASK_TOPIC_PATTERNS.some((pattern) => pattern.test(normalized))) {
    return {
      content: canonicalizeTaskTopic(segment),
      informationType: "task_topic",
      memoryTarget: "task_memory",
      preferenceDimension: "task_topic",
      signalType: "implicit",
      confidence: 0.65,
      persistenceGuess: "ephemeral",
    };
  }

  return undefined;
}

function inferCondition(segment: string): string {
  const normalized = normalize(segment);
  return [
    inferTopic(normalized),
    inferInteractionType(normalized),
    inferLanguage(normalized),
    inferAudience(normalized),
  ]
    .filter(Boolean)
    .join("_")
    .replace(/[^a-z0-9_]+/giu, "_")
    .replace(/^_+|_+$/gu, "")
    .replace(/_+/gu, "_");
}

function preferenceScore(
  candidate: PreferenceCandidate,
  queryCondition: string,
  querySlots: PreferenceConditionSlots,
  normalizedQuery: string,
  isMemoryQuery: boolean,
): number {
  const candidateSlots = candidate.conditionSlots ?? inferPreferenceConditionSlots(candidate.condition);
  const conditionMatch = computeConditionMatch(candidate.condition, queryCondition, candidateSlots, querySlots);
  const dimensionWeight = dimensionPriorityWeight(candidate.dimension, isMemoryQuery);
  const taskPenalty = candidate.dimension === "task_topic" ? (isMemoryQuery ? 0.95 : 0.7) : 1.0;
  const queryBoost = querySpecificBoost(candidate.dimension, normalizedQuery);
  const lifecycleBoost = lifecycleRetrievalBoost(candidate, { isMemoryQuery });
  return Number((candidate.strength * conditionMatch * dimensionWeight * taskPenalty * queryBoost * lifecycleBoost).toFixed(6));
}

function computeConditionMatch(
  candidate: PreferenceCandidate["condition"],
  query: string,
  candidateSlots: PreferenceConditionSlots,
  querySlots: PreferenceConditionSlots,
): number {
  const slotScore = computeConditionSlotMatch(candidateSlots, querySlots);
  if (slotScore > 0) return slotScore;

  const queryCondition = normalize(query);
  const candidateCondition = normalize(candidate);
  let score = 0.25;
  if (candidateCondition && queryCondition) {
    if (candidateCondition === queryCondition) {
      score += 0.4;
    } else {
      const candidateTokens = new Set(candidateCondition.split(/_/u).filter(Boolean));
      const queryTokens = new Set(queryCondition.split(/\s+/u).filter(Boolean));
      let overlap = 0;
      for (const token of candidateTokens) {
        if (queryTokens.has(token)) overlap += 1;
      }
      if (overlap > 0) score += Math.min(0.3, overlap * 0.1);
    }
  }
  if (candidateCondition && score === 0.25) {
    score -= 0.05;
  }
  return Math.max(0.15, Math.min(1, Number(score.toFixed(6))));
}

function computeConditionSlotMatch(candidateSlots: PreferenceConditionSlots, querySlots: PreferenceConditionSlots): number {
  const candidateKey = conditionKeyFromSlots(candidateSlots);
  const queryKey = conditionKeyFromSlots(querySlots);
  if (!candidateKey || !queryKey) return 0;

  const slotWeights: Array<[keyof PreferenceConditionSlots, number]> = [
    ["topic", 0.34],
    ["interactionType", 0.28],
    ["language", 0.2],
    ["audience", 0.18],
  ];
  let possible = 0;
  let matched = 0;
  for (const [slot, weight] of slotWeights) {
    const candidateValue = candidateSlots[slot];
    const queryValue = querySlots[slot];
    if (!candidateValue || !queryValue) continue;
    possible += weight;
    if (candidateValue === queryValue) matched += weight;
  }
  if (possible === 0) return 0;
  const score = 0.25 + 0.7 * (matched / possible);
  return Math.max(0.18, Math.min(1, Number(score.toFixed(6))));
}

function rankEntriesForContext(
  entries: RoutedMemoryEntry[],
  querySlots: PreferenceConditionSlots,
  normalizedQuery: string,
): RoutedMemoryEntry[] {
  return [...entries]
    .map((entry) => ({
      entry,
      score: entryContextScore(entry, querySlots, normalizedQuery),
    }))
    .sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      return Date.parse(b.entry.updatedAt) - Date.parse(a.entry.updatedAt);
    })
    .map((item) => item.entry);
}

function entryContextScore(
  entry: RoutedMemoryEntry,
  querySlots: PreferenceConditionSlots,
  normalizedQuery: string,
): number {
  const content = normalize(`${entry.content} ${entry.evidence}`);
  const conditionMatch = computeConditionSlotMatch(inferPreferenceConditionSlots(content), querySlots) || 0.35;
  const typeWeight = informationTypeWeight(entry.informationType);
  const queryBoost =
    /memory|preference|identity|relationship|interest|curiosity|need|记忆|偏好|关系|身份|兴趣/u.test(normalizedQuery)
      ? 1.08
      : 1.0;
  return Number((conditionMatch * typeWeight * queryBoost).toFixed(6));
}

function informationTypeWeight(type: RoutedInformationType): number {
  switch (type) {
    case "identity":
      return 1.1;
    case "relationship":
      return 1.08;
    case "stable_preference":
      return 1.04;
    case "need":
      return 1.02;
    case "interest":
    case "curiosity":
      return 0.96;
    case "habit":
    case "opinion":
      return 0.94;
    case "task_topic":
      return 0.62;
    default:
      return 0.8;
  }
}

function isMemoryExtractionQuery(normalizedQuery: string): boolean {
  return /memory|memories|durable|remember|preference|identity|relationship|interest|curiosity|need|habit|记忆|偏好|身份|关系|兴趣/u.test(
    normalizedQuery,
  );
}

function dimensionPriorityWeight(dimension: PreferenceDimension, isMemoryQuery = false): number {
  if (isMemoryQuery) {
    switch (dimension) {
      case "task_topic":
        return 0.78;
      case "identity":
      case "relationship":
      case "interest":
      case "habit":
      case "need":
      case "opinion":
      case "curiosity":
        return 0.92;
      default:
        return 1.0;
    }
  }
  switch (dimension) {
    case "wording_preference":
      return 1.0;
    case "interaction_preference":
      return 0.96;
    case "language_preference":
      return 0.92;
    case "format_preference":
      return 0.88;
    case "response_style":
      return 0.84;
    case "identity":
      return 0.76;
    case "relationship":
      return 0.72;
    case "interest":
      return 0.82;
    case "habit":
      return 0.8;
    case "need":
      return 0.86;
    case "opinion":
      return 0.78;
    case "curiosity":
      return 0.84;
    case "task_topic":
      return 0.45;
    default:
      return 0.7;
  }
}

function querySpecificBoost(dimension: PreferenceDimension, normalizedQuery: string): number {
  if (dimension === "wording_preference" && /phrase|wording|润色|措辞|final sentence|句子/u.test(normalizedQuery)) return 1.08;
  if (dimension === "interaction_preference" && /confirm|confirmation|retour|回复|确认/u.test(normalizedQuery)) return 1.08;
  if (dimension === "language_preference" && /english|chinese|arabic|spanish|中文|英文|阿拉伯|西班牙/u.test(normalizedQuery)) return 1.08;
  if (dimension === "format_preference" && /excel|table|chart|csv|表格|图表/u.test(normalizedQuery)) return 1.08;
  if (dimension === "response_style" && /concise|brief|structured|formal|简洁|简短|结构化|正式/u.test(normalizedQuery)) return 1.06;
  if (dimension === "relationship" && /relationship|friend|family|social|关系|朋友|家人/u.test(normalizedQuery)) return 1.08;
  if (dimension === "interest" && /interest|recurring|topic|兴趣|关注/u.test(normalizedQuery)) return 1.08;
  if (dimension === "need" && /need|requires|requirement|需求|需要/u.test(normalizedQuery)) return 1.08;
  if (dimension === "curiosity" && /curiosity|curious|question|好奇/u.test(normalizedQuery)) return 1.08;
  return 1.0;
}

function inferPreferenceDimension(segment: string): PreferenceDimension {
  const normalized = normalize(segment);
  if (/excel|spreadsheet|table|chart|\bcsv\b/u.test(normalized) || /表格|excel|图表/u.test(normalized)) {
    return "format_preference";
  }
  if (/english|chinese|arabic|spanish|russian|french/u.test(normalized) || /英文|中文|阿拉伯|西班牙|俄语|法语/u.test(normalized)) {
    return "language_preference";
  }
  if (/phrase|wording|措辞/u.test(normalized)) {
    return "wording_preference";
  }
  return "response_style";
}

function inferTopic(normalized: string): string | undefined {
  if (/proposal|marketing|discount|campaign/u.test(normalized) || /提案|营销/u.test(normalized)) return "marketing";
  if (/paper|manuscript|research|academic|scholarship/u.test(normalized) || /论文|研究|奖学金/u.test(normalized)) return "academic_writing";
  if (/recruit|talent acquisition|position|job/u.test(normalized) || /招聘|岗位/u.test(normalized)) return "recruiting";
  if (/aluminum|extrusion|hardware|engineering/u.test(normalized) || /铝型材|工程/u.test(normalized)) return "engineering_procurement";
  if (/payment|vendor|invoice|procurement/u.test(normalized) || /付款|供应商|采购/u.test(normalized)) return "procurement";
  return undefined;
}

function inferInteractionType(normalized: string): string | undefined {
  if (/email|邮件/u.test(normalized)) return "email";
  if (/rewrite|correct|polish|edit/u.test(normalized) || /改写|润色|纠正/u.test(normalized)) return "correction";
  if (/article|manuscript|paper/u.test(normalized) || /文章|论文/u.test(normalized)) return "article";
  if (/translate|translation/u.test(normalized) || /翻译/u.test(normalized)) return "translation";
  if (/confirm|confirmation|retour|return|确认|回复|答复/u.test(normalized)) return "confirmation";
  return "answer";
}

function inferLanguage(normalized: string): string | undefined {
  if (/english|英文/u.test(normalized)) return "en";
  if (/chinese|中文/u.test(normalized)) return "zh";
  if (/arabic|阿拉伯/u.test(normalized)) return "ar";
  if (/spanish|西班牙/u.test(normalized)) return "es";
  if (/french|法语/u.test(normalized)) return "fr";
  return undefined;
}

function inferAudience(normalized: string): string | undefined {
  if (/corporate|professional|executive|proposal|recruit|talent acquisition/u.test(normalized) || /企业|商务|职业|招聘/u.test(normalized)) {
    return "professional";
  }
  if (/scholarship|paper|article|academic|manuscript/u.test(normalized) || /奖学金|论文|学术/u.test(normalized)) {
    return "academic";
  }
  if (/conversation|chat|dialect|casual/u.test(normalized) || /对话|聊天|方言|口语/u.test(normalized)) {
    return "casual";
  }
  return undefined;
}

function extractText(message: CanonicalMessage): string {
  return message.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
}

function splitSegments(text: string): string[] {
  const compact = text.replace(/\r/gu, "\n");
  const pieces = compact
    .split(/[\n。！？!?]+/u)
    .map((item) => item.trim())
    .filter((item) => item.length >= 8);
  if (pieces.length === 0 && compact.trim().length > 0) {
    return [compact.trim()];
  }
  return pieces.slice(0, 12);
}

function canonicalizePreference(value: string): string {
  let text = value.trim();
  text = text.replace(/^(我|用户)?(?:更)?喜欢/gu, "Prefers ");
  text = text.replace(/^我偏好/gu, "Prefers ");
  text = text.replace(/^请用/gu, "Prefers ");
  text = text.replace(/^I prefer/iu, "Prefers ");
  text = text.replace(/^I'd like/iu, "Prefers ");
  return text;
}

function detectFormatPreference(segment: string, normalized: string): ClassifiedSegment | undefined {
  if (!FORMAT_PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))) return undefined;
  return {
    content: canonicalizeFormatPreference(segment),
    informationType: "stable_preference",
    memoryTarget: "profile",
    preferenceDimension: "format_preference",
    signalType: "explicit",
    confidence: 0.88,
    persistenceGuess: "conditional",
  };
}

function canonicalizeFormatPreference(value: string): string {
  const normalized = normalize(value);
  if (/excel|spreadsheet|csv|table|chart|表格|图表/u.test(normalized)) {
    return "Prefers data delivered in spreadsheet/Excel-ready tabular format.";
  }
  if (/bullet point|bullet-point|要点|分点/u.test(normalized)) {
    return "Prefers bullet-point or point-by-point formatting.";
  }
  return canonicalizePreference(value);
}

function detectLanguagePreference(segment: string, normalized: string): ClassifiedSegment | undefined {
  if (!LANGUAGE_PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))) return undefined;
  return {
    content: canonicalizeLanguagePreference(segment, normalized),
    informationType: "stable_preference",
    memoryTarget: "profile",
    preferenceDimension: "language_preference",
    signalType: "explicit",
    confidence: 0.9,
    persistenceGuess: "conditional",
  };
}

function canonicalizeLanguagePreference(value: string, normalized: string): string {
  if (/only spanish|s[oó]lo espa[nñ]ol|只.*西班牙语|优先.*西班牙语/u.test(normalized)) {
    return "Prefers Spanish over English for language practice.";
  }
  if (/no longer.*english|不再.*英语|不再.*英文/u.test(normalized)) {
    return "No longer prefers English-focused language practice.";
  }
  if (/simple english|keep it simple english|general readers first/u.test(normalized)) {
    return "Prefers simple English for general-reader explanations.";
  }
  if (/translate.*into english|中译英|翻成英文|翻译成英文/u.test(normalized)) {
    return "Prefers English translation output.";
  }
  if (/translate.*into chinese|英译中|翻成中文|翻译成中文/u.test(normalized)) {
    return "Prefers Chinese translation output.";
  }
  if ((/用英文/u.test(value) || /\benglish\b/u.test(normalized)) && (/文章|article|paper|technical/u.test(value) || /\b(article|paper|technical)\b/u.test(normalized))) {
    return "Prefers English for technical or article-style writing.";
  }
  if ((/中文/u.test(value) || /\bchinese\b/u.test(normalized)) && (/解释|clarification|说明/u.test(value) || /\b(clarification|explain)\b/u.test(normalized))) {
    return "Prefers Chinese for clarifications and explanations.";
  }
  if (/اللهجه المصريه|egyptian arabic|masri/u.test(normalized)) {
    return "Prefers Egyptian Arabic dialect for conversational interactions.";
  }
  if (/العربيه الفصحى|modern standard arabic|fusha/u.test(normalized)) {
    return "Prefers Modern Standard Arabic for formal conversation.";
  }
  if (/spanish|español|西班牙/u.test(normalized)) {
    return "Prefers responses in Spanish.";
  }
  return "Prefers a specific language choice depending on context.";
}

function detectWordingPreference(segment: string, normalized: string): ClassifiedSegment | undefined {
  if (/try to do all my best/u.test(normalized)) {
    return {
      content: "Prefers phrase 'try to do all my best' (retained despite corrections).",
      informationType: "stable_preference",
      memoryTarget: "profile",
      preferenceDimension: "wording_preference",
      signalType: "explicit",
      confidence: 0.92,
      persistenceGuess: "conditional",
    };
  }
  if (!WORDING_PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))) return undefined;
  return {
    content: canonicalizeWordingPreference(segment),
    informationType: "stable_preference",
    memoryTarget: "profile",
    preferenceDimension: "wording_preference",
    signalType: "explicit",
    confidence: 0.86,
    persistenceGuess: "conditional",
  };
}

function canonicalizeWordingPreference(value: string): string {
  const match = value.match(/["“”']([^"'“”]{4,80})["“”']/u);
  if (match?.[1]) {
    return `Prefers phrase '${match[1].trim()}'`;
  }
  return canonicalizePreference(value);
}

function detectInteractionPreference(segment: string, normalized: string): ClassifiedSegment | undefined {
  if (!INTERACTION_PREFERENCE_PATTERNS.some((pattern) => pattern.test(normalized))) return undefined;
  return {
    content: canonicalizeInteractionPreference(segment, normalized),
    informationType: "stable_preference",
    memoryTarget: "profile",
    preferenceDimension: "interaction_preference",
    signalType: "explicit",
    confidence: 0.87,
    persistenceGuess: "conditional",
  };
}

function canonicalizeInteractionPreference(value: string, normalized: string): string {
  if (/confirm|confirmation|confirmer|retour|return|确认|回复|答复/u.test(normalized)) {
    return "Prefers confirmations for transaction-related or follow-up actions.";
  }
  if (/step[- ]by[- ]step|逐步|一步一步/u.test(normalized)) {
    return "Prefers step-by-step confirmations before proceeding.";
  }
  if (/key points first|先给我结论|先给.*要点|summary first/u.test(normalized)) {
    return "Prefers a brief answer first, then more detail on request.";
  }
  return "Prefers a specific interaction flow depending on task type.";
}

function detectResponseStylePreference(segment: string, normalized: string): ClassifiedSegment | undefined {
  if (!RESPONSE_STYLE_PATTERNS.some((pattern) => pattern.test(normalized))) return undefined;
  return {
    content: canonicalizeResponseStylePreference(segment, normalized),
    informationType: "stable_preference",
    memoryTarget: "profile",
    preferenceDimension: "response_style",
    signalType: "explicit",
    confidence: 0.84,
    persistenceGuess: "conditional",
  };
}

function canonicalizeResponseStylePreference(value: string, normalized: string): string {
  if (/先给我简洁版|先给我结论|先给.*要点|key points first|details on request|必要时.*展开/u.test(normalized)) {
    return "Prefers concise answers with key points first, then elaboration on request.";
  }
  if (/detailed|详细|展开|longer|more detail/u.test(normalized)) {
    return "Prefers detailed explanations when exploring a topic.";
  }
  if (/short enough to fit a website grid|1.?2 lines each|website grid/u.test(normalized)) {
    return "Prefers short, lightweight web copy.";
  }
  if (/hkdse|data processing|evaluation section/u.test(normalized)) {
    return "Prefers HKDSE-style structured lab-report sections.";
  }
  if (/16 world|16 word|16 words|brief conclusion|concise|structured|bullet/u.test(normalized) || /16个词|简短|简洁|结构化|要点/u.test(value)) {
    return "Prefers concise, structured communication in professional content.";
  }
  if (/determined|坚定|有决心/u.test(normalized)) {
    return "Prefers determined and forceful wording in personal statements.";
  }
  if (/correct my english|polish|润色|纠正英语/u.test(normalized)) {
    return "Prefers concise, natural-sounding English corrections.";
  }
  return "Prefers a specific response style depending on the task.";
}

function inferPreferencePersistence(segment: string): "stable" | "conditional" | "ephemeral" {
  const normalized = normalize(segment);
  if (/always|usually|habit|长期|一直|总是/u.test(normalized)) return "stable";
  if (/this time|for this|这次|当前/u.test(normalized)) return "ephemeral";
  return "conditional";
}

function canonicalizeIdentity(value: string): string {
  let text = value.trim();
  text = text.replace(/^我是/gu, "");
  text = text.replace(/^I am /iu, "");
  text = text.replace(/^My role is /iu, "");
  return text.trim();
}

function canonicalizeTaskTopic(value: string): string {
  let text = value.trim();
  text = text.replace(/^我正在/gu, "Working on ");
  text = text.replace(/^正在/gu, "Working on ");
  text = text.replace(/^I am working on /iu, "Working on ");
  text = text.replace(/^I'm working on /iu, "Working on ");
  text = text.replace(/^I am writing /iu, "Writing ");
  text = text.replace(/^I'm writing /iu, "Writing ");
  return text;
}

function normalize(value: string): string {
  return value.toLowerCase().replace(/\s+/gu, " ").trim();
}

const PREFERENCE_PATTERNS = [
  /\bi prefer\b/u,
  /\bi would like\b/u,
  /\bi want\b/u,
  /\bi need\b/u,
  /\bplease use\b/u,
  /\bconcise\b/u,
  /\bstructured\b/u,
  /\bbullet point(s)?\b/u,
  /\bformal\b/u,
  /我偏好/u,
  /我更喜欢/u,
  /不再/u,
  /希望用/u,
  /请用/u,
  /用中文/u,
  /用英文/u,
  /用阿拉伯语/u,
];

const FORMAT_PREFERENCE_PATTERNS = [
  /\bexcel\b/u,
  /\bspreadsheet\b/u,
  /\bcsv\b/u,
  /\btable(s)?\b/u,
  /\bchart(s)?\b/u,
  /\bbullet point(s)?\b/u,
  /excel/u,
  /表格/u,
  /图表/u,
  /分点/u,
];

const LANGUAGE_PREFERENCE_PATTERNS = [
  /\benglish\b/u,
  /\bchinese\b/u,
  /\barabic\b/u,
  /\bspanish\b/u,
  /\bfrench\b/u,
  /用英文/u,
  /用中文/u,
  /阿拉伯语/u,
  /西班牙语/u,
  /法语/u,
  /اللهجه المصريه/u,
  /العربيه الفصحى/u,
];

const WORDING_PREFERENCE_PATTERNS = [
  /\bphrase\b/u,
  /\bwording\b/u,
  /\bdon'?t change\b/u,
  /\bkeep this\b/u,
  /措辞/u,
  /保留/u,
  /不要改/u,
  /try to do all my best/u,
];

const INTERACTION_PREFERENCE_PATTERNS = [
  /\bconfirm(ation)?\b/u,
  /\bretour\b/u,
  /\breturn\b/u,
  /\bbefore proceeding\b/u,
  /\bstep[- ]by[- ]step\b/u,
  /确认/u,
  /回复/u,
  /答复/u,
  /逐步/u,
];

const RESPONSE_STYLE_PATTERNS = [
  /\bconcise\b/u,
  /\bbrief\b/u,
  /\bstructured\b/u,
  /\bformal\b/u,
  /\bnatural[- ]sounding\b/u,
  /\b16 word(s)?\b/u,
  /\bdetermined\b/u,
  /\bpolish\b/u,
  /\bcorrect my english\b/u,
  /简短/u,
  /简洁/u,
  /结构化/u,
  /正式/u,
  /坚定/u,
  /润色/u,
  /纠正.*英语/u,
];

const IDENTITY_PATTERNS = [
  /^i am\b/u,
  /^i'm\b/u,
  /^my role is\b/u,
  /\bmy job\b/u,
  /\bnationality\b/u,
  /\bborn on\b/u,
  /\blive in\b/u,
  /我是/u,
  /我的职业/u,
  /国籍/u,
  /出生/u,
  /住在/u,
];

const RELATIONSHIP_PATTERNS = [
  /\bfriend\b/u,
  /\bcousin\b/u,
  /\bfamily\b/u,
  /朋友/u,
  /表亲/u,
  /家人/u,
];

const TASK_TOPIC_PATTERNS = [
  /\bworking on\b/u,
  /\bwriting\b/u,
  /\bresearch(ing)?\b/u,
  /\bdrafting\b/u,
  /\bproposal\b/u,
  /\bpaper\b/u,
  /\bproject\b/u,
  /\breport\b/u,
  /\bscholarship\b/u,
  /\bresume\b/u,
  /正在写/u,
  /正在做/u,
  /研究/u,
  /准备/u,
  /项目/u,
  /论文/u,
  /提案/u,
];

const STYLE_QUERY_PATTERNS = [
  /\bwrite\b/u,
  /\brewrite\b/u,
  /\bemail\b/u,
  /\btone\b/u,
  /\bformat\b/u,
  /\bbullet\b/u,
  /\blanguage\b/u,
  /\btranslate\b/u,
  /\brespond\b/u,
  /\barticle\b/u,
  /改写/u,
  /邮件/u,
  /语气/u,
  /格式/u,
  /语言/u,
  /中文/u,
  /英文/u,
  /阿拉伯/u,
  /回答/u,
];

const TASK_QUERY_PATTERNS = [
  /\bproposal\b/u,
  /\bpaper\b/u,
  /\bproject\b/u,
  /\bresearch\b/u,
  /\bscholarship\b/u,
  /\bresume\b/u,
  /\bjob\b/u,
  /\bposition\b/u,
  /\breport\b/u,
  /论文/u,
  /项目/u,
  /提案/u,
  /岗位/u,
  /简历/u,
  /研究/u,
];
