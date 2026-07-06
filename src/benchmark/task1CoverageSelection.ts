export type CoverageItem = Record<string, unknown>;

export type CoverageSelectionOptions<T extends CoverageItem> = {
  maxItems: number;
  scoreItem: (item: T) => number;
  canSelect?: (item: T, selected: T[]) => boolean;
  beamWidth?: number;
  prioritySlack?: number;
  minCoverageGain?: number;
  priorityWeight?: number;
  coverageWeight?: number;
  overlapPenalty?: number;
};

const PRIORITY_WEIGHT = 1.0;
const COVERAGE_WEIGHT = 0.24;
const OVERLAP_PENALTY = 0.42;

type CoverageCandidate<T extends CoverageItem> = {
  item: T;
  index: number;
  priorityScore: number;
  features: Map<string, number>;
};

type CoverageState<T extends CoverageItem> = {
  candidates: CoverageCandidate<T>[];
  indexSet: Set<number>;
  score: number;
  priorityScore: number;
  key: string;
};

export function selectCoverageFirstItems<T extends CoverageItem>(
  items: T[],
  options: CoverageSelectionOptions<T>,
): T[] {
  const maxItems = Math.max(0, Math.floor(options.maxItems));
  if (maxItems === 0 || items.length === 0) return [];

  const candidates = items.map((item, index): CoverageCandidate<T> => ({
    item,
    index,
    priorityScore: options.scoreItem(item),
    features: task1CoverageFeatures(item),
  }));
  const baseline = selectPriorityFirst(candidates, maxItems, options.canSelect);
  const priorityFloor = baseline.length > 0
    ? baseline[baseline.length - 1]!.priorityScore - Math.max(0, options.prioritySlack ?? 0.25)
    : Number.NEGATIVE_INFINITY;
  const searchCandidates = baseline.length >= maxItems
    ? candidates.filter((candidate) => candidate.priorityScore >= priorityFloor)
    : candidates;
  const weights = {
    priorityWeight: Math.max(0, options.priorityWeight ?? PRIORITY_WEIGHT),
    coverageWeight: Math.max(0, options.coverageWeight ?? COVERAGE_WEIGHT),
    overlapPenalty: Math.max(0, options.overlapPenalty ?? OVERLAP_PENALTY),
  };
  const baselineState = baseline.length > 0 ? buildState(baseline, weights) : emptyState<T>();

  const beamWidth = Math.max(1, Math.floor(options.beamWidth ?? 48));
  let beam: CoverageState<T>[] = [emptyState()];
  let bestLevel: CoverageState<T>[] = [];

  for (let depth = 0; depth < maxItems; depth += 1) {
    const next = new Map<string, CoverageState<T>>();
    for (const state of beam) {
      const selectedItems = state.candidates.map((entry) => entry.item);
      for (const candidate of searchCandidates) {
        if (state.indexSet.has(candidate.index)) {
          continue;
        }
        if (options.canSelect && !options.canSelect(candidate.item, selectedItems)) {
          continue;
        }

        const nextCandidates = [...state.candidates, candidate];
        const nextState = buildState(nextCandidates, weights);
        const existing = next.get(nextState.key);
        if (!existing || compareState(nextState, existing) < 0) {
          next.set(nextState.key, nextState);
        }
      }
    }

    if (next.size === 0) {
      break;
    }
    bestLevel = [...next.values()].sort(compareState).slice(0, beamWidth);
    beam = bestLevel;
  }

  const best = bestLevel[0] ?? beam[0] ?? emptyState<T>();
  const minCoverageGain = Math.max(0, options.minCoverageGain ?? 1.0);
  const finalState = baseline.length >= maxItems && best.score < baselineState.score + minCoverageGain
    ? baselineState
    : best;
  return [...finalState.candidates]
    .sort((a, b) => b.priorityScore - a.priorityScore || a.index - b.index)
    .map((entry) => entry.item);
}

export function task1CoverageFeatures(item: CoverageItem): Map<string, number> {
  const features = new Map<string, number>();
  const label = field(item, "label").toLowerCase();
  const labelSuggestion = field(item, "label_suggestion").toLowerCase();
  const memoryClass = field(item, "memory_class").toLowerCase();
  const memoryLayer = field(item, "memory_layer").toLowerCase();
  const condition = field(item, "condition").toLowerCase();
  const dimension = field(item, "dimension").toLowerCase();
  const sourceKind = field(item, "source_kind").toLowerCase();
  const value = field(item, "value");
  const evidence = field(item, "evidence");
  const text = normalize(`${label} ${labelSuggestion} ${memoryClass} ${condition} ${dimension} ${value} ${evidence}`);

  addFeature(features, `label:${label || "unknown"}`, 0.45);
  addFeature(features, `label_family:${labelFamily(label)}`, 0.25);
  if (memoryClass) addFeature(features, `class:${memoryClass}`, 0.25);
  if (memoryLayer) addFeature(features, `layer:${memoryLayer}`, 0.55);
  if (dimension) addFeature(features, `dimension:${dimension}`, 0.75);
  if (sourceKind) addFeature(features, `source:${sourceKind}`, 0.35);
  if (condition) addFeature(features, `condition:${condition}`, 0.65);
  if (memoryLayer && dimension) addFeature(features, `slot:${memoryLayer}:${dimension}`, 0.85);

  for (const topic of topicFeatures(text)) {
    addFeature(features, `topic:${topic}`, 0.75);
  }
  for (const token of salientTokens(value, evidence)) {
    addFeature(features, `token:${token}`, 0.35);
  }

  return features;
}

function emptyState<T extends CoverageItem>(): CoverageState<T> {
  return {
    candidates: [],
    indexSet: new Set(),
    score: 0,
    priorityScore: 0,
    key: "",
  };
}

function selectPriorityFirst<T extends CoverageItem>(
  candidates: CoverageCandidate<T>[],
  maxItems: number,
  canSelect?: (item: T, selected: T[]) => boolean,
): CoverageCandidate<T>[] {
  const selected: CoverageCandidate<T>[] = [];
  for (const candidate of [...candidates].sort((a, b) => b.priorityScore - a.priorityScore || a.index - b.index)) {
    if (selected.length >= maxItems) {
      break;
    }
    if (canSelect && !canSelect(candidate.item, selected.map((entry) => entry.item))) {
      continue;
    }
    selected.push(candidate);
  }
  return selected;
}

function buildState<T extends CoverageItem>(
  candidates: CoverageCandidate<T>[],
  weights: {
    priorityWeight: number;
    coverageWeight: number;
    overlapPenalty: number;
  },
): CoverageState<T> {
  const featureWeights = new Map<string, number[]>();
  let priorityScore = 0;
  for (const candidate of candidates) {
    priorityScore += candidate.priorityScore;
    for (const [feature, weight] of candidate.features) {
      const weights = featureWeights.get(feature) ?? [];
      weights.push(weight);
      featureWeights.set(feature, weights);
    }
  }

  let coverage = 0;
  let overlap = 0;
  for (const weights of featureWeights.values()) {
    const maxWeight = Math.max(...weights);
    const totalWeight = weights.reduce((sum, weight) => sum + weight, 0);
    coverage += maxWeight;
    overlap += totalWeight - maxWeight;
  }

  const indexSet = new Set(candidates.map((candidate) => candidate.index));
  const key = [...indexSet].sort((a, b) => a - b).join(",");
  return {
    candidates,
    indexSet,
    score: priorityScore * weights.priorityWeight + coverage * weights.coverageWeight - overlap * weights.overlapPenalty,
    priorityScore,
    key,
  };
}

function compareState<T extends CoverageItem>(
  a: CoverageState<T>,
  b: CoverageState<T>,
): number {
  if (a.score !== b.score) return b.score - a.score;
  if (a.candidates.length !== b.candidates.length) return b.candidates.length - a.candidates.length;
  if (a.priorityScore !== b.priorityScore) return b.priorityScore - a.priorityScore;
  return minIndex(a) - minIndex(b);
}

function minIndex<T extends CoverageItem>(state: CoverageState<T>): number {
  return state.candidates.reduce((min, candidate) => Math.min(min, candidate.index), Number.POSITIVE_INFINITY);
}

function topicFeatures(text: string): string[] {
  const topics: string[] = [];
  const add = (topic: string) => topics.push(topic);

  if (/\b(lives?|resident|based)\b|address|location|住在/u.test(text)) add("location");
  if (/\bborn\b|birth|nationality|identity|passport/u.test(text)) add("identity");
  if (/\bwork|worked|occupation|specialist|teacher|recruiter|engineer|job|career/u.test(text)) add("occupation");
  if (/\beducation|degree|bachelor|school|university|student|hkdse/u.test(text)) add("education");
  if (/\bfamily|mother|father|child|children|son|daughter|cousin|spouse|husband|wife/u.test(text)) add("family");
  if (/\bfriend|volunteer|relationship|amig[oa]\b/u.test(text)) add("relationship");
  if (/\bhealth|surgery|stress|sleep|toxin|autoimmune|diet|inflammation/u.test(text)) add("health");
  if (/\bgoal|wants? to|would like to|plan|learning|interested in|curious|curiosity/u.test(text)) add("goal_or_curiosity");
  if (/\bstory|creative|writing|inspiration|inspired|theme|tone|character|antagonist|setting|name|novel/u.test(text)) add("creative_context");
  if (/\btravel|trip|tourist|destination|budget|metro|subway|quiet|crowded|itinerary/u.test(text)) add("travel_context");
  if (/\bpreference|prefers?|likes?|dislikes?|avoid|direct|concise|detailed|format|unit|metric/u.test(text)) add("preference");
  if (/\bemail|phone|contact|presidio_anonymized_email_address/u.test(text)) add("contact");
  if (/\bfood|recipe|dessert|sweet|dinner|meat|dish/u.test(text)) add("food");

  return [...new Set(topics)];
}

function salientTokens(value: string, evidence: string): string[] {
  const text = normalize(`${value} ${evidence}`);
  const tokens = text
    .split(/[^a-z0-9_]+/u)
    .map((token) => token.trim())
    .filter((token) => token.length >= 4 && !STOPWORDS.has(token));
  return [...new Set(tokens)].slice(0, 12);
}

function labelFamily(label: string): string {
  const [family] = label.split("/");
  return family || "unknown";
}

function addFeature(features: Map<string, number>, feature: string, weight: number): void {
  const normalized = feature.trim().toLowerCase();
  if (!normalized) return;
  features.set(normalized, Math.max(features.get(normalized) ?? 0, weight));
}

function field(item: CoverageItem, key: string): string {
  const value = item[key];
  if (value == null) return "";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function normalize(value: string): string {
  return value.toLowerCase().replace(/\s+/gu, " ").trim();
}

const STOPWORDS = new Set([
  "about",
  "after",
  "also",
  "before",
  "being",
  "from",
  "have",
  "into",
  "like",
  "memory",
  "needs",
  "only",
  "prefers",
  "preference",
  "should",
  "that",
  "their",
  "there",
  "this",
  "user",
  "wants",
  "with",
]);
