export type MemoryLikeItem = Record<string, unknown>;

export type StageMatch = {
  goldIndex: number;
  predIndex: number;
  score: number;
};

export type StageEvaluation = {
  stage: string;
  goldTotal: number;
  predTotal: number;
  coveredGold: number;
  coveredPred: number;
  precision: number;
  recall: number;
  f1: number;
  avgMatchedScore: number;
  matches: StageMatch[];
  missingGoldIndices: number[];
  extraPredIndices: number[];
};

export type StageSummary = {
  stage: string;
  availableRows: number;
  goldTotal: number;
  predTotal: number;
  coveredGold: number;
  coveredPred: number;
  meanPredCount: number;
  microPrecision: number;
  microRecall: number;
  microF1: number;
  meanPrecision: number;
  meanRecall: number;
  meanF1: number;
  meanMatchedScore: number;
};

export function evaluateMemoryStage(input: {
  stage: string;
  goldItems: MemoryLikeItem[];
  predItems: MemoryLikeItem[];
  threshold?: number;
}): StageEvaluation {
  const threshold = input.threshold ?? 0.45;
  const pairs: StageMatch[] = [];
  for (let goldIndex = 0; goldIndex < input.goldItems.length; goldIndex += 1) {
    for (let predIndex = 0; predIndex < input.predItems.length; predIndex += 1) {
      const score = valueCoverageScore(input.goldItems[goldIndex]!, input.predItems[predIndex]!);
      if (score >= threshold) {
        pairs.push({ goldIndex, predIndex, score });
      }
    }
  }

  pairs.sort((a, b) => b.score - a.score || a.goldIndex - b.goldIndex || a.predIndex - b.predIndex);
  const usedGold = new Set<number>();
  const usedPred = new Set<number>();
  const matches: StageMatch[] = [];
  for (const pair of pairs) {
    if (usedGold.has(pair.goldIndex) || usedPred.has(pair.predIndex)) continue;
    usedGold.add(pair.goldIndex);
    usedPred.add(pair.predIndex);
    matches.push(pair);
  }

  const goldTotal = input.goldItems.length;
  const predTotal = input.predItems.length;
  const coveredGold = usedGold.size;
  const coveredPred = usedPred.size;
  const precision = predTotal > 0 ? coveredPred / predTotal : 0;
  const recall = goldTotal > 0 ? coveredGold / goldTotal : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    stage: input.stage,
    goldTotal,
    predTotal,
    coveredGold,
    coveredPred,
    precision: round6(precision),
    recall: round6(recall),
    f1: round6(f1),
    avgMatchedScore: round6(matches.length > 0 ? mean(matches.map((match) => match.score)) : 0),
    matches,
    missingGoldIndices: range(goldTotal).filter((index) => !usedGold.has(index)),
    extraPredIndices: range(predTotal).filter((index) => !usedPred.has(index)),
  };
}

export function summarizeStageEvaluations(stage: string, rows: StageEvaluation[]): StageSummary {
  const goldTotal = sum(rows.map((row) => row.goldTotal));
  const predTotal = sum(rows.map((row) => row.predTotal));
  const coveredGold = sum(rows.map((row) => row.coveredGold));
  const coveredPred = sum(rows.map((row) => row.coveredPred));
  const microPrecision = predTotal > 0 ? coveredPred / predTotal : 0;
  const microRecall = goldTotal > 0 ? coveredGold / goldTotal : 0;
  const microF1 = microPrecision + microRecall > 0
    ? (2 * microPrecision * microRecall) / (microPrecision + microRecall)
    : 0;
  return {
    stage,
    availableRows: rows.length,
    goldTotal,
    predTotal,
    coveredGold,
    coveredPred,
    meanPredCount: round6(rows.length > 0 ? predTotal / rows.length : 0),
    microPrecision: round6(microPrecision),
    microRecall: round6(microRecall),
    microF1: round6(microF1),
    meanPrecision: round6(mean(rows.map((row) => row.precision))),
    meanRecall: round6(mean(rows.map((row) => row.recall))),
    meanF1: round6(mean(rows.map((row) => row.f1))),
    meanMatchedScore: round6(mean(rows.map((row) => row.avgMatchedScore))),
  };
}

export function oracleSelectForGoldCoverage(input: {
  goldItems: MemoryLikeItem[];
  candidateItems: MemoryLikeItem[];
  maxItems: number;
  threshold?: number;
}): MemoryLikeItem[] {
  const threshold = input.threshold ?? 0.45;
  const selected: MemoryLikeItem[] = [];
  const selectedIndices = new Set<number>();
  const coveredGold = new Set<number>();
  const maxItems = Math.max(0, Math.floor(input.maxItems));

  while (selected.length < maxItems && selectedIndices.size < input.candidateItems.length) {
    let best:
      | {
          index: number;
          newCoverage: number;
          scoreSum: number;
          bestScore: number;
        }
      | undefined;

    for (let index = 0; index < input.candidateItems.length; index += 1) {
      if (selectedIndices.has(index)) continue;
      let newCoverage = 0;
      let scoreSum = 0;
      let bestScore = 0;
      for (let goldIndex = 0; goldIndex < input.goldItems.length; goldIndex += 1) {
        const score = valueCoverageScore(input.goldItems[goldIndex]!, input.candidateItems[index]!);
        bestScore = Math.max(bestScore, score);
        if (score >= threshold && !coveredGold.has(goldIndex)) {
          newCoverage += 1;
          scoreSum += score;
        }
      }
      const candidate = { index, newCoverage, scoreSum, bestScore };
      if (!best || compareOracleCandidate(candidate, best) < 0) {
        best = candidate;
      }
    }

    if (!best || (best.newCoverage === 0 && selected.length > 0)) break;
    selectedIndices.add(best.index);
    selected.push(input.candidateItems[best.index]!);
    for (let goldIndex = 0; goldIndex < input.goldItems.length; goldIndex += 1) {
      const score = valueCoverageScore(input.goldItems[goldIndex]!, input.candidateItems[best.index]!);
      if (score >= threshold) coveredGold.add(goldIndex);
    }
  }

  return selected;
}

export function valueCoverageScore(goldItem: MemoryLikeItem, predItem: MemoryLikeItem): number {
  const gold = normalizeText(memoryValue(goldItem));
  const pred = normalizeText(memoryValue(predItem));
  if (!gold || !pred) return 0;
  if (gold === pred) return 1;

  const substring = substringCoverage(gold, pred);
  const token = tokenF1(gold, pred);
  const dice = charDice(gold, pred);
  return round6(Math.max(substring, token, dice));
}

export function asMemoryItems(value: unknown): MemoryLikeItem[] {
  return Array.isArray(value)
    ? value.filter((item): item is MemoryLikeItem => !!item && typeof item === "object" && !Array.isArray(item))
    : [];
}

export function memoryValue(item: MemoryLikeItem): string {
  const value = item.value ?? item.canonical_value ?? item.content ?? item.memory ?? item.text;
  return typeof value === "string" ? value : value == null ? "" : JSON.stringify(value);
}

export function round6(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

function compareOracleCandidate(
  a: { index: number; newCoverage: number; scoreSum: number; bestScore: number },
  b: { index: number; newCoverage: number; scoreSum: number; bestScore: number },
): number {
  if (a.newCoverage !== b.newCoverage) return b.newCoverage - a.newCoverage;
  if (a.scoreSum !== b.scoreSum) return b.scoreSum - a.scoreSum;
  if (a.bestScore !== b.bestScore) return b.bestScore - a.bestScore;
  return a.index - b.index;
}

function substringCoverage(a: string, b: string): number {
  const shorter = a.length <= b.length ? a : b;
  const longer = a.length <= b.length ? b : a;
  if (shorter.length >= 8 && longer.includes(shorter)) {
    return Math.min(0.92, 0.72 + shorter.length / Math.max(longer.length, 1) * 0.2);
  }
  return 0;
}

function tokenF1(a: string, b: string): number {
  const aTokens = tokenize(a);
  const bTokens = tokenize(b);
  if (aTokens.length === 0 || bTokens.length === 0) return 0;
  const bCounts = new Map<string, number>();
  for (const token of bTokens) bCounts.set(token, (bCounts.get(token) ?? 0) + 1);
  let overlap = 0;
  for (const token of aTokens) {
    const count = bCounts.get(token) ?? 0;
    if (count <= 0) continue;
    overlap += 1;
    bCounts.set(token, count - 1);
  }
  if (overlap === 0) return 0;
  const precision = overlap / bTokens.length;
  const recall = overlap / aTokens.length;
  return (2 * precision * recall) / (precision + recall);
}

function charDice(a: string, b: string): number {
  const aGrams = charBigrams(a);
  const bGrams = charBigrams(b);
  if (aGrams.length === 0 || bGrams.length === 0) return 0;
  const bCounts = new Map<string, number>();
  for (const gram of bGrams) bCounts.set(gram, (bCounts.get(gram) ?? 0) + 1);
  let overlap = 0;
  for (const gram of aGrams) {
    const count = bCounts.get(gram) ?? 0;
    if (count <= 0) continue;
    overlap += 1;
    bCounts.set(gram, count - 1);
  }
  return (2 * overlap) / (aGrams.length + bGrams.length);
}

function charBigrams(value: string): string[] {
  const compact = value.replace(/\s+/gu, "");
  if (compact.length <= 1) return compact ? [compact] : [];
  const grams: string[] = [];
  for (let index = 0; index < compact.length - 1; index += 1) {
    grams.push(compact.slice(index, index + 2));
  }
  return grams;
}

function tokenize(value: string): string[] {
  const words = value
    .split(/[^\p{L}\p{N}_]+/u)
    .map((token) => token.trim())
    .filter((token) => token.length > 0 && !STOPWORDS.has(token));
  if (words.length > 0) return words;
  return Array.from(value.replace(/\s+/gu, ""));
}

function normalizeText(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[’']/gu, "")
    .replace(/[^\p{L}\p{N}_]+/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

function range(length: number): number[] {
  return Array.from({ length }, (_, index) => index);
}

function mean(values: number[]): number {
  return values.length > 0 ? sum(values) / values.length : 0;
}

function sum(values: number[]): number {
  return values.reduce((total, value) => total + value, 0);
}

const STOPWORDS = new Set([
  "a",
  "an",
  "and",
  "are",
  "as",
  "about",
  "for",
  "from",
  "has",
  "have",
  "in",
  "is",
  "it",
  "of",
  "on",
  "or",
  "the",
  "to",
  "user",
  "with",
]);
