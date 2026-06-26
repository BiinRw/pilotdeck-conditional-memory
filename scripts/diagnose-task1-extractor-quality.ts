import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  asMemoryItems,
  evaluateMemoryStage,
  memoryValue,
  round6,
  summarizeStageEvaluations,
  valueCoverageScore,
  type MemoryLikeItem,
} from "../src/benchmark/task1PipelineDiagnostics.js";

type Args = {
  reference: string;
  traceDir: string;
  outputDir: string;
  limit?: number;
  threshold: number;
  nearThreshold: number;
  weakThreshold: number;
};

type JsonObject = Record<string, unknown>;

type GoldDiagnosis = {
  benchmark_id: string;
  gold_index: number;
  gold_value: string;
  gold_label?: string;
  best_score: number;
  best_candidate_index: number | null;
  best_candidate_value: string | null;
  status: "covered" | "near_miss" | "weak_overlap" | "not_found";
  language_pair: string;
};

type ExtraDiagnosis = {
  benchmark_id: string;
  candidate_index: number;
  candidate_value: string;
  best_gold_score: number;
  status: "matched" | "near_extra" | "weak_extra" | "unmatched_extra";
  flags: string[];
  memory_class?: string;
  dimension?: string;
  label?: string;
};

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const references = (await readJsonl<JsonObject>(path.resolve(args.reference))).slice(0, args.limit);
  const traceById = await readTraces(path.resolve(args.traceDir));

  const goldRows: GoldDiagnosis[] = [];
  const extraRows: ExtraDiagnosis[] = [];
  const stageRows = [];
  const rowRows: JsonObject[] = [];

  for (const reference of references) {
    const benchmarkId = String(reference.benchmark_id ?? "");
    const gold = objectField(reference.gold) ?? {};
    const goldItems = asMemoryItems(gold.memory_items);
    const extractorItems = extractExtractorItems(traceById.get(benchmarkId));

    const evaluation = evaluateMemoryStage({
      stage: "extractor_candidates",
      goldItems,
      predItems: extractorItems,
      threshold: args.threshold,
    });
    stageRows.push(evaluation);

    const rowGoldDiagnostics = goldItems.map((item, goldIndex) =>
      diagnoseGoldItem({
        benchmarkId,
        goldIndex,
        goldItem: item,
        candidateItems: extractorItems,
        threshold: args.threshold,
        nearThreshold: args.nearThreshold,
        weakThreshold: args.weakThreshold,
      }),
    );
    goldRows.push(...rowGoldDiagnostics);

    const rowExtraDiagnostics = extractorItems.map((item, candidateIndex) =>
      diagnoseCandidateItem({
        benchmarkId,
        candidateIndex,
        candidateItem: item,
        goldItems,
        threshold: args.threshold,
        nearThreshold: args.nearThreshold,
        weakThreshold: args.weakThreshold,
      }),
    );
    extraRows.push(...rowExtraDiagnostics);

    rowRows.push({
      benchmark_id: benchmarkId,
      gold_count: goldItems.length,
      extractor_count: extractorItems.length,
      covered_gold: evaluation.coveredGold,
      recall: evaluation.recall,
      covered_pred: evaluation.coveredPred,
      precision: evaluation.precision,
      near_miss_gold: rowGoldDiagnostics.filter((row) => row.status === "near_miss").length,
      weak_overlap_gold: rowGoldDiagnostics.filter((row) => row.status === "weak_overlap").length,
      not_found_gold: rowGoldDiagnostics.filter((row) => row.status === "not_found").length,
      unmatched_extra: rowExtraDiagnostics.filter((row) => row.status === "unmatched_extra").length,
    });
  }

  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });
  const summary = buildSummary({
    args,
    references: references.length,
    traces: traceById.size,
    stageRows,
    goldRows,
    extraRows,
    rowRows,
  });

  await writeFile(path.join(outputDir, "summary.extractor_quality.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  await writeJsonl(path.join(outputDir, "gold.extractor_quality.jsonl"), goldRows);
  await writeJsonl(path.join(outputDir, "extras.extractor_quality.jsonl"), extraRows);
  await writeJsonl(path.join(outputDir, "rows.extractor_quality.jsonl"), rowRows);
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

function diagnoseGoldItem(input: {
  benchmarkId: string;
  goldIndex: number;
  goldItem: MemoryLikeItem;
  candidateItems: MemoryLikeItem[];
  threshold: number;
  nearThreshold: number;
  weakThreshold: number;
}): GoldDiagnosis {
  const best = bestCandidateScore(input.goldItem, input.candidateItems);
  const bestCandidate = best.index == null ? null : input.candidateItems[best.index]!;
  return {
    benchmark_id: input.benchmarkId,
    gold_index: input.goldIndex,
    gold_value: memoryValue(input.goldItem),
    ...(stringField(input.goldItem, "label") ? { gold_label: stringField(input.goldItem, "label") } : {}),
    best_score: round6(best.score),
    best_candidate_index: best.index,
    best_candidate_value: bestCandidate ? memoryValue(bestCandidate) : null,
    status: coverageStatus(best.score, input.threshold, input.nearThreshold, input.weakThreshold),
    language_pair: `${languageBucket(memoryValue(input.goldItem))}->${languageBucket(bestCandidate ? memoryValue(bestCandidate) : "")}`,
  };
}

function diagnoseCandidateItem(input: {
  benchmarkId: string;
  candidateIndex: number;
  candidateItem: MemoryLikeItem;
  goldItems: MemoryLikeItem[];
  threshold: number;
  nearThreshold: number;
  weakThreshold: number;
}): ExtraDiagnosis {
  const best = bestCandidateScore(input.candidateItem, input.goldItems);
  const value = memoryValue(input.candidateItem);
  return {
    benchmark_id: input.benchmarkId,
    candidate_index: input.candidateIndex,
    candidate_value: value,
    best_gold_score: round6(best.score),
    status: extraStatus(best.score, input.threshold, input.nearThreshold, input.weakThreshold),
    flags: candidateFlags(input.candidateItem),
    ...(stringField(input.candidateItem, "memory_class") ? { memory_class: stringField(input.candidateItem, "memory_class") } : {}),
    ...(stringField(input.candidateItem, "dimension") ? { dimension: stringField(input.candidateItem, "dimension") } : {}),
    ...(stringField(input.candidateItem, "label") || stringField(input.candidateItem, "label_suggestion")
      ? { label: stringField(input.candidateItem, "label") || stringField(input.candidateItem, "label_suggestion") }
      : {}),
  };
}

function buildSummary(input: {
  args: Args;
  references: number;
  traces: number;
  stageRows: ReturnType<typeof evaluateMemoryStage>[];
  goldRows: GoldDiagnosis[];
  extraRows: ExtraDiagnosis[];
  rowRows: JsonObject[];
}): JsonObject {
  const missingRows = input.goldRows.filter((row) => row.status !== "covered");
  const extraRows = input.extraRows.filter((row) => row.status !== "matched");
  const unmatchedExtras = input.extraRows.filter((row) => row.status === "unmatched_extra");
  return {
    metric: "task1_extractor_candidate_quality",
    threshold: input.args.threshold,
    nearThreshold: input.args.nearThreshold,
    weakThreshold: input.args.weakThreshold,
    referenceRows: input.references,
    traceRows: input.traces,
    extractorSummary: summarizeStageEvaluations("extractor_candidates", input.stageRows),
    goldCoverageBuckets: countBy(input.goldRows, (row) => row.status),
    missingGoldBuckets: countBy(missingRows, (row) => row.status),
    missingGoldLanguagePairs: topCounts(countBy(missingRows, (row) => row.language_pair), 10),
    missingGoldLabels: topCounts(countBy(missingRows, (row) => row.gold_label ?? "unknown"), 12),
    candidateMatchBuckets: countBy(input.extraRows, (row) => row.status),
    extraCandidateFlagCounts: topCounts(countFlags(extraRows.flatMap((row) => row.flags)), 20),
    unmatchedExtraFlagCounts: topCounts(countFlags(unmatchedExtras.flatMap((row) => row.flags)), 20),
    candidateClassBuckets: topCounts(countBy(input.extraRows, (row) => row.memory_class ?? "unknown"), 20),
    unmatchedCandidateClassBuckets: topCounts(countBy(unmatchedExtras, (row) => row.memory_class ?? "unknown"), 20),
    worstRecallRows: [...input.rowRows]
      .sort((a, b) => Number(a.recall ?? 0) - Number(b.recall ?? 0) || Number(b.gold_count ?? 0) - Number(a.gold_count ?? 0))
      .slice(0, 10),
    mostOverExtractedRows: [...input.rowRows]
      .sort((a, b) => Number(b.extractor_count ?? 0) - Number(a.extractor_count ?? 0))
      .slice(0, 10),
    closestMissingExamples: missingRows
      .filter((row) => row.best_score >= input.args.weakThreshold)
      .sort((a, b) => b.best_score - a.best_score)
      .slice(0, 12),
    notFoundExamples: missingRows
      .filter((row) => row.status === "not_found")
      .slice(0, 12),
  };
}

function bestCandidateScore(item: MemoryLikeItem, candidates: MemoryLikeItem[]): { index: number | null; score: number } {
  let best = { index: null as number | null, score: 0 };
  for (let index = 0; index < candidates.length; index += 1) {
    const score = valueCoverageScore(item, candidates[index]!);
    if (score > best.score) best = { index, score };
  }
  return best;
}

function coverageStatus(score: number, threshold: number, nearThreshold: number, weakThreshold: number): GoldDiagnosis["status"] {
  if (score >= threshold) return "covered";
  if (score >= nearThreshold) return "near_miss";
  if (score >= weakThreshold) return "weak_overlap";
  return "not_found";
}

function extraStatus(score: number, threshold: number, nearThreshold: number, weakThreshold: number): ExtraDiagnosis["status"] {
  if (score >= threshold) return "matched";
  if (score >= nearThreshold) return "near_extra";
  if (score >= weakThreshold) return "weak_extra";
  return "unmatched_extra";
}

function candidateFlags(item: MemoryLikeItem): string[] {
  const value = memoryValue(item);
  const evidence = stringField(item, "evidence") || stringField(item, "source_text") || "";
  const text = `${value} ${evidence}`.toLowerCase();
  const tokens = value.split(/\s+/u).filter(Boolean);
  const flags: string[] = [];
  if (/\b(prefer|prefers|like|likes|dislike|avoid|want|wants|need|needs)\b|喜欢|不喜欢|希望|想要|需要|不要/u.test(text)) flags.push("preference_cue");
  if (/\b(always|usually|normally|by default|from now on|long[- ]term)\b|以后|通常|默认|一直|长期/u.test(text)) flags.push("long_term_cue");
  if (/\b(no longer|instead|rather than|not anymore|stop|don't|do not)\b|不再|而不是|不要再/u.test(text)) flags.push("update_or_negation_cue");
  if (/\b(better than|worse than|rather|prefer .* over)\b|比.*好|更喜欢/u.test(text)) flags.push("comparison_cue");
  if (/\b(works|good|better|wrong|not right|too long|too short)\b|这个很好|不行|更好|太长|太短/u.test(text)) flags.push("feedback_cue");
  if (/\b(step|process|procedure|example|draft|outline|itinerary|chapter|formula|calculation|plagiarism|url)\b|步骤|流程|示例|草稿|大纲/u.test(text)) flags.push("task_process_cue");
  if (/\band\b|;|；|、|, .*,/u.test(value) && tokens.length > 8) flags.push("compound_value");
  if (tokens.length <= 2 || /\b(this|that|thing|stuff|something)\b/u.test(text)) flags.push("vague_value");
  if (!evidence.trim()) flags.push("no_evidence");
  if (languageBucket(value) === "mixed") flags.push("mixed_language");
  return flags.length > 0 ? flags : ["no_obvious_flag"];
}

function languageBucket(value: string): "empty" | "cjk" | "latin" | "mixed" | "other" {
  const compact = value.replace(/\s+/gu, "");
  if (!compact) return "empty";
  const cjk = Array.from(compact.matchAll(/\p{Script=Han}/gu)).length;
  const latin = Array.from(compact.matchAll(/\p{Script=Latin}/gu)).length;
  if (cjk > 0 && latin > 0) return "mixed";
  if (cjk > 0) return "cjk";
  if (latin > 0) return "latin";
  return "other";
}

function extractExtractorItems(trace: JsonObject | undefined): MemoryLikeItem[] {
  const memoryReplay = objectField(trace?.memoryReplay);
  const seed = objectField(memoryReplay?.selectiveSeed);
  return asMemoryItems(seed?.extractedFacts);
}

function objectField(value: unknown): JsonObject | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
}

function stringField(item: MemoryLikeItem, key: string): string {
  const value = item[key];
  return typeof value === "string" ? value : "";
}

function countBy<T>(items: T[], key: (item: T) => string): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const item of items) counts[key(item)] = (counts[key(item)] ?? 0) + 1;
  return counts;
}

function countFlags(flags: string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const flag of flags) counts[flag] = (counts[flag] ?? 0) + 1;
  return counts;
}

function topCounts(counts: Record<string, number>, limit: number): Record<string, number> {
  return Object.fromEntries(Object.entries(counts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, limit));
}

async function readTraces(traceDir: string): Promise<Map<string, JsonObject>> {
  const result = new Map<string, JsonObject>();
  for (const fileName of await readdir(traceDir)) {
    if (!fileName.endsWith(".trace.json")) continue;
    const trace = JSON.parse(await readFile(path.join(traceDir, fileName), "utf8")) as JsonObject;
    const benchmarkId = String(trace.benchmark_id ?? "");
    if (benchmarkId) result.set(benchmarkId, trace);
  }
  return result;
}

async function readJsonl<T>(inputPath: string): Promise<T[]> {
  const raw = await readFile(inputPath, "utf8");
  return raw
    .split(/\r?\n/u)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as T);
}

async function writeJsonl(outputPath: string, records: JsonObject[]): Promise<void> {
  await writeFile(outputPath, `${records.map((record) => JSON.stringify(record)).join("\n")}\n`, "utf8");
}

function parseArgs(argv: string[]): Args {
  const args: Partial<Args> = {
    threshold: 0.45,
    nearThreshold: 0.35,
    weakThreshold: 0.2,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--reference") args.reference = argv[++index];
    else if (arg.startsWith("--reference=")) args.reference = arg.slice("--reference=".length);
    else if (arg === "--trace-dir") args.traceDir = argv[++index];
    else if (arg.startsWith("--trace-dir=")) args.traceDir = arg.slice("--trace-dir=".length);
    else if (arg === "--output-dir") args.outputDir = argv[++index];
    else if (arg.startsWith("--output-dir=")) args.outputDir = arg.slice("--output-dir=".length);
    else if (arg === "--limit") args.limit = Number(argv[++index]);
    else if (arg.startsWith("--limit=")) args.limit = Number(arg.slice("--limit=".length));
    else if (arg === "--threshold") args.threshold = Number(argv[++index]);
    else if (arg.startsWith("--threshold=")) args.threshold = Number(arg.slice("--threshold=".length));
    else if (arg === "--near-threshold") args.nearThreshold = Number(argv[++index]);
    else if (arg.startsWith("--near-threshold=")) args.nearThreshold = Number(arg.slice("--near-threshold=".length));
    else if (arg === "--weak-threshold") args.weakThreshold = Number(argv[++index]);
    else if (arg.startsWith("--weak-threshold=")) args.weakThreshold = Number(arg.slice("--weak-threshold=".length));
  }
  if (!args.reference) throw new Error("Missing required --reference <reference_output.jsonl>.");
  if (!args.traceDir) throw new Error("Missing required --trace-dir <traces>.");
  if (!args.outputDir) throw new Error("Missing required --output-dir <dir>.");
  return args as Args;
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
