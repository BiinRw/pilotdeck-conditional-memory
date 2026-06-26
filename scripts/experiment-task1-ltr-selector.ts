import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  asMemoryItems,
  evaluateMemoryStage,
  memoryValue,
  oracleSelectForGoldCoverage,
  round6,
  summarizeStageEvaluations,
  valueCoverageScore,
  type MemoryLikeItem,
  type StageEvaluation,
} from "../src/benchmark/task1PipelineDiagnostics.js";

type Args = {
  reference: string;
  predictions: string;
  traceDir: string;
  outputDir: string;
  limit?: number;
  threshold: number;
  partialThreshold: number;
  maxOutputItems: number;
  folds: number;
  epochs: number;
  learningRate: number;
};

type JsonObject = Record<string, unknown>;

type RowExample = {
  benchmarkId: string;
  goldItems: MemoryLikeItem[];
  candidateItems: MemoryLikeItem[];
  finalItems: MemoryLikeItem[];
};

type CandidateExample = {
  item: MemoryLikeItem;
  features: number[];
  relevance: number;
  bestGoldScore: number;
};

type FoldResult = {
  fold: number;
  trainRows: number;
  testRows: number;
  learned: StageEvaluation[];
  current: StageEvaluation[];
  scoreBaseline: StageEvaluation[];
  oracle: StageEvaluation[];
};

const FEATURE_NAMES = [
  "bias",
  "model_score",
  "confidence",
  "candidate_index_norm",
  "value_token_len_norm",
  "value_char_len_norm",
  "evidence_char_len_norm",
  "memory_class_preference",
  "memory_class_primary",
  "memory_class_detail",
  "dimension_preference",
  "dimension_identity",
  "dimension_relationship",
  "dimension_interest",
  "dimension_need",
  "dimension_curiosity",
  "dimension_task_topic",
  "label_personal_background",
  "label_preferences",
  "label_social_relationships",
  "label_thoughts",
  "label_constraints",
  "label_unmapped",
  "type_direct",
  "time_long_term",
  "has_preference_attitude",
  "has_explicit_preference_cue",
  "has_long_term_cue",
  "has_update_or_negation_cue",
  "has_comparison_cue",
  "has_feedback_cue",
  "has_task_process_cue",
  "has_identity_topic",
  "has_location_topic",
  "has_family_topic",
  "has_occupation_topic",
  "has_health_topic",
  "has_creative_topic",
  "has_travel_topic",
  "has_source_evidence",
  "looks_compound",
  "looks_vague",
] as const;

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const references = (await readJsonl<JsonObject>(path.resolve(args.reference))).slice(0, args.limit);
  const predictions = await readJsonl<JsonObject>(path.resolve(args.predictions));
  const predById = new Map(predictions.map((row) => [String(row.benchmark_id ?? ""), row]));
  const traceById = await readTraces(path.resolve(args.traceDir));
  const rows = references
    .map((reference) => buildRow(reference, predById.get(String(reference.benchmark_id ?? "")), traceById.get(String(reference.benchmark_id ?? ""))))
    .filter((row): row is RowExample => row !== undefined && row.candidateItems.length > 0);

  const folds = Math.max(2, Math.min(args.folds, rows.length));
  const foldResults: FoldResult[] = [];
  for (let fold = 0; fold < folds; fold += 1) {
    const testRows = rows.filter((_, index) => index % folds === fold);
    const trainRows = rows.filter((_, index) => index % folds !== fold);
    const model = trainPairwiseRanker(trainRows, args);
    const learned = evaluateSelectorRows("learned_ltr_top4", testRows, (row) =>
      selectLearnedTopK(row, model, args.maxOutputItems, args.threshold, args.partialThreshold),
      args.threshold,
    );
    const current = evaluateSelectorRows("current_final_output", testRows, (row) => row.finalItems, args.threshold);
    const scoreBaseline = evaluateSelectorRows("raw_score_top4", testRows, (row) =>
      selectByRawScore(row.candidateItems, args.maxOutputItems),
      args.threshold,
    );
    const oracle = evaluateSelectorRows("oracle_top4", testRows, (row) =>
      oracleSelectForGoldCoverage({
        goldItems: row.goldItems,
        candidateItems: row.candidateItems,
        maxItems: args.maxOutputItems,
        threshold: args.threshold,
      }),
      args.threshold,
    );
    foldResults.push({
      fold,
      trainRows: trainRows.length,
      testRows: testRows.length,
      learned,
      current,
      scoreBaseline,
      oracle,
    });
  }

  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });
  const summary = summarizeExperiment(foldResults, args);
  await writeFile(path.join(outputDir, "summary.ltr_selector.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  await writeJsonl(path.join(outputDir, "scores.ltr_selector.jsonl"), flattenFoldScores(foldResults));
  await writeFile(path.join(outputDir, "feature_names.json"), `${JSON.stringify([...FEATURE_NAMES], null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

function trainPairwiseRanker(rows: RowExample[], args: Args): number[] {
  const weights = new Array(FEATURE_NAMES.length).fill(0);
  for (let epoch = 0; epoch < args.epochs; epoch += 1) {
    const lr = args.learningRate / Math.sqrt(epoch + 1);
    for (const row of rows) {
      const candidates = buildCandidateExamples(row, args.threshold, args.partialThreshold);
      for (let i = 0; i < candidates.length; i += 1) {
        for (let j = 0; j < candidates.length; j += 1) {
          const better = candidates[i]!;
          const worse = candidates[j]!;
          if (better.relevance <= worse.relevance) continue;
          const diff = subtract(better.features, worse.features);
          const margin = dot(weights, diff);
          const gradientScale = sigmoid(-margin) * Math.max(1, better.relevance - worse.relevance);
          for (let k = 0; k < weights.length; k += 1) {
            weights[k] += lr * (gradientScale * diff[k]! - 0.0005 * weights[k]!);
          }
        }
      }
    }
  }
  return weights;
}

function selectLearnedTopK(
  row: RowExample,
  weights: number[],
  maxItems: number,
  threshold: number,
  partialThreshold: number,
): MemoryLikeItem[] {
  const candidates = buildCandidateExamples(row, threshold, partialThreshold)
    .map((candidate, index) => ({
      item: candidate.item,
      score: dot(weights, candidate.features),
      index,
    }))
    .sort((a, b) => b.score - a.score || a.index - b.index);
  return selectDistinct(candidates, maxItems);
}

function selectByRawScore(items: MemoryLikeItem[], maxItems: number): MemoryLikeItem[] {
  const candidates = items
    .map((item, index) => ({
      item,
      score: numericField(item, "score") || numericField(item, "confidence"),
      index,
    }))
    .sort((a, b) => b.score - a.score || a.index - b.index);
  return selectDistinct(candidates, maxItems);
}

function selectDistinct(candidates: Array<{ item: MemoryLikeItem; score: number; index: number }>, maxItems: number): MemoryLikeItem[] {
  const selected: MemoryLikeItem[] = [];
  const seen = new Set<string>();
  for (const candidate of candidates) {
    if (selected.length >= maxItems) break;
    const key = normalizeForDedupe(memoryValue(candidate.item));
    if (key && seen.has(key)) continue;
    if (key) seen.add(key);
    selected.push(candidate.item);
  }
  return selected;
}

function buildCandidateExamples(row: RowExample, threshold: number, partialThreshold: number): CandidateExample[] {
  return row.candidateItems.map((item, index) => {
    const bestGoldScore = row.goldItems.reduce(
      (best, gold) => Math.max(best, valueCoverageScore(gold, item)),
      0,
    );
    const relevance = bestGoldScore >= threshold ? 2 : bestGoldScore >= partialThreshold ? 1 : 0;
    return {
      item,
      features: featureVector(item, index, row.candidateItems.length),
      relevance,
      bestGoldScore,
    };
  });
}

function featureVector(item: MemoryLikeItem, index: number, total: number): number[] {
  const value = String(memoryValue(item));
  const evidence = String(item.evidence ?? item.source_text ?? "");
  const text = `${value} ${evidence}`.toLowerCase();
  const label = String(item.label ?? item.label_suggestion ?? "").toLowerCase();
  const memoryClass = String(item.memory_class ?? "").toLowerCase();
  const dimension = String(item.dimension ?? "").toLowerCase();
  const type = String(item.type ?? "").toLowerCase();
  const timeScope = String(item.time_scope ?? "").toLowerCase();
  const tokens = value.split(/\s+/u).filter(Boolean);

  return [
    1,
    numericField(item, "score"),
    numericField(item, "confidence"),
    total > 1 ? index / (total - 1) : 0,
    Math.min(1, tokens.length / 24),
    Math.min(1, value.length / 180),
    Math.min(1, evidence.length / 500),
    bool(memoryClass === "preference"),
    bool(memoryClass === "primary_memory"),
    bool(memoryClass === "detail_memory"),
    bool(isPreferenceDimension(dimension)),
    bool(dimension === "identity"),
    bool(dimension === "relationship"),
    bool(dimension === "interest" || dimension === "opinion" || dimension === "habit"),
    bool(dimension === "need"),
    bool(dimension === "curiosity"),
    bool(dimension === "task_topic"),
    bool(label.includes("personal_background")),
    bool(label.includes("preferences")),
    bool(label.includes("social_relationships")),
    bool(label.includes("thoughts")),
    bool(label.includes("constraints")),
    bool(label.includes("unmapped")),
    bool(type === "direct"),
    bool(timeScope === "long_term"),
    bool(Boolean(item.preference_attitude)),
    bool(/\b(prefer|prefers|like|likes|dislike|avoid|want|wants|need|needs)\b|喜欢|不喜欢|希望|想要|需要|不要/u.test(text)),
    bool(/\b(always|usually|normally|by default|from now on|long[- ]term)\b|以后|通常|默认|一直|长期/u.test(text)),
    bool(/\b(no longer|instead|rather than|not anymore|stop|don't|do not)\b|不再|而不是|不要再/u.test(text)),
    bool(/\b(better than|worse than|rather|prefer .* over)\b|比.*好|更喜欢/u.test(text)),
    bool(/\b(works|good|better|wrong|not right|too long|too short)\b|这个很好|不行|更好|太长|太短/u.test(text)),
    bool(/\b(step|process|procedure|example|draft|outline|itinerary|chapter|formula|calculation|plagiarism|url)\b|步骤|流程|示例|草稿|大纲/u.test(text)),
    bool(/\b(name|nationality|born|identity|passport)\b|姓名|国籍|出生/u.test(text)),
    bool(/\b(live|lives|resident|location|address|kabul|chongqing)\b|住在|地址|重庆/u.test(text)),
    bool(/\b(mother|father|child|children|spouse|friend|family|husband|wife)\b|妈妈|母亲|父亲|孩子|朋友|配偶/u.test(text)),
    bool(/\b(work|job|occupation|engineer|teacher|doctor|career)\b|职业|工作|工程师|老师/u.test(text)),
    bool(/\b(health|surgery|disabled|cesarean|diet|inflammation)\b|健康|残疾|手术/u.test(text)),
    bool(/\b(story|character|setting|theme|tone|design|midjourney|art|cartoon)\b|故事|角色|设定|主题|设计|画风/u.test(text)),
    bool(/\b(travel|trip|tourist|subway|metro|budget|destination)\b|旅游|旅行|景点|地铁|预算/u.test(text)),
    bool(evidence.trim().length > 0),
    bool(/\band\b|;|；|、|, .*,/u.test(value) && tokens.length > 8),
    bool(tokens.length <= 2 || /\b(this|that|thing|stuff|something)\b/u.test(text)),
  ];
}

function evaluateSelectorRows(
  stage: string,
  rows: RowExample[],
  select: (row: RowExample) => MemoryLikeItem[],
  threshold: number,
): StageEvaluation[] {
  return rows.map((row) =>
    evaluateMemoryStage({
      stage,
      goldItems: row.goldItems,
      predItems: select(row),
      threshold,
    }),
  );
}

function summarizeExperiment(folds: FoldResult[], args: Args): JsonObject {
  const learned = folds.flatMap((fold) => fold.learned);
  const current = folds.flatMap((fold) => fold.current);
  const scoreBaseline = folds.flatMap((fold) => fold.scoreBaseline);
  const oracle = folds.flatMap((fold) => fold.oracle);
  return {
    metric: "task1_ltr_selector_small_test",
    note: "No LightGBM/XGBoost is installed locally, so this is a dependency-free pairwise linear ranker baseline.",
    threshold: args.threshold,
    partialThreshold: args.partialThreshold,
    maxOutputItems: args.maxOutputItems,
    folds: args.folds,
    epochs: args.epochs,
    learningRate: args.learningRate,
    summaries: [
      summarizeStageEvaluations("current_final_output", current),
      summarizeStageEvaluations("raw_score_top4", scoreBaseline),
      summarizeStageEvaluations("learned_ltr_top4", learned),
      summarizeStageEvaluations("oracle_top4", oracle),
    ],
    deltas: {
      learnedMinusCurrentRecall: round6(summarizeStageEvaluations("learned", learned).microRecall - summarizeStageEvaluations("current", current).microRecall),
      learnedMinusCurrentF1: round6(summarizeStageEvaluations("learned", learned).microF1 - summarizeStageEvaluations("current", current).microF1),
      oracleMinusCurrentRecall: round6(summarizeStageEvaluations("oracle", oracle).microRecall - summarizeStageEvaluations("current", current).microRecall),
    },
  };
}

function flattenFoldScores(folds: FoldResult[]): JsonObject[] {
  return folds.flatMap((fold) => [
    ...fold.current.map((row) => ({ fold: fold.fold, selector: "current_final_output", ...row })),
    ...fold.scoreBaseline.map((row) => ({ fold: fold.fold, selector: "raw_score_top4", ...row })),
    ...fold.learned.map((row) => ({ fold: fold.fold, selector: "learned_ltr_top4", ...row })),
    ...fold.oracle.map((row) => ({ fold: fold.fold, selector: "oracle_top4", ...row })),
  ]);
}

function buildRow(reference: JsonObject, prediction: JsonObject | undefined, trace: JsonObject | undefined): RowExample | undefined {
  const benchmarkId = String(reference.benchmark_id ?? "");
  const gold = objectField(reference.gold);
  const diagnostics = objectField(trace?.predictionDiagnostics);
  const candidateItems = asMemoryItems(diagnostics?.candidateItems);
  if (!benchmarkId || !gold || candidateItems.length === 0) return undefined;
  return {
    benchmarkId,
    goldItems: asMemoryItems(gold.memory_items),
    candidateItems,
    finalItems: asMemoryItems(prediction?.memory_items),
  };
}

function isPreferenceDimension(value: string): boolean {
  return value === "response_style" ||
    value === "language_preference" ||
    value === "format_preference" ||
    value === "wording_preference" ||
    value === "interaction_preference";
}

function objectField(value: unknown): JsonObject | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
}

function numericField(item: MemoryLikeItem, key: string): number {
  const value = Number(item[key] ?? 0);
  return Number.isFinite(value) ? value : 0;
}

function bool(value: boolean): number {
  return value ? 1 : 0;
}

function dot(a: number[], b: number[]): number {
  let value = 0;
  for (let index = 0; index < a.length; index += 1) value += a[index]! * b[index]!;
  return value;
}

function subtract(a: number[], b: number[]): number[] {
  return a.map((value, index) => value - b[index]!);
}

function sigmoid(value: number): number {
  if (value >= 30) return 1;
  if (value <= -30) return 0;
  return 1 / (1 + Math.exp(-value));
}

function normalizeForDedupe(value: string): string {
  return value.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").replace(/\s+/gu, " ").trim();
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
    partialThreshold: 0.35,
    maxOutputItems: 4,
    folds: 5,
    epochs: 80,
    learningRate: 0.035,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--reference") args.reference = argv[++index];
    else if (arg.startsWith("--reference=")) args.reference = arg.slice("--reference=".length);
    else if (arg === "--predictions") args.predictions = argv[++index];
    else if (arg.startsWith("--predictions=")) args.predictions = arg.slice("--predictions=".length);
    else if (arg === "--trace-dir") args.traceDir = argv[++index];
    else if (arg.startsWith("--trace-dir=")) args.traceDir = arg.slice("--trace-dir=".length);
    else if (arg === "--output-dir") args.outputDir = argv[++index];
    else if (arg.startsWith("--output-dir=")) args.outputDir = arg.slice("--output-dir=".length);
    else if (arg === "--limit") args.limit = Number(argv[++index]);
    else if (arg.startsWith("--limit=")) args.limit = Number(arg.slice("--limit=".length));
    else if (arg === "--threshold") args.threshold = Number(argv[++index]);
    else if (arg.startsWith("--threshold=")) args.threshold = Number(arg.slice("--threshold=".length));
    else if (arg === "--partial-threshold") args.partialThreshold = Number(argv[++index]);
    else if (arg.startsWith("--partial-threshold=")) args.partialThreshold = Number(arg.slice("--partial-threshold=".length));
    else if (arg === "--max-output-items") args.maxOutputItems = Number(argv[++index]);
    else if (arg.startsWith("--max-output-items=")) args.maxOutputItems = Number(arg.slice("--max-output-items=".length));
    else if (arg === "--folds") args.folds = Number(argv[++index]);
    else if (arg.startsWith("--folds=")) args.folds = Number(arg.slice("--folds=".length));
    else if (arg === "--epochs") args.epochs = Number(argv[++index]);
    else if (arg.startsWith("--epochs=")) args.epochs = Number(arg.slice("--epochs=".length));
    else if (arg === "--learning-rate") args.learningRate = Number(argv[++index]);
    else if (arg.startsWith("--learning-rate=")) args.learningRate = Number(arg.slice("--learning-rate=".length));
  }
  if (!args.reference) throw new Error("Missing required --reference <reference_output.jsonl>.");
  if (!args.predictions) throw new Error("Missing required --predictions <predictions.jsonl>.");
  if (!args.traceDir) throw new Error("Missing required --trace-dir <traces>.");
  if (!args.outputDir) throw new Error("Missing required --output-dir <dir>.");
  return args as Args;
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
