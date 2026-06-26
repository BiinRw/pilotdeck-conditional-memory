import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  asMemoryItems,
  evaluateMemoryStage,
  oracleSelectForGoldCoverage,
  round6,
  summarizeStageEvaluations,
  type MemoryLikeItem,
  type StageEvaluation,
} from "../src/benchmark/task1PipelineDiagnostics.js";

type Args = {
  reference: string;
  predictions: string;
  outputDir: string;
  traceDir?: string;
  limit?: number;
  threshold: number;
  maxOutputItems: number;
};

type JsonObject = Record<string, unknown>;

type StageRow = StageEvaluation & {
  benchmark_id: string;
  available: boolean;
  countOnly?: number;
};

type TraceStages = {
  extractor_candidates?: MemoryLikeItem[];
  heuristic_candidates?: MemoryLikeItem[];
  candidate_union?: MemoryLikeItem[];
  admitted_evidence?: MemoryLikeItem[];
  state_entries?: MemoryLikeItem[];
  postprocess_candidates?: MemoryLikeItem[];
  included_layer_candidates?: MemoryLikeItem[];
  excluded_layer_candidates?: MemoryLikeItem[];
  final_trace_output?: MemoryLikeItem[];
  countOnly: Record<string, number>;
  triggerActivated?: boolean;
};

const STAGE_ORDER = [
  "reference_stage1_candidates",
  "extractor_candidates",
  "heuristic_candidates",
  "candidate_union",
  "admitted_evidence",
  "state_entries",
  "postprocess_candidates",
  "included_layer_candidates",
  "excluded_layer_candidates",
  "postprocess_oracle_top4",
  "final_output",
] as const;

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const references = (await readJsonl<JsonObject>(path.resolve(args.reference))).slice(0, args.limit);
  const predictions = await readJsonl<JsonObject>(path.resolve(args.predictions));
  const predById = new Map(predictions.map((row) => [String(row.benchmark_id ?? ""), row]));
  const traceById = args.traceDir ? await readTraces(path.resolve(args.traceDir)) : new Map<string, JsonObject>();

  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });

  const scoreRows: JsonObject[] = [];
  const byStage = new Map<string, StageRow[]>();
  const triggerRows: JsonObject[] = [];

  for (const reference of references) {
    const benchmarkId = String(reference.benchmark_id ?? "");
    const gold = reference.gold && typeof reference.gold === "object" ? reference.gold as JsonObject : {};
    const goldItems = asMemoryItems(gold.memory_items);
    const prediction = predById.get(benchmarkId) ?? { benchmark_id: benchmarkId, memory_items: [] };
    const trace = traceById.get(benchmarkId);
    const traceStages = extractTraceStages(trace);
    const stages = buildStages({
      gold,
      prediction,
      traceStages,
      threshold: args.threshold,
      maxOutputItems: args.maxOutputItems,
    });

    const rowStages: JsonObject[] = [];
    for (const stageName of STAGE_ORDER) {
      const stageItems = stages.get(stageName);
      const countOnly = traceStages.countOnly[stageName];
      if (!stageItems && countOnly == null) continue;
      const evaluation = stageItems
        ? evaluateMemoryStage({
            stage: stageName,
            goldItems,
            predItems: stageItems,
            threshold: args.threshold,
          })
        : emptyStageEvaluation(stageName, goldItems.length, countOnly ?? 0);
      const row: StageRow = {
        benchmark_id: benchmarkId,
        available: Boolean(stageItems),
        ...(countOnly != null && !stageItems ? { countOnly } : {}),
        ...evaluation,
      };
      scoreRows.push(row as unknown as JsonObject);
      rowStages.push(compactStageRow(row));
      const rows = byStage.get(stageName) ?? [];
      rows.push(row);
      byStage.set(stageName, rows);
    }

    triggerRows.push({
      benchmark_id: benchmarkId,
      gold_count: goldItems.length,
      trigger_activated_proxy: Boolean(traceStages.triggerActivated),
    });

    scoreRows.push({
      benchmark_id: benchmarkId,
      metric: "pipeline_row_funnel",
      stages: rowStages,
      selection_loss: selectionLossForRow(rowStages),
    });
  }

  const summary = buildSummary({
    byStage,
    triggerRows,
    threshold: args.threshold,
    maxOutputItems: args.maxOutputItems,
    referenceRows: references.length,
    traceRows: traceById.size,
  });

  await writeJsonl(path.join(outputDir, "scores.pipeline.jsonl"), scoreRows);
  await writeFile(path.join(outputDir, "summary.pipeline.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

function buildStages(input: {
  gold: JsonObject;
  prediction: JsonObject;
  traceStages: TraceStages;
  threshold: number;
  maxOutputItems: number;
}): Map<string, MemoryLikeItem[]> {
  const stages = new Map<string, MemoryLikeItem[]>();
  const referenceStage1 = asMemoryItems(input.gold.memory_stage1_candidates);
  if (referenceStage1.length > 0) stages.set("reference_stage1_candidates", referenceStage1);
  for (const key of [
    "extractor_candidates",
    "heuristic_candidates",
    "candidate_union",
    "admitted_evidence",
    "state_entries",
    "postprocess_candidates",
    "included_layer_candidates",
    "excluded_layer_candidates",
  ] as const) {
    const items = input.traceStages[key];
    if (items && items.length > 0) stages.set(key, items);
  }

  const postprocessCandidates = input.traceStages.postprocess_candidates;
  if (postprocessCandidates && postprocessCandidates.length > 0) {
    const goldItems = asMemoryItems(input.gold.memory_items);
    stages.set(
      "postprocess_oracle_top4",
      oracleSelectForGoldCoverage({
        goldItems,
        candidateItems: postprocessCandidates,
        maxItems: input.maxOutputItems,
        threshold: input.threshold,
      }),
    );
  }

  const finalItems = asMemoryItems(input.prediction.memory_items);
  stages.set("final_output", finalItems);
  return stages;
}

function extractTraceStages(trace: JsonObject | undefined): TraceStages {
  const countOnly: Record<string, number> = {};
  if (!trace) return { countOnly };
  const memoryReplay = objectField(trace.memoryReplay);
  const seed = objectField(memoryReplay?.selectiveSeed) ?? objectField(memoryReplay?.conditionalSeed);
  const predictionDiagnostics = objectField(trace.predictionDiagnostics);

  const extracted = asMemoryItems(seed?.extractedFacts);
  const heuristic = asMemoryItems(seed?.heuristicFacts);
  const seeded = asMemoryItems(seed?.seededFacts);
  const evidence = asMemoryItems(seed?.admittedEvidence);
  const stateEntries = asMemoryItems(seed?.stateEntries);
  const postprocessCandidates = asMemoryItems(predictionDiagnostics?.candidateItems);
  const includedLayerCandidates = asMemoryItems(predictionDiagnostics?.includedLayerItems);
  const excludedLayerCandidates = asMemoryItems(predictionDiagnostics?.excludedLayerItems);
  const finalTrace = asMemoryItems(predictionDiagnostics?.finalItems);

  addCount(countOnly, "extractor_candidates", seed?.extractedFactCount);
  addCount(countOnly, "heuristic_candidates", seed?.heuristicFactCount);
  addCount(countOnly, "candidate_union", seed?.seededFactCount);
  addCount(countOnly, "admitted_evidence", seed?.evidenceCount ?? seed?.eventCount);
  addCount(countOnly, "state_entries", seed?.entryCount ?? seed?.stateCount);
  addCount(countOnly, "postprocess_candidates", predictionDiagnostics?.candidateItemCount);
  addCount(countOnly, "included_layer_candidates", predictionDiagnostics?.includedLayerItemCount);
  addCount(countOnly, "excluded_layer_candidates", predictionDiagnostics?.excludedLayerItemCount);

  return {
    ...(extracted.length > 0 ? { extractor_candidates: extracted } : {}),
    ...(heuristic.length > 0 ? { heuristic_candidates: heuristic } : {}),
    ...(seeded.length > 0 ? { candidate_union: seeded } : {}),
    ...(evidence.length > 0 ? { admitted_evidence: evidence } : {}),
    ...(stateEntries.length > 0 ? { state_entries: stateEntries } : {}),
    ...(postprocessCandidates.length > 0 ? { postprocess_candidates: postprocessCandidates } : {}),
    ...(includedLayerCandidates.length > 0 ? { included_layer_candidates: includedLayerCandidates } : {}),
    ...(excludedLayerCandidates.length > 0 ? { excluded_layer_candidates: excludedLayerCandidates } : {}),
    ...(finalTrace.length > 0 ? { final_trace_output: finalTrace } : {}),
    countOnly,
    triggerActivated: Boolean(seed),
  };
}

function buildSummary(input: {
  byStage: Map<string, StageRow[]>;
  triggerRows: JsonObject[];
  threshold: number;
  maxOutputItems: number;
  referenceRows: number;
  traceRows: number;
}): JsonObject {
  const stageSummaries: JsonObject[] = [];
  for (const stage of STAGE_ORDER) {
    const rows = input.byStage.get(stage) ?? [];
    const availableRows = rows.filter((row) => row.available);
    const countOnlyRows = rows.filter((row) => !row.available && row.countOnly != null);
    if (rows.length === 0) continue;
    if (availableRows.length > 0) {
      stageSummaries.push({
        ...summarizeStageEvaluations(stage, availableRows),
        countOnlyRows: countOnlyRows.length,
        coverageAvailableRows: availableRows.length,
      });
    } else {
      const predTotal = countOnlyRows.reduce((total, row) => total + Number(row.countOnly ?? row.predTotal ?? 0), 0);
      stageSummaries.push({
        stage,
        availableRows: 0,
        coverageAvailableRows: 0,
        countOnlyRows: countOnlyRows.length,
        goldTotal: rows.reduce((total, row) => total + row.goldTotal, 0),
        predTotal,
        coveredGold: null,
        coveredPred: null,
        meanPredCount: round6(countOnlyRows.length > 0 ? predTotal / countOnlyRows.length : 0),
        microPrecision: null,
        microRecall: null,
        microF1: null,
        meanPrecision: null,
        meanRecall: null,
        meanF1: null,
        meanMatchedScore: null,
      });
    }
  }

  const triggerRowsWithGold = input.triggerRows.filter((row) => Number(row.gold_count ?? 0) > 0);
  const triggerActivatedRows = input.triggerRows.filter((row) => row.trigger_activated_proxy);
  const triggerActivatedGoldRows = triggerRowsWithGold.filter((row) => row.trigger_activated_proxy);
  const finalStage = stageSummaries.find((row) => row.stage === "final_output") as JsonObject | undefined;
  const oracleStage = stageSummaries.find((row) => row.stage === "postprocess_oracle_top4") as JsonObject | undefined;
  const selectionLoss = oracleStage && finalStage
    ? Number(oracleStage.microRecall ?? 0) - Number(finalStage.microRecall ?? 0)
    : undefined;

  return {
    metric: "task1_memory_pipeline_diagnostics",
    threshold: input.threshold,
    maxOutputItems: input.maxOutputItems,
    referenceRows: input.referenceRows,
    traceRows: input.traceRows,
    triggerProxy: {
      note: "Task1 replay traces do not expose normal per-turn trigger decisions yet; this proxy means selective seed data exists for the row.",
      rowsWithGold: triggerRowsWithGold.length,
      activatedRows: triggerActivatedRows.length,
      activatedGoldRows: triggerActivatedGoldRows.length,
      activationRecallOnGoldRows: round6(
        triggerRowsWithGold.length > 0 ? triggerActivatedGoldRows.length / triggerRowsWithGold.length : 0,
      ),
    },
    stages: stageSummaries,
    selectionLoss: selectionLoss == null ? null : round6(selectionLoss),
    definitions: {
      extractor_candidates: "LLM replay extractor facts before heuristic merge and admission.",
      heuristic_candidates: "Rule/heuristic facts built from Task1 input.",
      candidate_union: "Deduped extracted + heuristic facts selected for selective-memory seeding.",
      admitted_evidence: "Facts converted into selective-memory evidence records.",
      state_entries: "State-machine-approved profile/task_memory entries after rebuild.",
      postprocess_candidates: "Task1 model/heuristic memory items before final prune/top-k.",
      included_layer_candidates: "Candidates in evaluable memory layers: profile, preference, working_context.",
      excluded_layer_candidates: "Candidates outside evaluable layers, such as task_request, content_material, or noise.",
      postprocess_oracle_top4: "Upper bound from postprocess_candidates if an oracle selected up to maxOutputItems by gold coverage.",
      final_output: "Final predictions memory_items.",
    },
  };
}

function emptyStageEvaluation(stage: string, goldTotal: number, predTotal: number): StageEvaluation {
  return {
    stage,
    goldTotal,
    predTotal,
    coveredGold: 0,
    coveredPred: 0,
    precision: 0,
    recall: 0,
    f1: 0,
    avgMatchedScore: 0,
    matches: [],
    missingGoldIndices: Array.from({ length: goldTotal }, (_, index) => index),
    extraPredIndices: Array.from({ length: predTotal }, (_, index) => index),
  };
}

function compactStageRow(row: StageRow): JsonObject {
  return {
    stage: row.stage,
    available: row.available,
    predTotal: row.predTotal,
    coveredGold: row.coveredGold,
    precision: row.precision,
    recall: row.recall,
    f1: row.f1,
    ...(row.countOnly != null ? { countOnly: row.countOnly } : {}),
  };
}

function selectionLossForRow(stages: JsonObject[]): number | null {
  const oracle = stages.find((stage) => stage.stage === "postprocess_oracle_top4");
  const final = stages.find((stage) => stage.stage === "final_output");
  if (!oracle || !final) return null;
  return round6(Number(oracle.recall ?? 0) - Number(final.recall ?? 0));
}

function objectField(value: unknown): JsonObject | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
}

function addCount(target: Record<string, number>, key: string, value: unknown): void {
  const count = Number(value);
  if (Number.isFinite(count)) target[key] = count;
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
    maxOutputItems: 4,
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
    else if (arg === "--max-output-items") args.maxOutputItems = Number(argv[++index]);
    else if (arg.startsWith("--max-output-items=")) args.maxOutputItems = Number(arg.slice("--max-output-items=".length));
  }
  if (!args.reference) throw new Error("Missing required --reference <reference_output.jsonl>.");
  if (!args.predictions) throw new Error("Missing required --predictions <predictions.jsonl>.");
  if (!args.outputDir) throw new Error("Missing required --output-dir <dir>.");
  return args as Args;
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
