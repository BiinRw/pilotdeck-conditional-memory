import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { mapTask1MemoryFactsToItems } from "../src/benchmark/task1Mapping.js";
import {
  asMemoryItems,
  evaluateMemoryStage,
  memoryValue,
  oracleSelectForGoldCoverage,
  round6,
  summarizeStageEvaluations,
  type MemoryLikeItem,
  type StageEvaluation,
} from "../src/benchmark/task1PipelineDiagnostics.js";

type Args = {
  reference: string;
  traceDir: string;
  outputDir: string;
  limit?: number;
  threshold: number;
  maxOutputItems: number;
};

type JsonObject = Record<string, unknown>;

type CandidateBundle = {
  benchmarkId: string;
  rawFacts: MemoryLikeItem[];
  mappedItems: MemoryLikeItem[];
};

type Policy = {
  name: string;
  description: string;
  select: (input: PolicyInput) => MemoryLikeItem[];
};

type PolicyInput = {
  rawFacts: MemoryLikeItem[];
  mappedItems: MemoryLikeItem[];
  goldItems: MemoryLikeItem[];
  threshold: number;
  maxOutputItems: number;
};

const EVALUABLE_LAYERS = new Set(["profile", "preference", "working_context"]);
const PROFILE_PREFERENCE_LAYERS = new Set(["profile", "preference"]);

const POLICIES: Policy[] = [
  {
    name: "raw_extracted",
    description: "Raw fixed LLM extraction facts from trace, before mapping or filtering.",
    select: ({ rawFacts }) => rawFacts,
  },
  {
    name: "mapped_all",
    description: "All raw facts mapped into Task1 memory item schema.",
    select: ({ mappedItems }) => mappedItems,
  },
  {
    name: "mapped_dedup",
    description: "Mapped items with duplicate values removed.",
    select: ({ mappedItems }) => dedupeByValue(mappedItems),
  },
  {
    name: "evaluable_layers",
    description: "Mapped items in profile, preference, or working_context layers.",
    select: ({ mappedItems }) => mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item))),
  },
  {
    name: "evaluable_layers_dedup",
    description: "Evaluable-layer mapped items with duplicate values removed.",
    select: ({ mappedItems }) => dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))),
  },
  {
    name: "profile_preference_only",
    description: "Mapped items only in profile or preference layers.",
    select: ({ mappedItems }) => mappedItems.filter((item) => PROFILE_PREFERENCE_LAYERS.has(layerOf(item))),
  },
  {
    name: "promoted_evaluable",
    description: "Evaluable-layer mapped items not rejected by should_promote=false.",
    select: ({ mappedItems }) =>
      mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)) && item.should_promote !== false),
  },
  {
    name: "high_reuse_evaluable",
    description: "Evaluable-layer mapped items with reusability >= 0.5 when present.",
    select: ({ mappedItems }) =>
      mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)) && numericField(item.reusability, 1) >= 0.5),
  },
  {
    name: "drop_task_topic",
    description: "Evaluable-layer mapped items excluding generic task_topic dimensions.",
    select: ({ mappedItems }) =>
      mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)) && normalize(item.dimension) !== "task_topic"),
  },
  {
    name: "drop_user_goal",
    description: "Evaluable-layer mapped items excluding user_goal source_kind.",
    select: ({ mappedItems }) =>
      mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)) && normalize(item.source_kind) !== "user_goal"),
  },
  {
    name: "score_top4_evaluable",
    description: "Top 4 evaluable-layer mapped items by score and reusability.",
    select: ({ mappedItems }) => topByScore(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item))), 4),
  },
  {
    name: "first_top4_evaluable",
    description: "First 4 deduped evaluable-layer mapped items in extractor order.",
    select: ({ mappedItems }) => dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))).slice(0, 4),
  },
  {
    name: "first_top8_evaluable",
    description: "First 8 deduped evaluable-layer mapped items in extractor order.",
    select: ({ mappedItems }) => dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))).slice(0, 8),
  },
  {
    name: "score_top6_evaluable",
    description: "Top 6 evaluable-layer mapped items by score and reusability.",
    select: ({ mappedItems }) => topByScore(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item))), 6),
  },
  {
    name: "score_top8_evaluable",
    description: "Top 8 evaluable-layer mapped items by score and reusability.",
    select: ({ mappedItems }) => topByScore(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item))), 8),
  },
  {
    name: "layer_round_robin_top4",
    description: "Top 4 by round-robin over profile, preference, and working_context layers.",
    select: ({ mappedItems }) =>
      roundRobinTop(
        dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))),
        4,
        (item) => layerOf(item),
        ["profile", "preference", "working_context"],
      ),
  },
  {
    name: "layer_round_robin_top8",
    description: "Top 8 by round-robin over profile, preference, and working_context layers.",
    select: ({ mappedItems }) =>
      roundRobinTop(
        dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))),
        8,
        (item) => layerOf(item),
        ["profile", "preference", "working_context"],
      ),
  },
  {
    name: "source_diverse_top4",
    description: "Top 4 deduped evaluable candidates diversified by source_kind.",
    select: ({ mappedItems }) =>
      diverseTop(
        dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))),
        4,
        (item) => normalize(item.source_kind) || "unknown",
      ),
  },
  {
    name: "dimension_diverse_top4",
    description: "Top 4 deduped evaluable candidates diversified by memory dimension.",
    select: ({ mappedItems }) =>
      diverseTop(
        dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))),
        4,
        (item) => normalize(item.dimension) || "unknown",
      ),
  },
  {
    name: "layer_source_diverse_top4",
    description: "Top 4 deduped evaluable candidates diversified by layer and source_kind.",
    select: ({ mappedItems }) =>
      diverseTop(
        dedupeByValue(mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item)))),
        4,
        (item) => `${layerOf(item)}:${normalize(item.source_kind) || "unknown"}`,
      ),
  },
  {
    name: "oracle_top4_evaluable",
    description: "Diagnostic upper bound: oracle chooses up to 4 evaluable candidates by gold coverage.",
    select: ({ mappedItems, goldItems, maxOutputItems, threshold }) =>
      oracleSelectForGoldCoverage({
        goldItems,
        candidateItems: mappedItems.filter((item) => EVALUABLE_LAYERS.has(layerOf(item))),
        maxItems: maxOutputItems,
        threshold,
      }),
  },
];

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const references = (await readJsonl<JsonObject>(path.resolve(args.reference))).slice(0, args.limit);
  const traceById = await readTraces(path.resolve(args.traceDir));
  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });

  const fixedRows: JsonObject[] = [];
  const scoreRows: JsonObject[] = [];
  const byPolicy = new Map<string, StageEvaluation[]>();
  const layerRows = new Map<string, StageEvaluation[]>();

  for (const reference of references) {
    const benchmarkId = String(reference.benchmark_id ?? "");
    const gold = objectField(reference.gold) ?? {};
    const goldItems = asMemoryItems(gold.memory_items);
    const trace = traceById.get(benchmarkId);
    const bundle = fixedCandidateBundle(benchmarkId, trace);

    fixedRows.push({
      benchmark_id: benchmarkId,
      raw_fact_count: bundle.rawFacts.length,
      mapped_item_count: bundle.mappedItems.length,
      layer_counts: countBy(bundle.mappedItems, layerOf),
      source_kind_counts: countBy(bundle.mappedItems, (item) => normalize(item.source_kind) || "unknown"),
      raw_facts: bundle.rawFacts,
      mapped_items: bundle.mappedItems,
    });

    for (const policy of POLICIES) {
      const items = policy.select({
        rawFacts: bundle.rawFacts,
        mappedItems: bundle.mappedItems,
        goldItems,
        threshold: args.threshold,
        maxOutputItems: args.maxOutputItems,
      });
      const evaluation = evaluateMemoryStage({
        stage: policy.name,
        goldItems,
        predItems: items,
        threshold: args.threshold,
      });
      scoreRows.push({
        benchmark_id: benchmarkId,
        policy: policy.name,
        description: policy.description,
        ...evaluation,
      });
      const rows = byPolicy.get(policy.name) ?? [];
      rows.push(evaluation);
      byPolicy.set(policy.name, rows);
    }

    const layerGroups = groupBy(bundle.mappedItems, layerOf);
    for (const [layer, items] of layerGroups) {
      const evaluation = evaluateMemoryStage({
        stage: `layer:${layer}`,
        goldItems,
        predItems: items,
        threshold: args.threshold,
      });
      scoreRows.push({
        benchmark_id: benchmarkId,
        policy: `layer:${layer}`,
        description: `Only mapped candidates in memory layer ${layer}.`,
        ...evaluation,
      });
      const rows = layerRows.get(layer) ?? [];
      rows.push(evaluation);
      layerRows.set(layer, rows);
    }
  }

  const policySummaries = [...byPolicy.entries()]
    .map(([policy, rows]) => ({
      ...summarizeStageEvaluations(policy, rows),
      description: POLICIES.find((item) => item.name === policy)?.description ?? "",
    }))
    .sort(compareSummaryRows);
  const layerSummaries = [...layerRows.entries()]
    .map(([layer, rows]) => summarizeStageEvaluations(`layer:${layer}`, rows))
    .sort(compareSummaryRows);

  const summary = {
    metric: "task1_fixed_candidate_policy_ablation",
    referenceRows: references.length,
    traceRows: traceById.size,
    threshold: args.threshold,
    maxOutputItems: args.maxOutputItems,
    note: "All policies are evaluated on fixed candidates already saved in the trace files. No model calls are made.",
    policySummaries,
    layerSummaries,
  };

  await writeJsonl(path.join(outputDir, "fixed_candidates.jsonl"), fixedRows);
  await writeJsonl(path.join(outputDir, "scores.fixed_policy.jsonl"), scoreRows);
  await writeFile(path.join(outputDir, "summary.fixed_policy.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

function fixedCandidateBundle(benchmarkId: string, trace: JsonObject | undefined): CandidateBundle {
  const seed = objectField(objectField(trace?.memoryReplay)?.conditionalSeed)
    ?? objectField(objectField(trace?.memoryReplay)?.selectiveSeed);
  const rawFacts = asMemoryItems(seed?.extractedFacts);
  const mappedItems = mapTask1MemoryFactsToItems(rawFacts);
  return { benchmarkId, rawFacts, mappedItems };
}

function layerOf(item: MemoryLikeItem): string {
  const explicit = normalize(item.memory_layer);
  if (explicit) return explicit;
  const memoryClass = normalize(item.memory_class);
  const dimension = normalize(item.dimension);
  const sourceKind = normalize(item.source_kind);
  const text = `${memoryValue(item)} ${String(item.condition ?? "")} ${String(item.label ?? "")}`.toLowerCase();
  if (sourceKind === "content_to_process" || sourceKind === "assistant_context") return "content_material";
  if (sourceKind === "task_requirement" || normalize(item.memory_scope) === "task_local") return "task_request";
  if (dimension === "identity" || dimension === "relationship" || String(item.label ?? "").startsWith("Personal_Background/")) {
    return "profile";
  }
  if (
    memoryClass === "preference" ||
    sourceKind === "user_preference" ||
    sourceKind === "user_constraint" ||
    /preference|style|format|constraint|requirement|likes?|dislikes?|prefers?|avoid|不要|喜欢|不喜欢/u.test(text)
  ) {
    return "preference";
  }
  return "working_context";
}

function topByScore(items: MemoryLikeItem[], limit: number): MemoryLikeItem[] {
  return dedupeByValue(items)
    .map((item, index) => ({ item, index }))
    .sort(compareScoredItems)
    .slice(0, limit)
    .map(({ item }) => item);
}

function roundRobinTop(
  items: MemoryLikeItem[],
  limit: number,
  keyFn: (item: MemoryLikeItem) => string,
  keyOrder: string[],
): MemoryLikeItem[] {
  const groups = new Map<string, { item: MemoryLikeItem; index: number }[]>();
  for (let index = 0; index < items.length; index += 1) {
    const item = items[index]!;
    const key = keyFn(item) || "unknown";
    const group = groups.get(key) ?? [];
    group.push({ item, index });
    groups.set(key, group);
  }
  for (const group of groups.values()) group.sort(compareScoredItems);

  const selected: MemoryLikeItem[] = [];
  const seen = new Set<MemoryLikeItem>();
  while (selected.length < limit) {
    let changed = false;
    for (const key of keyOrder) {
      const group = groups.get(key) ?? [];
      const next = group.find(({ item }) => !seen.has(item));
      if (!next) continue;
      selected.push(next.item);
      seen.add(next.item);
      changed = true;
      if (selected.length >= limit) break;
    }
    if (!changed) break;
  }
  if (selected.length < limit) {
    const remaining = items
      .map((item, index) => ({ item, index }))
      .filter(({ item }) => !seen.has(item))
      .sort(compareScoredItems)
      .slice(0, limit - selected.length)
      .map(({ item }) => item);
    selected.push(...remaining);
  }
  return selected;
}

function diverseTop(items: MemoryLikeItem[], limit: number, keyFn: (item: MemoryLikeItem) => string): MemoryLikeItem[] {
  const ranked = items.map((item, index) => ({ item, index })).sort(compareScoredItems);
  const selected: MemoryLikeItem[] = [];
  const selectedItems = new Set<MemoryLikeItem>();
  const usedKeys = new Set<string>();
  for (const candidate of ranked) {
    const key = keyFn(candidate.item) || "unknown";
    if (usedKeys.has(key)) continue;
    selected.push(candidate.item);
    selectedItems.add(candidate.item);
    usedKeys.add(key);
    if (selected.length >= limit) return selected;
  }
  for (const candidate of ranked) {
    if (selectedItems.has(candidate.item)) continue;
    selected.push(candidate.item);
    if (selected.length >= limit) break;
  }
  return selected;
}

function compareScoredItems(
  a: { item: MemoryLikeItem; index: number },
  b: { item: MemoryLikeItem; index: number },
): number {
  const aScore = numericField(a.item.score, numericField(a.item.confidence, 0.7));
  const bScore = numericField(b.item.score, numericField(b.item.confidence, 0.7));
  const aReuse = numericField(a.item.reusability, 0.5);
  const bReuse = numericField(b.item.reusability, 0.5);
  return bScore - aScore || bReuse - aReuse || a.index - b.index;
}

function dedupeByValue(items: MemoryLikeItem[]): MemoryLikeItem[] {
  const seen = new Set<string>();
  const result: MemoryLikeItem[] = [];
  for (const item of items) {
    const key = normalize(memoryValue(item));
    if (!key || seen.has(key)) continue;
    seen.add(key);
    result.push(item);
  }
  return result;
}

function compareSummaryRows(a: { microF1: number; microRecall: number; microPrecision: number }, b: { microF1: number; microRecall: number; microPrecision: number }): number {
  return b.microF1 - a.microF1 || b.microRecall - a.microRecall || b.microPrecision - a.microPrecision;
}

function groupBy<T>(items: T[], keyFn: (item: T) => string): Map<string, T[]> {
  const result = new Map<string, T[]>();
  for (const item of items) {
    const key = keyFn(item) || "unknown";
    const group = result.get(key) ?? [];
    group.push(item);
    result.set(key, group);
  }
  return result;
}

function countBy<T>(items: T[], keyFn: (item: T) => string): JsonObject {
  const counts: Record<string, number> = {};
  for (const item of items) {
    const key = keyFn(item) || "unknown";
    counts[key] = (counts[key] ?? 0) + 1;
  }
  return counts;
}

function numericField(value: unknown, fallback: number): number {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function normalize(value: unknown): string {
  return typeof value === "string" ? value.trim().toLowerCase() : "";
}

function objectField(value: unknown): JsonObject | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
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
  if (!args.traceDir) throw new Error("Missing required --trace-dir <dir>.");
  if (!args.outputDir) throw new Error("Missing required --output-dir <dir>.");
  return args as Args;
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
