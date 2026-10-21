import { copyFile, mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { jsonrepair } from "jsonrepair";
import { installGlobalProxy } from "../src/cli/proxy.js";
import { createModelRuntime, extractStructuredOutput, type CanonicalOutputSchema } from "../src/model/index.js";
import { getPilotConfigFilePath, loadPilotConfig } from "../src/pilot/index.js";

installGlobalProxy();

type Args = {
  configPath: string;
  projectRoot: string;
  predictions: string;
  reference: string;
  outputDir: string;
  limit?: number;
  pilotHome?: string;
  judgeModel?: string;
  coverageThreshold: number;
  resume: boolean;
};

type JsonObject = Record<string, unknown>;

type MemoryItem = {
  label?: unknown;
  label_suggestion?: unknown;
  value?: unknown;
  evidence?: unknown;
};

type JudgeDecision = {
  gold_index: number;
  covered: boolean;
  best_pred_index: number | null;
  coverage_score: number;
  rationale: string;
};

type JudgeOutput = {
  decisions: JudgeDecision[];
};

const JUDGE_SCHEMA: CanonicalOutputSchema = {
  name: "task1_value_coverage_judge",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["decisions"],
    properties: {
      decisions: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: ["gold_index", "covered", "best_pred_index", "coverage_score", "rationale"],
          properties: {
            gold_index: { type: "integer" },
            covered: { type: "boolean" },
            best_pred_index: { type: ["integer", "null"] },
            coverage_score: { type: "number" },
            rationale: { type: "string" },
          },
        },
      },
    },
  },
};

const JUDGE_SYSTEM_PROMPT = [
  "You are a careful human-style evaluator for memory extraction.",
  "Your job is to decide whether each gold memory value is semantically covered by any predicted memory value.",
  "Judge meaning coverage, not exact wording.",
  "Ignore label, type, confidence, time_scope, and taxonomy differences except when they help disambiguate a very short value.",
  "A predicted memory covers a gold memory when it preserves the essential user fact, preference, goal, relationship, background, or project detail.",
  "Accept paraphrases, translation differences, minor specificity differences, and fragmented predictions if the essential fact is present in one predicted value.",
  "Do not give credit for a neighboring but different fact, a vague topic, or a prediction that omits the key object/person/constraint/goal.",
  "Use coverage_score from 0 to 1: 1.0 exact meaning, 0.8 strong paraphrase, 0.65 partial but clearly same memory, below 0.65 not covered.",
  "Set covered=true only when coverage_score >= the requested threshold.",
  "Return valid JSON only.",
].join("\n");

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const pilotHome = args.pilotHome
    ? path.resolve(args.pilotHome)
    : await mkdtemp(path.join(os.tmpdir(), "pilotdeck-llm-judge-"));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(path.resolve(args.configPath), getPilotConfigFilePath(pilotHome));

  const env = { ...process.env, PILOT_HOME: pilotHome };
  const snapshot = loadPilotConfig({ projectRoot: path.resolve(args.projectRoot), env });
  const runtime = createModelRuntime(snapshot.config.model);
  const judgeModel = resolveJudgeModel(args.judgeModel ?? snapshot.config.memory?.model, snapshot.config.agent.model);

  const predictions = await readJsonl(path.resolve(args.predictions));
  const references = (await readJsonl(path.resolve(args.reference))).slice(0, args.limit);
  const predById = new Map(predictions.map((row) => [String(row.benchmark_id), row]));

  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });
  const scoresPath = path.join(outputDir, "scores.llm_value_coverage.jsonl");
  const summaryPath = path.join(outputDir, "summary.llm_value_coverage.json");
  const existing = args.resume ? await readExistingScores(scoresPath) : new Map<string, JsonObject>();

  const rows: JsonObject[] = [];
  for (let index = 0; index < references.length; index += 1) {
    const ref = references[index];
    const benchmarkId = String(ref.benchmark_id);
    const cached = existing.get(benchmarkId);
    if (cached) {
      rows.push(cached);
      logProgress(index + 1, references.length, benchmarkId, "resume");
      continue;
    }

    logProgress(index + 1, references.length, benchmarkId, "judge");
    const pred = predById.get(benchmarkId) ?? { benchmark_id: benchmarkId, memory_items: [] };
    const goldItems = asMemoryItems((ref.gold as JsonObject | undefined)?.memory_items);
    const predItems = asMemoryItems(pred.memory_items);
    const judged = await judgeRow({
      runtime,
      judgeModel,
      benchmarkId,
      goldItems,
      predItems,
      coverageThreshold: args.coverageThreshold,
    });
    const scoreRow = scoreJudgeRow({
      benchmarkId,
      goldItems,
      predItems,
      decisions: judged.decisions,
      coverageThreshold: args.coverageThreshold,
    });
    rows.push(scoreRow);
    await appendJsonl(scoresPath, scoreRow);
  }

  const summary = summarizeRows(rows, args.coverageThreshold, judgeModel);
  await writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

async function judgeRow(input: {
  runtime: ReturnType<typeof createModelRuntime>;
  judgeModel: { provider: string; model: string };
  benchmarkId: string;
  goldItems: MemoryItem[];
  predItems: MemoryItem[];
  coverageThreshold: number;
}): Promise<JudgeOutput> {
  if (input.goldItems.length === 0) return { decisions: [] };
  if (input.predItems.length === 0) {
    return {
      decisions: input.goldItems.map((_, index) => ({
        gold_index: index,
        covered: false,
        best_pred_index: null,
        coverage_score: 0,
        rationale: "No predicted memories.",
      })),
    };
  }

  const supportsJsonSchema = input.runtime
    .getCapabilities(input.judgeModel.provider, input.judgeModel.model)
    .supportsJsonSchema;
  let lastReason = "unknown";
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const response = await input.runtime.complete({
      provider: input.judgeModel.provider,
      model: input.judgeModel.model,
      systemPrompt: JUDGE_SYSTEM_PROMPT,
      messages: [
        {
          role: "user",
          content: [
            {
              type: "text",
              text: [
                buildJudgePrompt(input),
                ...(attempt > 0
                  ? ["", "FORMAT RETRY: Return exactly one JSON object with a decisions array. No markdown or explanation outside JSON."]
                  : []),
              ].join("\n"),
            },
          ],
        },
      ],
      maxOutputTokens: 2400,
      temperature: 0,
      thinking: { enabled: false },
      stream: false,
      ...(supportsJsonSchema ? { outputSchema: JUDGE_SCHEMA } : {}),
    });

    const parsed = parseJudgeResponse(response);
    if (parsed.ok) {
      return sanitizeJudgeOutput(parsed.value, input.goldItems.length, input.predItems.length, input.coverageThreshold);
    }
    lastReason = parsed.reason;
  }
  throw new Error(`Judge output parse failed for ${input.benchmarkId}: ${lastReason}`);
}

function parseJudgeResponse(
  response: Awaited<ReturnType<ReturnType<typeof createModelRuntime>["complete"]>>,
): { ok: true; value: JudgeOutput } | { ok: false; reason: string } {
  const structured = extractStructuredOutput(response, { validate: validateJudgeOutput });
  if (structured.ok) return { ok: true, value: structured.value as JudgeOutput };

  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
  const candidates = new Set<string>([text]);
  const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/iu)?.[1];
  const object = text.match(/\{[\s\S]*\}/u)?.[0];
  if (fenced) candidates.add(fenced.trim());
  if (object) candidates.add(object);

  for (const candidate of candidates) {
    if (!candidate) continue;
    for (const source of [candidate, safeJsonRepair(candidate)]) {
      if (!source) continue;
      try {
        const value = JSON.parse(source) as unknown;
        if (validateJudgeOutput(value)) return { ok: true, value: value as JudgeOutput };
      } catch {
        // Try the next representation or retry the model.
      }
    }
  }
  return { ok: false, reason: `${structured.reason}; raw=${compactText(text, 300)}` };
}

function safeJsonRepair(value: string): string | null {
  try {
    return jsonrepair(value);
  } catch {
    return null;
  }
}

function buildJudgePrompt(input: {
  benchmarkId: string;
  goldItems: MemoryItem[];
  predItems: MemoryItem[];
  coverageThreshold: number;
}): string {
  return [
    `benchmark_id: ${input.benchmarkId}`,
    `coverage_threshold: ${input.coverageThreshold}`,
    "",
    "For each gold item, choose the single best predicted item by value meaning.",
    "Set covered=true only if the best predicted value covers the gold value's essential meaning.",
    "Return one decision for every gold_index.",
    'Return exactly: {"decisions":[{"gold_index":0,"covered":true,"best_pred_index":1,"coverage_score":0.8,"rationale":"brief reason"}]}',
    "best_pred_index is the integer index from Predicted memories, or null when no prediction is related.",
    "Every decision must include all five fields: gold_index, covered, best_pred_index, coverage_score, rationale.",
    "",
    "Gold memories:",
    JSON.stringify(input.goldItems.map(renderJudgeItem), null, 2),
    "",
    "Predicted memories:",
    JSON.stringify(input.predItems.map(renderJudgeItem), null, 2),
  ].join("\n");
}

function renderJudgeItem(item: MemoryItem, index: number): JsonObject {
  return {
    index,
    value: String(item.value ?? ""),
    label: String(item.label ?? ""),
    label_suggestion: item.label_suggestion == null ? null : String(item.label_suggestion),
    evidence: compactText(extractEvidenceText(item.evidence), 500),
  };
}

function scoreJudgeRow(input: {
  benchmarkId: string;
  goldItems: MemoryItem[];
  predItems: MemoryItem[];
  decisions: JudgeDecision[];
  coverageThreshold: number;
}): JsonObject {
  const decisionsByGold = new Map(input.decisions.map((decision) => [decision.gold_index, decision]));
  const normalizedDecisions: JudgeDecision[] = [];
  const usedPred = new Set<number>();
  let coveredGold = 0;

  for (let goldIndex = 0; goldIndex < input.goldItems.length; goldIndex += 1) {
    const raw = decisionsByGold.get(goldIndex);
    const decision = normalizeDecision(raw, goldIndex, input.predItems.length, input.coverageThreshold);
    if (decision.covered) {
      coveredGold += 1;
      if (decision.best_pred_index != null) usedPred.add(decision.best_pred_index);
    }
    normalizedDecisions.push(decision);
  }

  const predTotal = input.predItems.length;
  const goldTotal = input.goldItems.length;
  const coveredPred = usedPred.size;
  const precision = predTotal > 0 ? coveredPred / predTotal : 0;
  const recall = goldTotal > 0 ? coveredGold / goldTotal : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return {
    benchmark_id: input.benchmarkId,
    metric: "llm_value_coverage",
    precision: round6(precision),
    recall: round6(recall),
    f1: round6(f1),
    pred_count: predTotal,
    reference_count: goldTotal,
    covered_gold_count: coveredGold,
    covered_pred_count: coveredPred,
    matched_count: coveredGold,
    avg_coverage_score: round6(mean(normalizedDecisions.map((decision) => decision.coverage_score))),
    missing_indices: normalizedDecisions.filter((decision) => !decision.covered).map((decision) => decision.gold_index),
    decisions: normalizedDecisions,
  };
}

function normalizeDecision(
  raw: JudgeDecision | undefined,
  goldIndex: number,
  predCount: number,
  threshold: number,
): JudgeDecision {
  if (!raw) {
    return {
      gold_index: goldIndex,
      covered: false,
      best_pred_index: null,
      coverage_score: 0,
      rationale: "Judge did not return a decision for this gold item.",
    };
  }
  const bestPred = raw.best_pred_index;
  const bestPredIndex = typeof bestPred === "number" && Number.isInteger(bestPred) && bestPred >= 0 && bestPred < predCount
    ? bestPred
    : null;
  const score = clamp01(Number(raw.coverage_score));
  return {
    gold_index: goldIndex,
    covered: score >= threshold && bestPredIndex != null,
    best_pred_index: bestPredIndex,
    coverage_score: score,
    rationale: String(raw.rationale ?? "").slice(0, 500),
  };
}

function summarizeRows(rows: JsonObject[], threshold: number, judgeModel: { provider: string; model: string }): JsonObject {
  const totalCoveredGold = sum(rows.map((row) => Number(row.covered_gold_count ?? row.matched_count ?? 0)));
  const totalCoveredPred = sum(rows.map((row) => Number(row.covered_pred_count ?? row.matched_count ?? 0)));
  const totalPred = sum(rows.map((row) => Number(row.pred_count ?? 0)));
  const totalGold = sum(rows.map((row) => Number(row.reference_count ?? 0)));
  return {
    status: "ok",
    task: "task1",
    metric: "llm_value_coverage",
    judge_model: `${judgeModel.provider}/${judgeModel.model}`,
    num_rows: rows.length,
    coverage_threshold: threshold,
    mean_precision: round6(mean(rows.map((row) => Number(row.precision ?? 0)))),
    mean_recall: round6(mean(rows.map((row) => Number(row.recall ?? 0)))),
    mean_f1: round6(mean(rows.map((row) => Number(row.f1 ?? 0)))),
    mean_coverage_score: round6(mean(rows.map((row) => Number(row.avg_coverage_score ?? 0)))),
    micro_precision: totalPred > 0 ? round6(totalCoveredPred / totalPred) : 0,
    micro_recall: totalGold > 0 ? round6(totalCoveredGold / totalGold) : 0,
    total_matched: totalCoveredGold,
    total_covered_gold: totalCoveredGold,
    total_covered_pred: totalCoveredPred,
    total_pred: totalPred,
    total_gold: totalGold,
  };
}

function validateJudgeOutput(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const decisions = (value as { decisions?: unknown }).decisions;
  if (!Array.isArray(decisions)) return false;
  return decisions.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const record = item as Record<string, unknown>;
    return (
      typeof record.gold_index === "number" &&
      typeof record.covered === "boolean" &&
      (typeof record.best_pred_index === "number" || record.best_pred_index === null) &&
      typeof record.coverage_score === "number" &&
      typeof record.rationale === "string"
    );
  });
}

function sanitizeJudgeOutput(value: JudgeOutput, goldCount: number, predCount: number, threshold: number): JudgeOutput {
  return {
    decisions: value.decisions
      .filter((decision) => Number.isInteger(decision.gold_index) && decision.gold_index >= 0 && decision.gold_index < goldCount)
      .map((decision) => normalizeDecision(decision, decision.gold_index, predCount, threshold)),
  };
}

function resolveJudgeModel(modelRef: string | undefined, agentModel: { provider: string; model: string }): { provider: string; model: string } {
  if (modelRef) {
    const [provider, ...rest] = modelRef.split("/");
    const model = rest.join("/");
    if (provider && model) return { provider, model };
  }
  return { provider: agentModel.provider, model: agentModel.model };
}

function asMemoryItems(value: unknown): MemoryItem[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is MemoryItem => !!item && typeof item === "object" && !Array.isArray(item));
}

function extractEvidenceText(value: unknown): string {
  if (typeof value === "string") return value;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const text = (value as { text?: unknown }).text;
    if (typeof text === "string") return text;
  }
  return "";
}

function compactText(value: string, maxChars: number): string {
  const normalized = value.replace(/\s+/gu, " ").trim();
  if (normalized.length <= maxChars) return normalized;
  return `${normalized.slice(0, Math.floor(maxChars * 0.7)).trimEnd()} ... ${normalized.slice(-Math.floor(maxChars * 0.2)).trimStart()}`;
}

async function readJsonl(filePath: string): Promise<JsonObject[]> {
  const text = await readFile(filePath, "utf8");
  return text
    .split(/\r?\n/u)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as JsonObject);
}

async function appendJsonl(filePath: string, value: unknown): Promise<void> {
  await writeFile(filePath, `${JSON.stringify(value)}\n`, { encoding: "utf8", flag: "a" });
}

async function readExistingScores(filePath: string): Promise<Map<string, JsonObject>> {
  try {
    const rows = await readJsonl(filePath);
    return new Map(rows.map((row) => [String(row.benchmark_id), row]));
  } catch {
    return new Map();
  }
}

function parseArgs(argv: string[]): Args {
  const out: Partial<Args> = {
    coverageThreshold: 0.65,
    resume: false,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    const value = argv[index + 1];
    if (arg === "--config") out.configPath = value;
    else if (arg.startsWith("--config=")) out.configPath = arg.slice("--config=".length);
    else if (arg === "--project-root") out.projectRoot = value;
    else if (arg.startsWith("--project-root=")) out.projectRoot = arg.slice("--project-root=".length);
    else if (arg === "--predictions") out.predictions = value;
    else if (arg.startsWith("--predictions=")) out.predictions = arg.slice("--predictions=".length);
    else if (arg === "--reference") out.reference = value;
    else if (arg.startsWith("--reference=")) out.reference = arg.slice("--reference=".length);
    else if (arg === "--output-dir") out.outputDir = value;
    else if (arg.startsWith("--output-dir=")) out.outputDir = arg.slice("--output-dir=".length);
    else if (arg === "--limit") out.limit = Number(value);
    else if (arg.startsWith("--limit=")) out.limit = Number(arg.slice("--limit=".length));
    else if (arg === "--pilot-home") out.pilotHome = value;
    else if (arg.startsWith("--pilot-home=")) out.pilotHome = arg.slice("--pilot-home=".length);
    else if (arg === "--judge-model") out.judgeModel = value;
    else if (arg.startsWith("--judge-model=")) out.judgeModel = arg.slice("--judge-model=".length);
    else if (arg === "--coverage-threshold") out.coverageThreshold = Number(value);
    else if (arg.startsWith("--coverage-threshold=")) out.coverageThreshold = Number(arg.slice("--coverage-threshold=".length));
    else if (arg === "--resume") out.resume = true;
  }
  if (!out.configPath || !out.projectRoot || !out.predictions || !out.reference || !out.outputDir) {
    throw new Error("Missing required args: --config --project-root --predictions --reference --output-dir");
  }
  const coverageThreshold = Number(out.coverageThreshold);
  if (!Number.isFinite(coverageThreshold) || coverageThreshold < 0 || coverageThreshold > 1) {
    throw new Error("--coverage-threshold must be between 0 and 1");
  }
  out.coverageThreshold = coverageThreshold;
  return out as Args;
}

function logProgress(done: number, total: number, benchmarkId: string, action: string): void {
  process.stderr.write(`[llm-value-coverage] ${done}/${total} ${action} ${benchmarkId}\n`);
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

function sum(values: number[]): number {
  return values.reduce((acc, value) => acc + value, 0);
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return sum(values) / values.length;
}

function round6(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
