import { copyFile, mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { installGlobalProxy } from "../src/cli/proxy.js";
import {
  asMemoryItems,
  evaluateMemoryStage,
  memoryValue,
  round6,
  summarizeStageEvaluations,
  type MemoryLikeItem,
  type StageEvaluation,
} from "../src/benchmark/task1PipelineDiagnostics.js";
import { createModelRuntime, extractStructuredOutput, type CanonicalOutputSchema } from "../src/model/index.js";
import { getPilotConfigFilePath, loadPilotConfig } from "../src/pilot/index.js";

installGlobalProxy();

type Args = {
  configPath: string;
  projectRoot: string;
  reference: string;
  traceDir: string;
  outputDir: string;
  verifierModel?: string;
  pilotHome?: string;
  limit?: number;
  threshold: number;
  resume: boolean;
};

type JsonObject = Record<string, unknown>;

type VerifierDecision = {
  candidate_index: number;
  is_user_memory: boolean;
  scope: "long_term" | "session" | "task_local" | "third_party" | "unclear";
  specificity: "specific" | "broad" | "vague";
  memory_type: "identity" | "preference" | "interest" | "relationship" | "constraint" | "plan" | "skill_or_project" | "task_detail" | "other";
  action: "keep" | "merge" | "session_only" | "ignore";
  confidence: number;
  rationale: string;
};

type VerifierOutput = {
  decisions: VerifierDecision[];
};

type VerifierRow = {
  benchmark_id: string;
  metric: "candidate_verifier_llm";
  candidate_count: number;
  decisions: VerifierDecision[];
  model: string;
};

const CANDIDATE_BATCH_SIZE = 8;

const VERIFIER_SCHEMA: CanonicalOutputSchema = {
  name: "task1_candidate_memory_verifier",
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
          required: [
            "candidate_index",
            "is_user_memory",
            "scope",
            "specificity",
            "memory_type",
            "action",
            "confidence",
            "rationale",
          ],
          properties: {
            candidate_index: { type: "integer" },
            is_user_memory: { type: "boolean" },
            scope: { type: "string", enum: ["long_term", "session", "task_local", "third_party", "unclear"] },
            specificity: { type: "string", enum: ["specific", "broad", "vague"] },
            memory_type: {
              type: "string",
              enum: [
                "identity",
                "preference",
                "interest",
                "relationship",
                "constraint",
                "plan",
                "skill_or_project",
                "task_detail",
                "other",
              ],
            },
            action: { type: "string", enum: ["keep", "merge", "session_only", "ignore"] },
            confidence: { type: "number" },
            rationale: { type: "string" },
          },
        },
      },
    },
  },
};

const VERIFIER_SYSTEM_PROMPT = [
  "You are a conservative verifier for candidate user memories.",
  "You do not create new memories. You only classify existing candidate memories.",
  "Decide whether each candidate is useful as reusable memory for future conversations with this same user.",
  "",
  "Keep candidates that express stable or reusable user information: background, location, occupation, relationships, recurring interests, preferences, constraints, plans, commitments, durable projects, or interaction style.",
  "Session-only candidates are useful within the current task but should not become long-term memory.",
  "Ignore candidates that are task-local instructions, one-off requested outputs, generic topic mentions, assistant process details, third-party role-play facts, unsupported guesses, vague statements, or over-broad summaries.",
  "",
  "Be careful with role-play, fictional characters, case studies, assignments, and business examples: mark third_party or task_local unless the candidate clearly describes the real user.",
  "Prefer specific atomic memories over broad compound statements.",
  "Return one decision for every candidate_index. Return valid JSON only.",
].join("\n");

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const pilotHome = args.pilotHome
    ? path.resolve(args.pilotHome)
    : await mkdtemp(path.join(os.tmpdir(), "pilotdeck-candidate-verifier-"));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(path.resolve(args.configPath), getPilotConfigFilePath(pilotHome));

  const env = { ...process.env, PILOT_HOME: pilotHome };
  const snapshot = loadPilotConfig({ projectRoot: path.resolve(args.projectRoot), env });
  const runtime = createModelRuntime(snapshot.config.model);
  const verifierModel = resolveModel(args.verifierModel ?? snapshot.config.memory?.model, snapshot.config.agent.model);
  const modelLabel = `${verifierModel.provider}/${verifierModel.model}`;

  const references = (await readJsonl<JsonObject>(path.resolve(args.reference))).slice(0, args.limit);
  const traceById = await readTraces(path.resolve(args.traceDir));
  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });
  const rowsPath = path.join(outputDir, "rows.candidate_verifier_llm.jsonl");
  const summaryPath = path.join(outputDir, "summary.candidate_verifier_llm.json");
  const existing = args.resume ? await readExistingRows(rowsPath) : new Map<string, VerifierRow>();

  const verifierRows: VerifierRow[] = [];
  for (let index = 0; index < references.length; index += 1) {
    const reference = references[index]!;
    const benchmarkId = String(reference.benchmark_id ?? "");
    const trace = traceById.get(benchmarkId);
    const candidates = extractExtractorItems(trace);
    const cached = existing.get(benchmarkId);
    if (cached && cached.model === modelLabel) {
      verifierRows.push(cached);
      logProgress(index + 1, references.length, modelLabel, benchmarkId, "resume");
      continue;
    }

    logProgress(index + 1, references.length, modelLabel, benchmarkId, "verify");
    const decisions = candidates.length > 0
      ? await verifyRow({ runtime, model: verifierModel, benchmarkId, candidates })
      : [];
    const row: VerifierRow = {
      benchmark_id: benchmarkId,
      metric: "candidate_verifier_llm",
      candidate_count: candidates.length,
      decisions,
      model: modelLabel,
    };
    verifierRows.push(row);
    await appendJsonl(rowsPath, row);
  }

  const summary = summarizeVerifierRun({
    args,
    modelLabel,
    references,
    traceById,
    verifierRows,
  });
  await writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

async function verifyRow(input: {
  runtime: ReturnType<typeof createModelRuntime>;
  model: { provider: string; model: string };
  benchmarkId: string;
  candidates: MemoryLikeItem[];
}): Promise<VerifierDecision[]> {
  if (input.candidates.length <= CANDIDATE_BATCH_SIZE) {
    return verifyCandidateBatch(input);
  }
  const decisions: VerifierDecision[] = [];
  for (let start = 0; start < input.candidates.length; start += CANDIDATE_BATCH_SIZE) {
    const batch = input.candidates.slice(start, start + CANDIDATE_BATCH_SIZE);
    decisions.push(...await verifyCandidateBatch({ ...input, candidates: batch, indexOffset: start }));
  }
  return sanitizeDecisions(decisions, input.candidates.length);
}

async function verifyCandidateBatch(input: {
  runtime: ReturnType<typeof createModelRuntime>;
  model: { provider: string; model: string };
  benchmarkId: string;
  candidates: MemoryLikeItem[];
  indexOffset?: number;
}): Promise<VerifierDecision[]> {
  const indexOffset = input.indexOffset ?? 0;
  const response = await input.runtime.complete({
    provider: input.model.provider,
    model: input.model.model,
    systemPrompt: VERIFIER_SYSTEM_PROMPT,
    messages: [
      {
        role: "user",
        content: [{ type: "text", text: buildVerifierPrompt(input.benchmarkId, input.candidates, indexOffset) }],
      },
    ],
    maxOutputTokens: 2400,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
    outputSchema: VERIFIER_SCHEMA,
  });

  const parsed = extractStructuredOutput(response, { validate: validateVerifierOutput });
  if (!parsed.ok) {
    throw new Error(`Verifier output parse failed for ${input.benchmarkId}: ${parsed.reason}`);
  }
  return sanitizeDecisions((parsed.value as VerifierOutput).decisions, input.candidates.length + indexOffset, indexOffset);
}

function buildVerifierPrompt(benchmarkId: string, candidates: MemoryLikeItem[], indexOffset: number): string {
  return [
    `benchmark_id: ${benchmarkId}`,
    `candidate_index_offset: ${indexOffset}`,
    "",
    "Classify each candidate memory below.",
    "Do not compare to gold labels. Judge general memory usefulness.",
    "Use action=keep for specific long-term user memory.",
    "Use action=merge for specific long-term memory that is valid but redundant or should be merged with nearby candidates.",
    "Use action=session_only for current-task context that may help only within this session.",
    "Use action=ignore for vague, task-local, third-party, unsupported, or non-user memory.",
    "Keep each rationale under 12 words.",
    "",
    "Candidates:",
    JSON.stringify(candidates.map((item, index) => renderCandidate(item, index + indexOffset)), null, 2),
  ].join("\n");
}

function renderCandidate(item: MemoryLikeItem, index: number): JsonObject {
  return {
    candidate_index: index,
    value: compactText(memoryValue(item), 500),
    memory_class: stringField(item, "memory_class"),
    condition: stringField(item, "condition"),
    dimension: stringField(item, "dimension"),
    source_text: compactText(stringField(item, "source_text") || extractEvidenceText(item.evidence), 600),
    score: numberField(item, "score"),
  };
}

function summarizeVerifierRun(input: {
  args: Args;
  modelLabel: string;
  references: JsonObject[];
  traceById: Map<string, JsonObject>;
  verifierRows: VerifierRow[];
}): JsonObject {
  const rowsById = new Map(input.verifierRows.map((row) => [row.benchmark_id, row]));
  const baselineRows: StageEvaluation[] = [];
  const lenientRows: StageEvaluation[] = [];
  const strictRows: StageEvaluation[] = [];
  const longTermRows: StageEvaluation[] = [];
  const decisionCounts: Record<string, number> = {};
  const scopeCounts: Record<string, number> = {};
  const specificityCounts: Record<string, number> = {};
  const memoryTypeCounts: Record<string, number> = {};

  for (const reference of input.references) {
    const benchmarkId = String(reference.benchmark_id ?? "");
    const goldItems = asMemoryItems(objectField(reference.gold)?.memory_items);
    const candidates = extractExtractorItems(input.traceById.get(benchmarkId));
    const decisions = rowsById.get(benchmarkId)?.decisions ?? [];
    for (const decision of decisions) {
      increment(decisionCounts, decision.action);
      increment(scopeCounts, decision.scope);
      increment(specificityCounts, decision.specificity);
      increment(memoryTypeCounts, decision.memory_type);
    }

    baselineRows.push(evaluateMemoryStage({
      stage: "extractor_all_candidates",
      goldItems,
      predItems: candidates,
      threshold: input.args.threshold,
    }));
    lenientRows.push(evaluateMemoryStage({
      stage: "verifier_lenient_candidates",
      goldItems,
      predItems: selectCandidates(candidates, decisions, "lenient"),
      threshold: input.args.threshold,
    }));
    strictRows.push(evaluateMemoryStage({
      stage: "verifier_strict_candidates",
      goldItems,
      predItems: selectCandidates(candidates, decisions, "strict"),
      threshold: input.args.threshold,
    }));
    longTermRows.push(evaluateMemoryStage({
      stage: "verifier_long_term_candidates",
      goldItems,
      predItems: selectCandidates(candidates, decisions, "long_term"),
      threshold: input.args.threshold,
    }));
  }

  const baseline = summarizeStageEvaluations("extractor_all_candidates", baselineRows);
  const lenient = summarizeStageEvaluations("verifier_lenient_candidates", lenientRows);
  const strict = summarizeStageEvaluations("verifier_strict_candidates", strictRows);
  const longTerm = summarizeStageEvaluations("verifier_long_term_candidates", longTermRows);
  return {
    metric: "task1_candidate_verifier_llm",
    verifier_model: input.modelLabel,
    threshold: input.args.threshold,
    rows: input.references.length,
    summaries: [baseline, lenient, strict, longTerm],
    deltas: {
      lenientPrecisionMinusBaseline: round6(lenient.microPrecision - baseline.microPrecision),
      lenientRecallMinusBaseline: round6(lenient.microRecall - baseline.microRecall),
      strictPrecisionMinusBaseline: round6(strict.microPrecision - baseline.microPrecision),
      strictRecallMinusBaseline: round6(strict.microRecall - baseline.microRecall),
      longTermPrecisionMinusBaseline: round6(longTerm.microPrecision - baseline.microPrecision),
      longTermRecallMinusBaseline: round6(longTerm.microRecall - baseline.microRecall),
    },
    decisionCounts,
    scopeCounts,
    specificityCounts,
    memoryTypeCounts,
  };
}

function selectCandidates(
  candidates: MemoryLikeItem[],
  decisions: VerifierDecision[],
  mode: "lenient" | "strict" | "long_term",
): MemoryLikeItem[] {
  const byIndex = new Map(decisions.map((decision) => [decision.candidate_index, decision]));
  return candidates.filter((_, index) => {
    const decision = byIndex.get(index);
    if (!decision) return false;
    if (mode === "lenient") {
      return decision.is_user_memory && decision.action !== "ignore";
    }
    if (mode === "strict") {
      return (
        decision.is_user_memory &&
        (decision.action === "keep" || decision.action === "merge") &&
        decision.scope !== "task_local" &&
        decision.scope !== "third_party" &&
        decision.specificity !== "vague" &&
        decision.confidence >= 0.5
      );
    }
    return (
      decision.is_user_memory &&
      (decision.action === "keep" || decision.action === "merge") &&
      decision.scope === "long_term" &&
      decision.specificity === "specific" &&
      decision.confidence >= 0.5
    );
  });
}

function validateVerifierOutput(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const decisions = (value as { decisions?: unknown }).decisions;
  if (!Array.isArray(decisions)) return false;
  return decisions.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const row = item as Record<string, unknown>;
    return (
      typeof row.candidate_index === "number" &&
      typeof row.is_user_memory === "boolean" &&
      typeof row.scope === "string" &&
      typeof row.specificity === "string" &&
      typeof row.memory_type === "string" &&
      typeof row.action === "string" &&
      typeof row.confidence === "number" &&
      typeof row.rationale === "string"
    );
  });
}

function sanitizeDecisions(decisions: VerifierDecision[], candidateCount: number, minIndex = 0): VerifierDecision[] {
  const seen = new Set<number>();
  const sanitized: VerifierDecision[] = [];
  for (const decision of decisions) {
    const index = Math.floor(Number(decision.candidate_index));
    if (!Number.isInteger(index) || index < minIndex || index >= candidateCount || seen.has(index)) continue;
    seen.add(index);
    sanitized.push({
      candidate_index: index,
      is_user_memory: Boolean(decision.is_user_memory),
      scope: enumValue(decision.scope, ["long_term", "session", "task_local", "third_party", "unclear"], "unclear"),
      specificity: enumValue(decision.specificity, ["specific", "broad", "vague"], "vague"),
      memory_type: enumValue(
        decision.memory_type,
        ["identity", "preference", "interest", "relationship", "constraint", "plan", "skill_or_project", "task_detail", "other"],
        "other",
      ),
      action: enumValue(decision.action, ["keep", "merge", "session_only", "ignore"], "ignore"),
      confidence: clamp01(Number(decision.confidence)),
      rationale: String(decision.rationale ?? "").slice(0, 500),
    });
  }
  for (let index = minIndex; index < candidateCount; index += 1) {
    if (seen.has(index)) continue;
    sanitized.push({
      candidate_index: index,
      is_user_memory: false,
      scope: "unclear",
      specificity: "vague",
      memory_type: "other",
      action: "ignore",
      confidence: 0,
      rationale: "Verifier did not return this candidate.",
    });
  }
  sanitized.sort((a, b) => a.candidate_index - b.candidate_index);
  return sanitized;
}

function enumValue<T extends string>(value: unknown, allowed: readonly T[], fallback: T): T {
  return allowed.includes(value as T) ? value as T : fallback;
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

function numberField(item: MemoryLikeItem, key: string): number {
  const value = Number(item[key] ?? 0);
  return Number.isFinite(value) ? value : 0;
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
  return `${normalized.slice(0, Math.floor(maxChars * 0.72)).trimEnd()} ... ${normalized.slice(-Math.floor(maxChars * 0.18)).trimStart()}`;
}

function resolveModel(modelRef: string | undefined, agentModel: { provider: string; model: string }): { provider: string; model: string } {
  if (modelRef) {
    const [provider, ...rest] = modelRef.split("/");
    const model = rest.join("/");
    if (provider && model) return { provider, model };
  }
  return { provider: agentModel.provider, model: agentModel.model };
}

function increment(counts: Record<string, number>, key: string): void {
  counts[key] = (counts[key] ?? 0) + 1;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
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

async function appendJsonl(outputPath: string, value: unknown): Promise<void> {
  await writeFile(outputPath, `${JSON.stringify(value)}\n`, { encoding: "utf8", flag: "a" });
}

async function readExistingRows(filePath: string): Promise<Map<string, VerifierRow>> {
  try {
    const rows = await readJsonl<VerifierRow>(filePath);
    return new Map(rows.map((row) => [row.benchmark_id, row]));
  } catch {
    return new Map();
  }
}

function parseArgs(argv: string[]): Args {
  const args: Partial<Args> = {
    threshold: 0.45,
    resume: false,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]!;
    const value = argv[index + 1];
    if (arg === "--config") args.configPath = value;
    else if (arg.startsWith("--config=")) args.configPath = arg.slice("--config=".length);
    else if (arg === "--project-root") args.projectRoot = value;
    else if (arg.startsWith("--project-root=")) args.projectRoot = arg.slice("--project-root=".length);
    else if (arg === "--reference") args.reference = value;
    else if (arg.startsWith("--reference=")) args.reference = arg.slice("--reference=".length);
    else if (arg === "--trace-dir") args.traceDir = value;
    else if (arg.startsWith("--trace-dir=")) args.traceDir = arg.slice("--trace-dir=".length);
    else if (arg === "--output-dir") args.outputDir = value;
    else if (arg.startsWith("--output-dir=")) args.outputDir = arg.slice("--output-dir=".length);
    else if (arg === "--verifier-model") args.verifierModel = value;
    else if (arg.startsWith("--verifier-model=")) args.verifierModel = arg.slice("--verifier-model=".length);
    else if (arg === "--pilot-home") args.pilotHome = value;
    else if (arg.startsWith("--pilot-home=")) args.pilotHome = arg.slice("--pilot-home=".length);
    else if (arg === "--limit") args.limit = Number(value);
    else if (arg.startsWith("--limit=")) args.limit = Number(arg.slice("--limit=".length));
    else if (arg === "--threshold") args.threshold = Number(value);
    else if (arg.startsWith("--threshold=")) args.threshold = Number(arg.slice("--threshold=".length));
    else if (arg === "--resume") args.resume = true;
  }
  if (!args.configPath || !args.projectRoot || !args.reference || !args.traceDir || !args.outputDir) {
    throw new Error("Missing required args: --config --project-root --reference --trace-dir --output-dir");
  }
  return args as Args;
}

function logProgress(done: number, total: number, model: string, benchmarkId: string, action: string): void {
  process.stderr.write(`[candidate-verifier] ${done}/${total} ${action} ${model} ${benchmarkId}\n`);
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
