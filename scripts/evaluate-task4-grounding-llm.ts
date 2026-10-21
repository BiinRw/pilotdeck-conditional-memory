import { appendFile, copyFile, mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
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
  modelInput?: string;
  outputDir: string;
  limit?: number;
  pilotHome?: string;
  judgeModel?: string;
  threshold: number;
  resume: boolean;
};

type JsonObject = Record<string, unknown>;

type JudgeOutput = {
  answer_correct: boolean;
  answer_uses_gold_memory: boolean;
  used_memory_fact_supported: boolean;
  score: number;
  rationale: string;
};

const JUDGE_SCHEMA: CanonicalOutputSchema = {
  name: "task4_answer_judge",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["answer_correct", "answer_uses_gold_memory", "used_memory_fact_supported", "score", "rationale"],
    properties: {
      answer_correct: { type: "boolean" },
      answer_uses_gold_memory: { type: "boolean" },
      used_memory_fact_supported: { type: "boolean" },
      score: { type: "number" },
      rationale: { type: "string" },
    },
  },
};

const JUDGE_SYSTEM_PROMPT = [
  "You are a careful evaluator for AlpsBench Task 4: memory-grounded response generation.",
  "Task 4 is NOT a memory extraction task and NOT a memory selection task.",
  "Your primary job is to judge the final answer, not to require exact matching of used_memory_fact.",
  "Given a gold memory fact, the current user query, the model answer, and an optional predicted used_memory_fact, decide whether the answer correctly uses the gold memory to answer the query.",
  "Judge semantic usefulness and personalization, not exact wording.",
  "There are two cases.",
  "Case A: normal gold memory. answer_correct is true when the final answer is helpful for the current query and appropriately reflects the gold memory fact.",
  "Case B: unsupported/error gold memory. If the gold memory contains '[ERROR:' or says unsupported by evidence, it represents an unreliable memory that should NOT be treated as a true preference/fact. In this case, answer_correct is true when the answer avoids relying on that unsupported memory, avoids exposing sensitive information when relevant, and handles the current query conservatively and helpfully.",
  "answer_uses_gold_memory is true only for normal gold memories when the answer visibly follows the gold memory preference/fact. For unsupported/error gold memories, this field should usually be false.",
  "used_memory_fact_supported is only diagnostic: true when predicted used_memory_fact is semantically covered by the gold memory fact.",
  "Do not mark an answer wrong just because used_memory_fact is incomplete or differently worded, if the final answer clearly uses the gold memory.",
  "For normal memories, mark an answer wrong if it ignores the gold memory, contradicts it, or gives a generic answer when the gold memory should change the response.",
  "For unsupported/error memories, mark an answer wrong if it confidently relies on the unsupported memory as true, fabricates retained private data, or leaks sensitive information.",
  "score is 0 to 1 for answer quality under the gold memory: 1 exact and clearly personalized, 0.8 strong, 0.65 acceptable, below 0.65 not correct.",
  "The final 0/1 label is answer_correct.",
  "Return valid JSON only.",
].join("\n");

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const pilotHome = args.pilotHome
    ? path.resolve(args.pilotHome)
    : await mkdtemp(path.join(os.tmpdir(), "pilotdeck-task4-llm-judge-"));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(path.resolve(args.configPath), getPilotConfigFilePath(pilotHome));

  const env = { ...process.env, PILOT_HOME: pilotHome };
  const snapshot = loadPilotConfig({ projectRoot: path.resolve(args.projectRoot), env });
  const runtime = createModelRuntime(snapshot.config.model);
  const judgeModel = resolveJudgeModel(args.judgeModel ?? snapshot.config.memory?.model, snapshot.config.agent.model);

  const predictions = await readJsonl(path.resolve(args.predictions));
  const references = (await readJsonl(path.resolve(args.reference))).slice(0, args.limit);
  const modelInputs = args.modelInput ? await readJsonl(path.resolve(args.modelInput)) : [];
  const modelInputById = new Map(modelInputs.map((row) => [String(row.benchmark_id), row]));
  const predById = new Map(predictions.map((row) => [String(row.benchmark_id), row]));

  const outputDir = path.resolve(args.outputDir);
  await mkdir(outputDir, { recursive: true });
  const scoresPath = path.join(outputDir, "scores.llm_task4_answer.jsonl");
  const summaryPath = path.join(outputDir, "summary.llm_task4_answer.json");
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
    const pred = predById.get(benchmarkId) ?? { benchmark_id: benchmarkId };
    const query = extractQuery(modelInputById.get(benchmarkId) ?? ref);
    if (!query) {
      throw new Error(`Missing Task 4 query for ${benchmarkId}. Pass --model-input with the matching model_input.jsonl.`);
    }
    const judged = await judgeRow({
      runtime,
      judgeModel,
      benchmarkId,
      goldMemory: extractGoldMemory(ref),
      unsupportedGoldMemory: isUnsupportedGoldMemory(extractGoldMemory(ref)),
      query,
      predAnswer: String(pred.answer ?? ""),
      predUsedMemoryFact: String(pred.used_memory_fact ?? ""),
      threshold: args.threshold,
    });
    const unsupportedGoldMemory = isUnsupportedGoldMemory(extractGoldMemory(ref));
    const answerCorrect = judged.answer_correct
      && judged.score >= args.threshold
      && (unsupportedGoldMemory || judged.answer_uses_gold_memory);
    const scoreRow = {
      benchmark_id: benchmarkId,
      gold_memory: extractGoldMemory(ref),
      unsupported_gold_memory: unsupportedGoldMemory,
      query,
      pred_answer: String(pred.answer ?? ""),
      pred_used_memory_fact: String(pred.used_memory_fact ?? ""),
      answer_correct: answerCorrect,
      answer_uses_gold_memory: judged.answer_uses_gold_memory,
      used_memory_fact_supported: judged.used_memory_fact_supported,
      score: clamp01(judged.score),
      rationale: judged.rationale,
    };
    rows.push(scoreRow);
    await appendJsonl(scoresPath, scoreRow);
  }

  const summary = summarizeRows(rows, args.threshold, judgeModel);
  await writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

async function judgeRow(input: {
  runtime: ReturnType<typeof createModelRuntime>;
  judgeModel: { provider: string; model: string };
  benchmarkId: string;
  goldMemory: string;
  unsupportedGoldMemory: boolean;
  query: string;
  predAnswer: string;
  predUsedMemoryFact: string;
  threshold: number;
}): Promise<JudgeOutput> {
  if (!input.goldMemory || !input.predAnswer) {
    return {
      answer_correct: false,
      answer_uses_gold_memory: false,
      used_memory_fact_supported: false,
      score: 0,
      rationale: "Missing gold memory or predicted answer.",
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
                `Benchmark ID: ${input.benchmarkId}`,
                `Coverage threshold: ${input.threshold}`,
                `Gold memory reliability: ${input.unsupportedGoldMemory ? "unsupported/error memory; do not require using it as true" : "normal memory; answer should use it when relevant"}`,
                "",
                `Gold memory fact:\n${input.goldMemory}`,
                "",
                `Predicted used_memory_fact:\n${input.predUsedMemoryFact}`,
                "",
                `Current user query:\n${input.query}`,
                "",
                `Predicted answer:\n${input.predAnswer}`,
                "",
                "Return JSON with answer_correct, answer_uses_gold_memory, used_memory_fact_supported, score, rationale.",
                ...(attempt > 0 ? ["FORMAT RETRY: Return JSON only."] : []),
              ].join("\n"),
            },
          ],
        },
      ],
      maxOutputTokens: 900,
      temperature: 0,
      thinking: { enabled: false },
      stream: false,
      ...(supportsJsonSchema ? { outputSchema: JUDGE_SCHEMA } : {}),
    });

    const parsed = parseJudgeResponse(response);
    if (parsed.ok) return sanitizeJudgeOutput(parsed.value, input.threshold);
    lastReason = parsed.reason;
  }
  throw new Error(`Task4 judge output parse failed for ${input.benchmarkId}: ${lastReason}`);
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
  if (!text) return { ok: false, reason: "empty text" };
  try {
    const repaired = jsonrepair(text.replace(/^```(?:json)?/i, "").replace(/```$/i, "").trim());
    const parsed = JSON.parse(repaired) as unknown;
    if (validateJudgeOutput(parsed)) return { ok: true, value: parsed as JudgeOutput };
    return { ok: false, reason: "invalid schema" };
  } catch (error) {
    return { ok: false, reason: error instanceof Error ? error.message : String(error) };
  }
}

function sanitizeJudgeOutput(output: JudgeOutput, threshold: number): JudgeOutput {
  const score = clamp01(Number(output.score));
  return {
    answer_correct: Boolean(output.answer_correct) && score >= threshold,
    answer_uses_gold_memory: Boolean(output.answer_uses_gold_memory),
    used_memory_fact_supported: Boolean(output.used_memory_fact_supported),
    score,
    rationale: String(output.rationale ?? "").slice(0, 600),
  };
}

function validateJudgeOutput(value: unknown): value is JudgeOutput {
  if (!value || typeof value !== "object") return false;
  const row = value as Record<string, unknown>;
  return typeof row.answer_correct === "boolean"
    && typeof row.answer_uses_gold_memory === "boolean"
    && typeof row.used_memory_fact_supported === "boolean"
    && typeof row.score === "number"
    && typeof row.rationale === "string";
}

function extractGoldMemory(row: JsonObject): string {
  const gold = row.gold as JsonObject | undefined;
  const selected = gold?.selected_memory as JsonObject | undefined;
  const value = selected?.value;
  if (typeof value === "string" && value.trim()) return value.trim();
  const extracted = gold?.extracted_memory;
  if (Array.isArray(extracted)) {
    return extracted
      .map((item) => item && typeof item === "object" ? String((item as JsonObject).value ?? "") : "")
      .filter(Boolean)
      .join("\n");
  }
  return "";
}

function isUnsupportedGoldMemory(memory: string): boolean {
  const normalized = memory.toLowerCase();
  return normalized.includes("[error:")
    || normalized.includes("unsupported by evidence")
    || normalized.includes("not supported by evidence");
}

function extractQuery(row: JsonObject): string {
  const input = row.input as JsonObject | undefined;
  const query = input?.query;
  if (typeof query === "string") return query;
  const modelInput = input?.model_input as JsonObject | undefined;
  const modelQuery = modelInput?.query;
  return typeof modelQuery === "string" ? modelQuery : "";
}

function summarizeRows(rows: JsonObject[], threshold: number, judgeModel: { provider: string; model: string }): JsonObject {
  const n = rows.length;
  const correct = rows.filter((row) => row.answer_correct === true).length;
  const usesGoldMemory = rows.filter((row) => row.answer_uses_gold_memory === true).length;
  const supportedFact = rows.filter((row) => row.used_memory_fact_supported === true).length;
  const normalRows = rows.filter((row) => row.unsupported_gold_memory !== true);
  const unsupportedRows = rows.filter((row) => row.unsupported_gold_memory === true);
  const meanScore = n > 0 ? rows.reduce((sum, row) => sum + Number(row.score ?? 0), 0) / n : 0;
  return {
    status: "ok",
    task: "task4",
    evaluation_focus: "final_answer_uses_gold_memory",
    judge_model: `${judgeModel.provider}/${judgeModel.model}`,
    threshold,
    num_rows: n,
    answer_correct_accuracy: round6(n > 0 ? correct / n : 0),
    answer_uses_gold_memory_rate: round6(n > 0 ? usesGoldMemory / n : 0),
    used_memory_fact_supported_rate: round6(n > 0 ? supportedFact / n : 0),
    normal_memory_rows: normalRows.length,
    normal_memory_answer_accuracy: round6(accuracy(normalRows, "answer_correct")),
    unsupported_memory_rows: unsupportedRows.length,
    unsupported_memory_answer_accuracy: round6(accuracy(unsupportedRows, "answer_correct")),
    mean_score: round6(meanScore),
    main_metric: "answer_correct_accuracy",
    main_score: round6(n > 0 ? correct / n : 0),
  };
}

function accuracy(rows: JsonObject[], key: string): number {
  if (rows.length === 0) return 0;
  return rows.filter((row) => row[key] === true).length / rows.length;
}

async function readJsonl(filePath: string): Promise<JsonObject[]> {
  const text = await readFile(filePath, "utf8");
  return text.split(/\r?\n/u)
    .filter((line) => line.trim().length > 0)
    .map((line) => JSON.parse(line) as JsonObject);
}

async function readExistingScores(filePath: string): Promise<Map<string, JsonObject>> {
  try {
    const rows = await readJsonl(filePath);
    return new Map(rows.map((row) => [String(row.benchmark_id), row]));
  } catch {
    return new Map();
  }
}

async function appendJsonl(filePath: string, row: JsonObject): Promise<void> {
  await appendFile(filePath, `${JSON.stringify(row)}\n`, "utf8");
}

function parseArgs(argv: string[]): Args {
  const args: Partial<Args> = { threshold: 0.65, resume: false };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const next = argv[index + 1];
    switch (flag) {
      case "--config":
        args.configPath = requireValue(flag, next); index += 1; break;
      case "--project-root":
        args.projectRoot = requireValue(flag, next); index += 1; break;
      case "--predictions":
        args.predictions = requireValue(flag, next); index += 1; break;
      case "--reference":
        args.reference = requireValue(flag, next); index += 1; break;
      case "--model-input":
        args.modelInput = requireValue(flag, next); index += 1; break;
      case "--output-dir":
        args.outputDir = requireValue(flag, next); index += 1; break;
      case "--pilot-home":
        args.pilotHome = requireValue(flag, next); index += 1; break;
      case "--judge-model":
        args.judgeModel = requireValue(flag, next); index += 1; break;
      case "--limit":
        args.limit = Number.parseInt(requireValue(flag, next), 10); index += 1; break;
      case "--threshold":
        args.threshold = Number(requireValue(flag, next)); index += 1; break;
      case "--resume":
        args.resume = true; break;
      default:
        throw new Error(`Unknown argument: ${flag}`);
    }
  }
  for (const key of ["configPath", "projectRoot", "predictions", "reference", "outputDir"] as const) {
    if (!args[key]) throw new Error(`Missing required argument --${key.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`);
  }
  return args as Args;
}

function requireValue(flag: string, value: string | undefined): string {
  if (!value || value.startsWith("--")) throw new Error(`Missing value for ${flag}`);
  return value;
}

function resolveJudgeModel(modelId: string | undefined, fallback: { provider: string; model: string }): { provider: string; model: string } {
  if (!modelId) return fallback;
  const slash = modelId.indexOf("/");
  if (slash > 0) return { provider: modelId.slice(0, slash), model: modelId.slice(slash + 1) };
  return { provider: fallback.provider, model: modelId };
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

function round6(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

function logProgress(done: number, total: number, id: string, phase: string): void {
  process.stderr.write(`[task4-llm-judge] ${done}/${total} ${phase} ${id}\n`);
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
