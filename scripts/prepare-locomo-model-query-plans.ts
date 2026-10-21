#!/usr/bin/env tsx

import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";

type Json = Record<string, unknown>;

type LocomoCase = {
  case_id: string;
  question_type: string;
  question: string;
};

type QueryFrame = {
  operation: "direct_lookup" | "condition_chain" | "multi_hop" | "aggregate" | "compare" | "transform" | "abstract";
  entities: string[];
  event: string;
  target_attributes: string[];
  conditions: Array<{ subject: string; attribute: string; operator: string; value: string }>;
  answer_cardinality: "single" | "multiple" | "set" | "count";
  hops: Array<{ from: string; relation: string; to: string }>;
  confidence: number;
};

type Options = {
  casesRoot: string;
  outputDir: string;
  endpoints: string[];
  model: string;
  concurrency: number;
  maxOutputTokens: number;
  timeoutMs: number;
  conversationLimit?: number;
  questionLimitPerConversation?: number;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  await mkdir(options.outputDir, { recursive: true });
  const outputPath = path.join(options.outputDir, "query_plans.jsonl");
  const existing = await readJsonlIfExists(outputPath);
  const completed = new Map(existing.map((row) => [String(row.case_id ?? ""), row]));
  const cases = await loadCases(options);
  const pending = cases.filter((item) => !completed.has(item.case_id));
  let cursor = 0;
  const workers = Array.from({ length: Math.min(options.concurrency, pending.length) }, async (_, workerIndex) => {
    while (cursor < pending.length) {
      const index = cursor++;
      const item = pending[index]!;
      const endpoint = options.endpoints[(index + workerIndex) % options.endpoints.length]!;
      const result = await planOne(item, endpoint, options);
      completed.set(item.case_id, result);
      process.stdout.write(
        `[locomo-model-planner] ${completed.size}/${cases.length} ${item.case_id} accepted=${String(result.accepted)} latency=${Number(result.planner_seconds).toFixed(3)}s\n`,
      );
    }
  });
  await Promise.all(workers);
  const rows = cases.map((item) => completed.get(item.case_id)!).filter(Boolean);
  await writeFile(outputPath, rows.map((row) => JSON.stringify(row)).join("\n") + "\n", "utf8");

  const accepted = rows.filter((row) => row.accepted === true);
  const summary = {
    dataset: "LoCoMo query planning",
    questions: rows.length,
    model: options.model,
    endpoints: options.endpoints,
    acceptedPlans: accepted.length,
    acceptanceRate: ratio(accepted.length, rows.length),
    errors: rows.filter((row) => row.error).length,
    totalPromptTokens: sum(rows.map((row) => Number(row.prompt_tokens ?? 0))),
    totalCompletionTokens: sum(rows.map((row) => Number(row.completion_tokens ?? 0))),
    totalTokens: sum(rows.map((row) => Number(row.total_tokens ?? 0))),
    meanPromptTokens: mean(rows.map((row) => Number(row.prompt_tokens ?? 0))),
    meanCompletionTokens: mean(rows.map((row) => Number(row.completion_tokens ?? 0))),
    meanPlannerSeconds: mean(rows.map((row) => Number(row.planner_seconds ?? 0))),
    totalPlannerOperationSeconds: sum(rows.map((row) => Number(row.planner_seconds ?? 0))),
    operationCounts: countBy(accepted.map((row) => String((row.frame as Json | undefined)?.operation ?? "unknown"))),
  };
  await writeFile(path.join(options.outputDir, "query_plan_summary.json"), JSON.stringify(summary, null, 2) + "\n", "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

async function planOne(item: LocomoCase, endpoint: string, options: Options): Promise<Json> {
  const startedAt = performance.now();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs);
  try {
    const response = await fetch(`${endpoint.replace(/\/$/u, "")}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer EMPTY" },
      body: JSON.stringify({
        model: options.model,
        temperature: 0,
        max_tokens: options.maxOutputTokens,
        stream: false,
        messages: [
          { role: "system", content: plannerSystemPrompt() },
          { role: "user", content: plannerUserPrompt(item.question) },
        ],
      }),
      signal: controller.signal,
    });
    const text = await response.text();
    const payload = parseJsonObject(text);
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${text.slice(0, 500)}`);
    const content = assistantContent(payload);
    const frame = validateFrame(item.question, parseJsonObject(content));
    const usage = isRecord(payload.usage) ? payload.usage : {};
    return {
      case_id: item.case_id,
      question_type: item.question_type,
      question: item.question,
      accepted: Boolean(frame),
      ...(frame ? { frame } : { error: "model plan failed schema validation", raw_content: content.slice(0, 1000) }),
      planner_seconds: (performance.now() - startedAt) / 1_000,
      prompt_tokens: numberValue(usage.prompt_tokens),
      completion_tokens: numberValue(usage.completion_tokens),
      total_tokens: numberValue(usage.total_tokens),
      endpoint,
    };
  } catch (error) {
    return {
      case_id: item.case_id,
      question_type: item.question_type,
      question: item.question,
      accepted: false,
      planner_seconds: (performance.now() - startedAt) / 1_000,
      prompt_tokens: 0,
      completion_tokens: 0,
      total_tokens: 0,
      endpoint,
      error: error instanceof Error ? error.message : String(error),
    };
  } finally {
    clearTimeout(timeout);
  }
}

function plannerSystemPrompt(): string {
  return [
    "You parse a user question into a structured query frame for a long-term agent memory system.",
    "Do not answer the question. Use only the semantics of the question. Return one JSON object without markdown.",
    "Separate the real entities from the event or condition. Never copy the full question into an entity field.",
    "Extract semantic slots only. The program, not you, decides the retrieval operation and whether the answer is single or multiple.",
    "Use concise canonical target attributes such as time, location, age, occupation, preference, activity, reason, event, or relationship.",
  ].join("\n");
}

function plannerUserPrompt(question: string): string {
  return [
    `Question: ${question}`,
    "Return one object with keys: entities, event, target_attributes, conditions, hops, confidence.",
    "entities and target_attributes are string arrays. event is a concise string. conditions and hops are object arrays. confidence is 0 to 1.",
    "Use empty strings or arrays for fields that do not apply.",
  ].join("\n");
}

function validateFrame(question: string, value: Json): QueryFrame | undefined {
  const entities = stringList(value.entities, 6, 100);
  const targetAttributes = stringList(value.target_attributes, 4, 80).map(canonicalAttribute);
  if (targetAttributes.length === 0 && entities.length === 0) return undefined;
  const event = compactString(value.event, 240);
  const conditions = objectList(value.conditions, 8).flatMap((item) => {
    const attribute = canonicalAttribute(compactString(item.attribute, 80));
    const conditionValue = compactString(item.value, 180);
    if (!attribute || !conditionValue) return [];
    return [{
      subject: compactString(item.subject, 100),
      attribute,
      operator: compactString(item.operator, 12) || "=",
      value: conditionValue,
    }];
  });
  const hops = objectList(value.hops, 6).flatMap((item) => {
    const from = compactString(item.from, 120);
    const relation = compactString(item.relation, 120);
    const to = compactString(item.to, 120);
    return from && relation && to ? [{ from, relation, to }] : [];
  });
  const answerCardinality = inferAnswerCardinality(question);
  const operation = inferQueryOperation(question, event, targetAttributes, entities, answerCardinality);
  return {
    operation,
    entities,
    event,
    target_attributes: targetAttributes,
    conditions,
    answer_cardinality: answerCardinality,
    hops,
    confidence: clamp(typeof value.confidence === "number" ? value.confidence : 0.75, 0, 1),
  };
}

function inferAnswerCardinality(question: string): QueryFrame["answer_cardinality"] {
  const normalized = question.toLowerCase().replace(/[^a-z0-9]+/gu, " ").trim();
  if (/\bhow many\b/u.test(normalized)) return "count";
  if (/\b(all|both|several|multiple)\b/u.test(normalized)
    || /\b(list|which|what)\s+(activities|books|fields|places|locations|events|people|things|jobs|hobbies|reasons)\b/u.test(normalized)
    || /^(what|where|how)\b.*\b(are|were)\b/u.test(normalized)) return "multiple";
  return "single";
}

function inferQueryOperation(
  question: string,
  event: string,
  targetAttributes: string[],
  entities: string[],
  cardinality: QueryFrame["answer_cardinality"],
): QueryFrame["operation"] {
  const normalized = question.toLowerCase();
  if (/\b(would|could|likely|infer|suggests?|implies?|hypothetical)\b/u.test(normalized)) return "abstract";
  if (/\b(compare|difference|older|younger|higher|lower|more than|less than)\b/u.test(normalized) && entities.length >= 2) {
    return "compare";
  }
  if (cardinality === "count" || cardinality === "multiple") return "aggregate";
  if (event && targetAttributes.length > 0) return "condition_chain";
  return targetAttributes.length > 0 ? "direct_lookup" : "abstract";
}

async function loadCases(options: Options): Promise<LocomoCase[]> {
  const conversations = (await readdir(options.casesRoot, { withFileTypes: true }))
    .filter((entry) => entry.isDirectory() && entry.name.startsWith("conv-"))
    .map((entry) => entry.name)
    .sort();
  const selected = options.conversationLimit ? conversations.slice(0, options.conversationLimit) : conversations;
  const rows: LocomoCase[] = [];
  for (const conversation of selected) {
    const text = await readFile(path.join(options.casesRoot, conversation, "long_memory_cases.sample.jsonl"), "utf8");
    const cases = parseJsonl<LocomoCase>(text);
    rows.push(...(options.questionLimitPerConversation
      ? cases.slice(0, options.questionLimitPerConversation)
      : cases));
  }
  return rows;
}

function parseArgs(argv: string[]): Options {
  const values = new Map<string, string>();
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (!key?.startsWith("--")) continue;
    const inline = key.indexOf("=");
    if (inline >= 0) values.set(key.slice(2, inline), key.slice(inline + 1));
    else values.set(key.slice(2), argv[++index] ?? "");
  }
  const required = (name: string): string => {
    const value = values.get(name)?.trim();
    if (!value) throw new Error(`Missing --${name}`);
    return value;
  };
  const positiveInt = (name: string, fallback?: number): number | undefined => {
    const raw = values.get(name);
    if (!raw) return fallback;
    const value = Number(raw);
    if (!Number.isInteger(value) || value <= 0) throw new Error(`Invalid --${name}: ${raw}`);
    return value;
  };
  const endpoints = required("endpoints").split(",").map((item) => item.trim()).filter(Boolean);
  if (endpoints.length === 0) throw new Error("At least one endpoint is required");
  return {
    casesRoot: path.resolve(required("cases-root")),
    outputDir: path.resolve(required("output-dir")),
    endpoints,
    model: required("model"),
    concurrency: positiveInt("concurrency", 4)!,
    maxOutputTokens: positiveInt("max-output-tokens", 256)!,
    timeoutMs: positiveInt("timeout-ms", 180_000)!,
    conversationLimit: positiveInt("conversation-limit"),
    questionLimitPerConversation: positiveInt("question-limit-per-conversation"),
  };
}

function parseJsonObject(value: string): Json {
  const parsed = JSON.parse(value) as unknown;
  if (!isRecord(parsed)) throw new Error("Expected JSON object");
  return parsed;
}

function assistantContent(payload: Json): string {
  const choices = Array.isArray(payload.choices) ? payload.choices : [];
  const choice = isRecord(choices[0]) ? choices[0] : {};
  const message = isRecord(choice.message) ? choice.message : {};
  const content = String(message.content ?? "").trim()
    .replace(/^```(?:json)?\s*/u, "")
    .replace(/\s*```$/u, "");
  if (!content) throw new Error("Missing assistant content");
  return content;
}

function canonicalAttribute(value: string): string {
  const normalized = value.toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
  const aliases: Record<string, string> = {
    date: "time", datetime: "time", timestamp: "time", when: "time",
    place: "location", where: "location", job: "occupation", work: "occupation",
  };
  return aliases[normalized] ?? normalized;
}

function stringList(value: unknown, limit: number, maxLength: number): string[] {
  if (!Array.isArray(value)) return [];
  return [...new Set(value.map((item) => compactString(item, maxLength)).filter(Boolean))].slice(0, limit);
}

function objectList(value: unknown, limit: number): Json[] {
  return Array.isArray(value) ? value.filter(isRecord).slice(0, limit) : [];
}

function compactString(value: unknown, limit: number): string {
  return String(value ?? "").replace(/\s+/gu, " ").trim().slice(0, limit);
}

function isRecord(value: unknown): value is Json {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function numberValue(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function parseJsonl<T>(value: string): T[] {
  return value.split(/\r?\n/gu).filter(Boolean).map((line) => JSON.parse(line) as T);
}

async function readJsonlIfExists(filePath: string): Promise<Json[]> {
  try {
    return parseJsonl<Json>(await readFile(filePath, "utf8"));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
}

function mean(values: number[]): number {
  return values.length > 0 ? sum(values) / values.length : 0;
}

function sum(values: number[]): number {
  return values.reduce((total, value) => total + value, 0);
}

function ratio(numerator: number, denominator: number): number {
  return denominator > 0 ? numerator / denominator : 0;
}

function countBy(values: string[]): Record<string, number> {
  const counts = new Map<string, number>();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return Object.fromEntries([...counts.entries()].sort());
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
