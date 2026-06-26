import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { installGlobalProxy } from "../src/cli/proxy.js";
import { getPilotConfigFilePath, loadPilotConfig } from "../src/pilot/index.js";
import { createModelRuntime } from "../src/model/index.js";
import { mapTask1MemoryFactsToItems } from "../src/benchmark/task1Mapping.js";
import type { CanonicalModelRequest } from "../src/model/protocol/canonical.js";

installGlobalProxy();

type Args = {
  tracesDir: string;
  output: string;
  mode: "program" | "model";
  configPath?: string;
  projectRoot?: string;
  pilotHome?: string;
  mapperModel?: string;
  limit?: number;
};

type MapperRuntime = ReturnType<typeof createModelRuntime>;

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const traceFiles = (await import("node:fs/promises").then((m) => m.readdir(args.tracesDir)))
    .filter((name) => name.endsWith(".trace.json"))
    .sort()
    .slice(0, args.limit ?? Number.MAX_SAFE_INTEGER);

  let runtime: MapperRuntime | null = null;
  let modelRef: { provider: string; model: string } | null = null;
  if (args.mode === "model") {
    if (!args.configPath || !args.projectRoot || !args.pilotHome) {
      throw new Error("model mode requires --config-path --project-root --pilot-home");
    }
    await mkdir(args.pilotHome, { recursive: true });
    await copyFile(path.resolve(args.configPath), getPilotConfigFilePath(args.pilotHome));
    const env = { ...process.env, PILOT_HOME: args.pilotHome };
    const snapshot = loadPilotConfig({ projectRoot: args.projectRoot, env });
    runtime = createModelRuntime(snapshot.config.model);
    modelRef = resolveModel(args.mapperModel ?? "openai/gpt-4.1-mini");
  }

  const rows: string[] = [];
  for (const [index, fileName] of traceFiles.entries()) {
    const filePath = path.join(args.tracesDir, fileName);
    const trace = JSON.parse(await readFile(filePath, "utf8"));
    const benchmarkId = String(trace.benchmarkId ?? fileName.replace(/\.trace\.json$/u, ""));
    const memoryFacts = extractMemoryFacts(trace);
    const memoryItems = args.mode === "program"
      ? mapTask1MemoryFactsToItems(memoryFacts)
      : await mapWithModel(runtime!, modelRef!, benchmarkId, memoryFacts);
    rows.push(JSON.stringify({ benchmark_id: benchmarkId, memory_items: memoryItems }));
    // eslint-disable-next-line no-console
    console.log(`[remap] ${index + 1}/${traceFiles.length} ${benchmarkId}`);
  }

  await mkdir(path.dirname(args.output), { recursive: true });
  await writeFile(args.output, `${rows.join("\n")}\n`, "utf8");
  // eslint-disable-next-line no-console
  console.log(JSON.stringify({ status: "ok", mode: args.mode, output: args.output, count: rows.length }, null, 2));
}

function parseArgs(argv: string[]): Args {
  const args: Partial<Args> = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const value = argv[i + 1];
    if (arg === "--traces-dir") args.tracesDir = value;
    if (arg === "--output") args.output = value;
    if (arg === "--mode") args.mode = value as Args["mode"];
    if (arg === "--config-path") args.configPath = value;
    if (arg === "--project-root") args.projectRoot = value;
    if (arg === "--pilot-home") args.pilotHome = value;
    if (arg === "--mapper-model") args.mapperModel = value;
    if (arg === "--limit") args.limit = Number(value);
  }
  if (!args.tracesDir || !args.output || !args.mode) {
    throw new Error("Missing required args: --traces-dir --output --mode");
  }
  return args as Args;
}

function resolveModel(spec: string) {
  const [provider, model] = spec.split("/", 2);
  return { provider, model };
}

function extractMemoryFacts(trace: unknown): unknown[] {
  const hits: unknown[][] = [];
  walk(trace, (value) => {
    if (typeof value !== "string") return;
    const parsed = tryParseEmbeddedJson(value);
    if (parsed && Array.isArray((parsed as Record<string, unknown>).memory_facts)) {
      hits.push((parsed as Record<string, unknown>).memory_facts as unknown[]);
    }
  });
  return hits.at(-1) ?? [];
}

function walk(value: unknown, visit: (value: unknown) => void) {
  visit(value);
  if (Array.isArray(value)) {
    for (const item of value) walk(item, visit);
    return;
  }
  if (value && typeof value === "object") {
    for (const nested of Object.values(value as Record<string, unknown>)) walk(nested, visit);
  }
}

function tryParseEmbeddedJson(text: string): unknown | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    return null;
  }
}

async function mapWithModel(
  runtime: MapperRuntime,
  modelRef: { provider: string; model: string },
  benchmarkId: string,
  memoryFacts: unknown[],
): Promise<unknown[]> {
  const prompt = [
    "Map structured Task1 memory facts to AlpsBench memory_items.",
    "Use only the provided facts. Drop weak or task-local facts.",
    "Keep values close to source wording, but make them benchmark-style memory values when needed.",
    "Choose labels from these when appropriate:",
    "UNMAPPED, Preferences/Entertainment, Preferences/Interaction_Preferences, Thoughts/Curiosity, Preferences/Food, Personal_Background/Location, Personal_Background/Family, Constraints_and_Boundaries/Disliked_Topics, Thoughts/Goals/Short_Term, Social_Relationships/Friends, Personal_Background/Identity, Preferences/Reading, Personal_Background/Occupation, Preferences/Travel_Mode, Social_Relationships/Family, Personal_Background/Education, Social_Relationships/Volunteer, States_Experiences/Mental_State, States_Experiences/Past_Experience, Plans/Schedule, Constraints_and_Boundaries/Interaction_Preferences, Preferences/Shopping.",
    "Return only JSON: {\"memory_items\": [...]}",
    "Each memory_item must have: type, label, label_suggestion, value, reasoning, evidence, confidence, time_scope, emotion, preference_attitude.",
    "Use direct for explicit user facts/preferences. Use indirect for inferred curiosity or repeated-pattern interpretation.",
    `benchmark_id: ${benchmarkId}`,
    `memory_facts: ${JSON.stringify(memoryFacts)}`,
  ].join("\n");

  const request: CanonicalModelRequest = {
    provider: modelRef.provider,
    model: modelRef.model,
    messages: [{ role: "user", content: [{ type: "text", text: prompt }] }],
    maxOutputTokens: 1800,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
  };
  const result = await runtime.complete(request, { signal: AbortSignal.timeout(60_000) });
  const text = result.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
  const parsed = tryParseEmbeddedJson(text);
  const items = parsed && Array.isArray((parsed as Record<string, unknown>).memory_items)
    ? (parsed as Record<string, unknown>).memory_items as unknown[]
    : [];
  return items;
}

main().catch((error) => {
  // eslint-disable-next-line no-console
  console.error(error);
  process.exitCode = 1;
});
