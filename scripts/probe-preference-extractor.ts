import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { loadPilotConfig } from "../src/pilot/index.js";
import { createModelRuntime } from "../src/model/index.js";
import { PreferenceExtractor } from "../src/context/memory/PreferenceExtractor.js";
import type { PilotAgentModelSelection } from "../src/pilot/config/types.js";
import { installGlobalProxy } from "../src/cli/proxy.js";

installGlobalProxy();

type Args = {
  pilotHome: string;
  projectRoot: string;
  inputJsonl: string;
  output: string;
  limit?: number;
};

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const env = { ...process.env, PILOT_HOME: args.pilotHome };
  const snapshot = loadPilotConfig({ projectRoot: args.projectRoot, env });
  const runtime = createModelRuntime(snapshot.config.model);
  const modelRef = resolveExtractorModel(snapshot.config.memory?.model, snapshot.config.agent.model);
  const extractor = new PreferenceExtractor({
    runtime,
    model: modelRef,
    timeoutMs: 30_000,
    onDebug: (event) => {
      // eslint-disable-next-line no-console
      console.log(`[extractor-debug] ${JSON.stringify(event)}`);
    },
  });

  const rows = await readJsonl(args.inputJsonl);
  const selected = rows.slice(0, args.limit ?? rows.length);
  const results: unknown[] = [];

  for (const row of selected) {
    const input = row.input ?? {};
    const oldDialogue = Array.isArray(input.old_dialogue) ? input.old_dialogue : [];
    const newDialogue = Array.isArray(input.new_dialogue) ? input.new_dialogue : [];
    const merged = [...oldDialogue, ...newDialogue];
    const recentUserTurns = merged
      .filter((m) => m?.role === "user" && typeof m?.text === "string")
      .map((m) => String(m.text).trim())
      .filter(Boolean)
      .slice(-12);
    const recentAssistantTurns = merged
      .filter((m) => m?.role === "assistant" && typeof m?.text === "string")
      .map((m) => String(m.text).trim())
      .filter(Boolean)
      .slice(-8);

    const extracted = await extractor.extract({
      sessionId: row.session_id ?? row.benchmark_id ?? "unknown",
      recentUserTurns,
      recentAssistantTurns,
      currentPreferenceStates: [],
    });

    results.push({
      benchmark_id: row.benchmark_id,
      session_id: row.session_id,
      stratum: row.stratum,
      recent_user_turns: recentUserTurns,
      extracted,
    });
  }

  await mkdir(path.dirname(args.output), { recursive: true });
  await writeFile(args.output, `${JSON.stringify(results, null, 2)}\n`, "utf8");
  // eslint-disable-next-line no-console
  console.log(JSON.stringify({ status: "ok", output: args.output, count: results.length }, null, 2));
}

function resolveExtractorModel(memoryModel: string | undefined, agentModel: PilotAgentModelSelection) {
  if (memoryModel) {
    const [provider, model] = memoryModel.split("/", 2);
    return { provider, model };
  }
  return { provider: agentModel.provider, model: agentModel.model };
}

async function readJsonl(filePath: string): Promise<any[]> {
  const text = await import("node:fs/promises").then((m) => m.readFile(filePath, "utf8"));
  return text
    .split(/\r?\n/u)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

function parseArgs(argv: string[]): Args {
  const out: Partial<Args> = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const value = argv[i + 1];
    if (arg === "--pilot-home") out.pilotHome = value;
    if (arg === "--project-root") out.projectRoot = value;
    if (arg === "--input-jsonl") out.inputJsonl = value;
    if (arg === "--output") out.output = value;
    if (arg === "--limit") out.limit = Number(value);
  }
  if (!out.pilotHome || !out.projectRoot || !out.inputJsonl || !out.output) {
    throw new Error("Missing required args: --pilot-home --project-root --input-jsonl --output");
  }
  return out as Args;
}

main().catch((error) => {
  // eslint-disable-next-line no-console
  console.error(error);
  process.exitCode = 1;
});
