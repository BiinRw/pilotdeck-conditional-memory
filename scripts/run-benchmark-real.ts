import { copyFile, mkdir, mkdtemp, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { createLocalGateway } from "../src/cli/createLocalGateway.js";
import { getPilotConfigFilePath } from "../src/pilot/index.js";
import {
  type BenchmarkSuiteResult,
  loadBenchmarkSuite,
  runBenchmarkSuite,
} from "../tests/benchmark/benchmarkHarness.js";

type CliOptions = {
  configPath: string;
  suitePath: string;
  pilotHome?: string;
  projectRoot?: string;
  outJsonlPath?: string;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const pilotHome = options.pilotHome
    ? path.resolve(options.pilotHome)
    : await mkdtemp(path.join(os.tmpdir(), "pilotdeck-real-benchmark-"));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(path.resolve(options.configPath), getPilotConfigFilePath(pilotHome));
  const suite = await loadBenchmarkSuite(path.resolve(options.suitePath));
  const inferredProjectRoot =
    options.projectRoot
    ?? suite.cases[0]?.projectKey
    ?? process.cwd();

  const { gateway, dispose } = createLocalGateway({
    projectRoot: path.resolve(inferredProjectRoot),
    pilotHome,
    skipDefaultProject: true,
    autoElicitation: true,
    env: {
      ...process.env,
      PILOT_HOME: pilotHome,
    },
  });

  try {
    const result = await runBenchmarkSuite(gateway, suite);
    if (options.outJsonlPath) {
      await writeFile(
        path.resolve(options.outJsonlPath),
        renderJsonl(result),
        "utf8",
      );
    }
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } finally {
    dispose();
  }
}

function parseArgs(argv: string[]): CliOptions {
  const options: Partial<CliOptions> = {};

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--config") {
      options.configPath = argv[++index];
    } else if (arg.startsWith("--config=")) {
      options.configPath = arg.slice("--config=".length);
    } else if (arg === "--suite") {
      options.suitePath = argv[++index];
    } else if (arg.startsWith("--suite=")) {
      options.suitePath = arg.slice("--suite=".length);
    } else if (arg === "--pilot-home") {
      options.pilotHome = argv[++index];
    } else if (arg.startsWith("--pilot-home=")) {
      options.pilotHome = arg.slice("--pilot-home=".length);
    } else if (arg === "--project-root") {
      options.projectRoot = argv[++index];
    } else if (arg.startsWith("--project-root=")) {
      options.projectRoot = arg.slice("--project-root=".length);
    } else if (arg === "--out-jsonl") {
      options.outJsonlPath = argv[++index];
    } else if (arg.startsWith("--out-jsonl=")) {
      options.outJsonlPath = arg.slice("--out-jsonl=".length);
    }
  }

  if (!options.configPath) {
    throw new Error("Missing required --config <path>.");
  }
  if (!options.suitePath) {
    throw new Error("Missing required --suite <path>.");
  }

  return options as CliOptions;
}

function renderJsonl(result: BenchmarkSuiteResult): string {
  const lines: string[] = [];
  for (const benchmarkCase of result.cases) {
    for (const turn of benchmarkCase.turns) {
      lines.push(JSON.stringify({
        suite: result.name,
        caseId: benchmarkCase.id,
        turnId: turn.id,
        sessionId: turn.sessionId,
        assistantText: turn.assistantText,
        thinkingText: turn.thinkingText,
        finishReason: turn.finishReason,
        usage: turn.usage ?? null,
      }));
    }
  }
  return `${lines.join("\n")}\n`;
}

main().catch((error) => {
  console.error(error instanceof Error ? error.stack || error.message : String(error));
  process.exit(1);
});
