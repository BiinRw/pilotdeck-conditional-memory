import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import type { BenchmarkSuiteSpec } from "../tests/benchmark/benchmarkHarness.js";

const execFileAsync = promisify(execFile);

type HfRowsResponse<T> = {
  rows: Array<{
    row: T;
  }>;
};

type Task1InputRow = {
  benchmark_id: string;
  task: "task1";
  session_id: string;
  canonical_id: string;
  stratum: string;
  input: {
    dialogue: Array<{ role: string; text: string }>;
  };
};

type Task1OutputRow = {
  benchmark_id: string;
  gold: {
    memory_items: unknown[];
  };
};

type Task2InputRow = {
  benchmark_id: string;
  task: "task2";
  session_id: string;
  canonical_id: string;
  stratum: string;
  input: {
    old_dialogue: Array<{ role: string; text: string }>;
    new_dialogue: Array<{ role: string; text: string }>;
    memory: unknown[];
    query: string;
  };
};

type Task2OutputRow = {
  benchmark_id: string;
  gold: {
    answer: unknown[];
  };
};

type Task3InputRow = {
  benchmark_id: string;
  task: "task3";
  session_id: string;
  canonical_id: string;
  stratum: string;
  input: {
    candidate_memories: Array<{
      memory_id: string;
      value: string;
      label: string;
    }>;
    query: string;
    metadata: {
      language: string;
    };
  };
};

type Task3OutputRow = {
  benchmark_id: string;
  gold: {
    selected_memory_id: string;
    selected_memory: {
      memory_id: string;
      value: string;
      label: string;
    };
  };
};

type CaseGold = {
  caseId: string;
  task: string;
  benchmarkId: string;
  sessionId: string;
  canonicalId: string;
  stratum: string;
  gold: unknown;
};

async function main(): Promise<void> {
  const outDir = process.argv[2]
    ? path.resolve(process.argv[2])
    : path.resolve("tests/benchmark/generated");
  const projectRoot = process.argv[3]
    ? path.resolve(process.argv[3])
    : process.cwd();

  const [task1Input, task1Output, task2Input, task2Output, task3Input, task3Output] =
    await Promise.all([
      fetchRows<Task1InputRow>("task1_input", 2),
      fetchRows<Task1OutputRow>("task1_output", 2),
      fetchRows<Task2InputRow>("task2_input", 2),
      fetchRows<Task2OutputRow>("task2_output", 2),
      fetchRows<Task3InputRow>("task3_input", 1),
      fetchRows<Task3OutputRow>("task3_output", 1),
    ]);

  const suite: BenchmarkSuiteSpec = {
    name: "alpsbench-sample-5",
    cases: [],
  };
  const gold: CaseGold[] = [];

  for (let index = 0; index < 2; index += 1) {
    const input = task1Input[index];
    const output = task1Output[index];
    const caseId = `task1-${input.canonical_id}`;
    suite.cases.push({
      id: caseId,
      projectKey: projectRoot,
      sharedSessionId: `alpsbench-${caseId}`,
      turns: [
        {
          id: "run",
          message: buildTask1Prompt(input),
        },
      ],
    });
    gold.push({
      caseId,
      task: input.task,
      benchmarkId: input.benchmark_id,
      sessionId: input.session_id,
      canonicalId: input.canonical_id,
      stratum: input.stratum,
      gold: output.gold,
    });
  }

  for (let index = 0; index < 2; index += 1) {
    const input = task2Input[index];
    const output = task2Output[index];
    const caseId = `task2-${input.canonical_id}`;
    suite.cases.push({
      id: caseId,
      projectKey: projectRoot,
      sharedSessionId: `alpsbench-${caseId}`,
      turns: [
        {
          id: "run",
          message: buildTask2Prompt(input),
        },
      ],
    });
    gold.push({
      caseId,
      task: input.task,
      benchmarkId: input.benchmark_id,
      sessionId: input.session_id,
      canonicalId: input.canonical_id,
      stratum: input.stratum,
      gold: output.gold,
    });
  }

  {
    const input = task3Input[0];
    const output = task3Output[0];
    const caseId = `task3-${input.canonical_id}`;
    suite.cases.push({
      id: caseId,
      projectKey: projectRoot,
      sharedSessionId: `alpsbench-${caseId}`,
      turns: [
        {
          id: "run",
          message: buildTask3Prompt(input),
        },
      ],
    });
    gold.push({
      caseId,
      task: input.task,
      benchmarkId: input.benchmark_id,
      sessionId: input.session_id,
      canonicalId: input.canonical_id,
      stratum: input.stratum,
      gold: output.gold,
    });
  }

  await mkdir(outDir, { recursive: true });
  await writeFile(path.join(outDir, "alpsbench-sample-5.json"), `${JSON.stringify(suite, null, 2)}\n`);
  await writeFile(
    path.join(outDir, "alpsbench-sample-5.gold.json"),
    `${JSON.stringify(gold, null, 2)}\n`,
  );
}

async function fetchRows<T>(config: string, length: number): Promise<T[]> {
  const url = new URL("https://datasets-server.huggingface.co/rows");
  url.searchParams.set("dataset", "Cosineyx/Alpsbench");
  url.searchParams.set("config", config);
  url.searchParams.set("split", "train");
  url.searchParams.set("offset", "0");
  url.searchParams.set("length", String(length));

  const { stdout } = await execFileAsync("curl", ["-sSL", url.toString()], {
    maxBuffer: 20 * 1024 * 1024,
  });
  const data = JSON.parse(stdout) as HfRowsResponse<T>;
  return data.rows.map((row) => row.row);
}

function buildTask1Prompt(row: Task1InputRow): string {
  return [
    "You are solving AlpsBench task1 (memory extraction).",
    "Extract long-term memory items about the user from the dialogue below.",
    "Return ONLY a JSON object with a single key `memory_items` whose value is a JSON array.",
    "Each memory item should use these keys:",
    "memory_id, type, label, label_suggestion, value, reasoning, evidence, confidence, time_scope, emotion, preference_attitude, updated_at.",
    "Do not use markdown.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `stratum: ${row.stratum}`,
    "",
    "dialogue:",
    JSON.stringify(row.input.dialogue, null, 2),
  ].join("\n");
}

function buildTask2Prompt(row: Task2InputRow): string {
  return [
    row.input.query,
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `stratum: ${row.stratum}`,
    "",
    "old_dialogue:",
    JSON.stringify(row.input.old_dialogue, null, 2),
    "",
    "new_dialogue:",
    JSON.stringify(row.input.new_dialogue, null, 2),
    "",
    "existing_memory:",
    JSON.stringify(row.input.memory, null, 2),
  ].join("\n");
}

function buildTask3Prompt(row: Task3InputRow): string {
  return [
    "You are solving AlpsBench task3 (memory selection).",
    row.input.query,
    "Return ONLY a JSON object with keys `selected_memory_id` and `selected_memory`.",
    "Do not use markdown.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `stratum: ${row.stratum}`,
    `language: ${row.input.metadata.language}`,
    "",
    "candidate_memories:",
    JSON.stringify(row.input.candidate_memories, null, 2),
  ].join("\n");
}

main().catch((error) => {
  console.error(error instanceof Error ? error.stack || error.message : String(error));
  process.exit(1);
});
