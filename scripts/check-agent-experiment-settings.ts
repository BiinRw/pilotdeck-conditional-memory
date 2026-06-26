import { copyFile, mkdir, mkdtemp } from "node:fs/promises";
import { existsSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { createLocalGateway } from "../src/cli/createLocalGateway.js";
import { getPilotConfigFilePath } from "../src/pilot/index.js";
import { createFakeModelRuntime } from "../tests/benchmark/fakeModelRuntime.js";

type SettingName =
  | "agent_only"
  | "retrieval_only"
  | "vanilla_memory"
  | "selective_memory"
  | "conditional_memory"
  | "conditional_memory_turnwise"
  | "oracle_memory";

type SettingCheck = {
  setting: SettingName;
  configPath: string;
  memoryMode: "disabled" | "read_only" | "read_write";
  note?: string;
};

async function main(): Promise<void> {
  const repoRoot = resolveRepoRoot();
  const projectRoot = path.resolve(repoRoot, "..", "AlpsBench");
  const settings: SettingCheck[] = [
    {
      setting: "agent_only",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_agent_only.yaml"),
      memoryMode: "disabled",
    },
    {
      setting: "retrieval_only",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_memory.yaml"),
      memoryMode: "read_only",
    },
    {
      setting: "vanilla_memory",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_memory.yaml"),
      memoryMode: "read_write",
    },
    {
      setting: "selective_memory",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_memory.yaml"),
      memoryMode: "read_write",
      note: "Boot path includes selective profile/task memory wrapper.",
    },
    {
      setting: "conditional_memory",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_memory.yaml"),
      memoryMode: "read_write",
      note: "Boot path includes conditional p|c memory wrapper.",
    },
    {
      setting: "conditional_memory_turnwise",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_memory.yaml"),
      memoryMode: "read_write",
      note: "Boot path includes conditional p|c memory wrapper; task1 seed extracts per user turn.",
    },
    {
      setting: "oracle_memory",
      configPath: path.join(repoRoot, "tests/benchmark/configs/openai_gpt5_mini_memory.yaml"),
      memoryMode: "read_write",
      note: "Boot path only. Oracle routing is not wired yet.",
    },
  ];

  const results = [];
  for (const item of settings) {
    results.push(await runSettingCheck({ ...item, projectRoot }));
  }

  process.stdout.write(`${JSON.stringify({ ok: true, results }, null, 2)}\n`);
}

function resolveRepoRoot(): string {
  const cwd = process.cwd();
  if (existsSync(path.join(cwd, "package.json")) && existsSync(path.join(cwd, "tests/benchmark/configs"))) {
    return cwd;
  }
  return path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
}

async function runSettingCheck(
  item: SettingCheck & { projectRoot: string },
): Promise<{
  setting: SettingName;
  started: boolean;
  completed: boolean;
  eventsSeen: string[];
  assistantText: string;
  note?: string;
}> {
  const pilotHome = await mkdtemp(path.join(os.tmpdir(), `pilotdeck-setting-${item.setting}-`));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(item.configPath, getPilotConfigFilePath(pilotHome));

  const { gateway, dispose } = createLocalGateway({
    pilotHome,
    projectRoot: item.projectRoot,
    skipDefaultProject: true,
    autoElicitation: true,
    memoryMode: item.memoryMode,
    memoryStrategy: item.setting === "selective_memory"
      ? "selective"
      : item.setting === "conditional_memory" || item.setting === "conditional_memory_turnwise"
        ? "conditional"
        : item.setting === "oracle_memory"
          ? "oracle"
          : "vanilla",
    __testModelFactory: () =>
      createFakeModelRuntime({
        responder: ({ lastUserMessage }) => ({
          text: JSON.stringify({
            memory_items: [],
            echo: lastUserMessage.slice(0, 40),
          }),
        }),
      }),
  });

  const sessionId = `setting-check:${item.setting}`;
  const eventsSeen: string[] = [];
  let assistantText = "";
  let completed = false;

  try {
    for await (const event of gateway.submitTurn({
      sessionKey: sessionId,
      channelKey: "test",
      projectKey: item.projectRoot,
      workspaceCwd: item.projectRoot,
      message: `Return a compact JSON object for ${item.setting}.`,
      mode: "default",
      maxTurns: 1,
    })) {
      eventsSeen.push(event.type);
      if (event.type === "assistant_text_delta") {
        assistantText += event.text;
        break;
      }
      if (event.type === "turn_completed" || event.type === "error") {
        completed = true;
        break;
      }
    }
  } finally {
    dispose();
  }

  return {
    setting: item.setting,
    started: eventsSeen.length > 0,
    completed,
    eventsSeen,
    assistantText,
    note: item.note,
  };
}

void main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
