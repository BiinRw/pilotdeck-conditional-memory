import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { parse, stringify } from "yaml";

type CliOptions = {
  baseConfig: string;
  output: string;
  providerId: string;
  model: string;
  url: string;
  apiKey: string;
  contextWindow: number;
  maxOutputTokens: number;
  memoryEnabled: boolean;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const base = await readOptionalYaml(options.baseConfig);
  const baseRecord = isRecord(base) ? base : undefined;
  const modelRef = `${options.providerId}/${options.model}`;
  const memory = isRecord(baseRecord?.memory) ? { ...baseRecord.memory } : {};
  memory.enabled = memory.enabled ?? true;
  memory.enabled = options.memoryEnabled;
  memory.model = modelRef;

  const config = {
    schemaVersion: 1,
    agent: {
      model: modelRef,
      params: {},
      subagents: {
        default: "inherit",
        params: {},
      },
    },
    model: {
      providers: {
        [options.providerId]: {
          protocol: "openai",
          url: options.url,
          apiKey: options.apiKey,
          models: {
            [options.model]: {
              displayName: "Local Qwen2.5 7B Instruct",
              capabilities: {
                supportsStreaming: true,
                supportsSystemPrompt: true,
                supportsToolUse: false,
                supportsParallelToolCalls: false,
                supportsThinking: false,
                supportsJsonSchema: false,
                maxContextTokens: options.contextWindow,
                maxOutputTokens: options.maxOutputTokens,
              },
            },
          },
          timeoutMs: 180000,
        },
      },
    },
    memory,
    router: {
      scenarios: {
        default: modelRef,
      },
      fallback: {
        default: [modelRef],
      },
      zeroUsageRetry: {
        enabled: true,
        maxAttempts: 2,
      },
      autoOrchestrate: {
        enabled: false,
      },
      stats: {
        enabled: false,
      },
    },
  };

  const outputPath = path.resolve(options.output);
  await mkdir(path.dirname(outputPath), { recursive: true });
  await writeFile(outputPath, stringify(config), "utf8");
  process.stdout.write(`${JSON.stringify({
    status: "ok",
    output: outputPath,
    modelRef,
    url: options.url,
    note: "Use this config with --config when probing or running benchmarks.",
  }, null, 2)}\n`);
}

function parseArgs(argv: string[]): CliOptions {
  const defaults: CliOptions = {
    baseConfig: path.resolve(process.cwd(), ".pilotdeck-local", "pilotdeck.yaml"),
    output: path.resolve(process.cwd(), ".pilotdeck-local", "pilotdeck.local-qwen.yaml"),
    providerId: "local-qwen",
    model: "Qwen/Qwen2.5-7B-Instruct",
    url: "http://127.0.0.1:8000/v1",
    apiKey: "EMPTY",
    contextWindow: 32768,
    maxOutputTokens: 4096,
    memoryEnabled: true,
  };
  const options = { ...defaults };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--base-config") {
      options.baseConfig = argv[++index] ?? options.baseConfig;
    } else if (arg.startsWith("--base-config=")) {
      options.baseConfig = arg.slice("--base-config=".length);
    } else if (arg === "--output") {
      options.output = argv[++index] ?? options.output;
    } else if (arg.startsWith("--output=")) {
      options.output = arg.slice("--output=".length);
    } else if (arg === "--provider-id") {
      options.providerId = argv[++index] ?? options.providerId;
    } else if (arg.startsWith("--provider-id=")) {
      options.providerId = arg.slice("--provider-id=".length);
    } else if (arg === "--model") {
      options.model = argv[++index] ?? options.model;
    } else if (arg.startsWith("--model=")) {
      options.model = arg.slice("--model=".length);
    } else if (arg === "--url") {
      options.url = argv[++index] ?? options.url;
    } else if (arg.startsWith("--url=")) {
      options.url = arg.slice("--url=".length);
    } else if (arg === "--api-key") {
      options.apiKey = argv[++index] ?? options.apiKey;
    } else if (arg.startsWith("--api-key=")) {
      options.apiKey = arg.slice("--api-key=".length);
    } else if (arg === "--context-window") {
      options.contextWindow = Number(argv[++index]);
    } else if (arg.startsWith("--context-window=")) {
      options.contextWindow = Number(arg.slice("--context-window=".length));
    } else if (arg === "--max-output-tokens") {
      options.maxOutputTokens = Number(argv[++index]);
    } else if (arg.startsWith("--max-output-tokens=")) {
      options.maxOutputTokens = Number(arg.slice("--max-output-tokens=".length));
    } else if (arg === "--memory-enabled") {
      options.memoryEnabled = parseBoolean(argv[++index], "--memory-enabled");
    } else if (arg.startsWith("--memory-enabled=")) {
      options.memoryEnabled = parseBoolean(arg.slice("--memory-enabled=".length), "--memory-enabled");
    } else if (arg === "--help" || arg === "-h") {
      printHelpAndExit();
    }
  }

  if (!options.providerId || options.providerId.includes("/")) {
    throw new Error("--provider-id must be non-empty and must not contain '/'.");
  }
  if (!options.model) throw new Error("--model must be non-empty.");
  if (!/^https?:\/\//u.test(options.url)) throw new Error("--url must be an http(s) URL.");
  if (!Number.isFinite(options.contextWindow) || options.contextWindow < 1024) {
    throw new Error("--context-window must be a number >= 1024.");
  }
  if (!Number.isFinite(options.maxOutputTokens) || options.maxOutputTokens < 1) {
    throw new Error("--max-output-tokens must be a positive number.");
  }
  return options;
}

function parseBoolean(value: string | undefined, label: string): boolean {
  if (value === "true") return true;
  if (value === "false") return false;
  throw new Error(`${label} must be true or false.`);
}

async function readOptionalYaml(filePath: string): Promise<unknown> {
  try {
    return parse(await readFile(path.resolve(filePath), "utf8"));
  } catch {
    return undefined;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function printHelpAndExit(): never {
  process.stdout.write(`Create a PilotDeck config for a local OpenAI-compatible Qwen server.

Usage:
  npm run model:local-qwen:config -- [options]

Options:
  --url <url>                 OpenAI-compatible base URL. Default: http://127.0.0.1:8000/v1
  --model <id>                Model id exposed by the server. Default: Qwen/Qwen2.5-7B-Instruct
  --output <path>             Output yaml path. Default: .pilotdeck-local/pilotdeck.local-qwen.yaml
  --provider-id <id>          Provider id in PilotDeck config. Default: local-qwen
  --api-key <key>             API key sent as Bearer token. Default: EMPTY
  --context-window <tokens>   Context window metadata. Default: 32768
  --max-output-tokens <n>     Max output token metadata. Default: 4096
  --memory-enabled <bool>     Enable EdgeClaw memory in generated config. Default: true
`);
  process.exit(0);
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
