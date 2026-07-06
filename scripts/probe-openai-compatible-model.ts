import { readFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { parse } from "yaml";

type CliOptions = {
  config: string;
  modelRef?: string;
  prompt: string;
  maxTokens: number;
  timeoutMs: number;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const config = parse(await readFile(path.resolve(options.config), "utf8"));
  const modelRef = options.modelRef ?? readString(config?.agent?.model, "agent.model");
  const { providerId, model } = splitModelRef(modelRef);
  const provider = config?.model?.providers?.[providerId];
  if (!provider || typeof provider !== "object") {
    throw new Error(`Provider ${providerId} not found in ${options.config}.`);
  }
  const url = readString(provider.url, `model.providers.${providerId}.url`).replace(/\/$/u, "");
  const apiKey = typeof provider.apiKey === "string" && provider.apiKey.trim()
    ? provider.apiKey.trim()
    : "EMPTY";
  const extraBody = isRecord(provider.extraBody) ? provider.extraBody : {};

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs);
  const startedAt = Date.now();
  try {
    const response = await fetch(`${url}/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        messages: [
          { role: "system", content: "You are a concise test assistant." },
          { role: "user", content: options.prompt },
        ],
        max_tokens: options.maxTokens,
        temperature: 0,
        stream: false,
        ...extraBody,
      }),
      signal: controller.signal,
    });
    const text = await response.text();
    const parsed = tryJson(text);
    const content = extractAssistantContent(parsed);
    process.stdout.write(`${JSON.stringify({
      ok: response.ok,
      status: response.status,
      statusText: response.statusText,
      elapsedMs: Date.now() - startedAt,
      provider: providerId,
      model,
      url,
      content,
      usage: isRecord(parsed) ? parsed.usage : undefined,
      error: response.ok ? undefined : parsed,
      rawPreview: content ? undefined : text.slice(0, 1200),
    }, null, 2)}\n`);
    if (!response.ok) process.exitCode = 1;
  } catch (error) {
    process.stdout.write(`${JSON.stringify({
      ok: false,
      elapsedMs: Date.now() - startedAt,
      provider: providerId,
      model,
      url,
      error: {
        name: error instanceof Error ? error.name : undefined,
        message: error instanceof Error ? error.message : String(error),
        cause: readCause(error),
      },
    }, null, 2)}\n`);
    process.exitCode = 1;
  } finally {
    clearTimeout(timeout);
  }
}

function parseArgs(argv: string[]): CliOptions {
  const options: CliOptions = {
    config: path.resolve(process.cwd(), ".pilotdeck-local", "pilotdeck.local-qwen.yaml"),
    prompt: "Reply with OK only.",
    maxTokens: 16,
    timeoutMs: 60000,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--config") {
      options.config = argv[++index] ?? options.config;
    } else if (arg.startsWith("--config=")) {
      options.config = arg.slice("--config=".length);
    } else if (arg === "--model") {
      options.modelRef = argv[++index];
    } else if (arg.startsWith("--model=")) {
      options.modelRef = arg.slice("--model=".length);
    } else if (arg === "--prompt") {
      options.prompt = argv[++index] ?? options.prompt;
    } else if (arg.startsWith("--prompt=")) {
      options.prompt = arg.slice("--prompt=".length);
    } else if (arg === "--max-tokens") {
      options.maxTokens = Number(argv[++index]);
    } else if (arg.startsWith("--max-tokens=")) {
      options.maxTokens = Number(arg.slice("--max-tokens=".length));
    } else if (arg === "--timeout-ms") {
      options.timeoutMs = Number(argv[++index]);
    } else if (arg.startsWith("--timeout-ms=")) {
      options.timeoutMs = Number(arg.slice("--timeout-ms=".length));
    } else if (arg === "--help" || arg === "-h") {
      printHelpAndExit();
    }
  }
  if (!Number.isFinite(options.maxTokens) || options.maxTokens < 1) {
    throw new Error("--max-tokens must be a positive number.");
  }
  if (!Number.isFinite(options.timeoutMs) || options.timeoutMs < 1000) {
    throw new Error("--timeout-ms must be >= 1000.");
  }
  return options;
}

function splitModelRef(modelRef: string): { providerId: string; model: string } {
  const separator = modelRef.indexOf("/");
  if (separator < 0) throw new Error(`Model ref must use provider/model format: ${modelRef}`);
  const providerId = modelRef.slice(0, separator);
  const model = modelRef.slice(separator + 1);
  if (!providerId || !model) throw new Error(`Invalid model ref: ${modelRef}`);
  return { providerId, model };
}

function readString(value: unknown, label: string): string {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error(`${label} must be a non-empty string.`);
  }
  return value.trim();
}

function tryJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function extractAssistantContent(value: unknown): string | undefined {
  const choice = isRecord(value) && Array.isArray(value.choices) ? value.choices[0] : undefined;
  const message = isRecord(choice) ? choice.message : undefined;
  const content = isRecord(message) ? message.content : undefined;
  return typeof content === "string" ? content : undefined;
}

function readCause(error: unknown): Record<string, unknown> | undefined {
  const cause = error instanceof Error && isRecord(error.cause) ? error.cause : undefined;
  if (!cause) return undefined;
  return {
    name: cause.name,
    message: cause.message,
    code: cause.code,
    errno: cause.errno,
    syscall: cause.syscall,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function printHelpAndExit(): never {
  process.stdout.write(`Probe an OpenAI-compatible local model endpoint.

Usage:
  npm run model:probe -- --config .pilotdeck-local/pilotdeck.local-qwen.yaml

Options:
  --config <path>      PilotDeck yaml config. Default: .pilotdeck-local/pilotdeck.local-qwen.yaml
  --model <ref>        provider/model override. Default: agent.model from config
  --prompt <text>      Prompt text. Default: Reply with OK only.
  --max-tokens <n>     Max output tokens. Default: 16
  --timeout-ms <n>     Request timeout. Default: 60000
`);
  process.exit(0);
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
