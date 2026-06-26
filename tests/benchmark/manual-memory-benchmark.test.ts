import test from "node:test";
import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { createLocalGateway } from "../../src/cli/createLocalGateway.js";
import { createFakeModelRuntime } from "./fakeModelRuntime.js";
import { loadBenchmarkSuite, runBenchmarkSuite } from "./benchmarkHarness.js";

test("manual memory-like benchmark cases run end-to-end without frontend", async () => {
  const tempRoot = await mkdtemp(path.join(os.tmpdir(), "pilotdeck-manual-benchmark-"));
  const pilotHome = path.join(tempRoot, "pilot-home");
  const projectRoot = path.join(tempRoot, "project");
  const configPath = path.join(pilotHome, "pilotdeck.yaml");
  const suitePath = path.join(tempRoot, "manual-suite.json");

  await mkdir(pilotHome, { recursive: true });
  await mkdir(projectRoot, { recursive: true });
  await writeFile(configPath, buildTestConfig(), "utf8");

  const fixturePath = path.join(
    process.cwd(),
    "tests/benchmark/fixtures/manual-memory-benchmark.json",
  );
  const rawFixture = await readFile(fixturePath, "utf8");
  const suite = JSON.parse(rawFixture.replaceAll("__PROJECT_ROOT__", projectRoot));
  await writeFile(suitePath, JSON.stringify(suite, null, 2), "utf8");

  const { gateway, dispose } = createLocalGateway({
    projectRoot,
    pilotHome,
    skipDefaultProject: true,
    autoElicitation: true,
    __testModelFactory: () =>
      createFakeModelRuntime({
        responder: ({ lastUserMessage, userMessages }) => {
          const preferenceHistory = extractLatestPreference(userMessages);
          const advisorFact = extractLatestFact(userMessages, "my advisor is ");
          const wantsThreeWords = userMessages.some((msg) =>
            msg.toLowerCase().includes("for this task only, answer in exactly three words."),
          );

          if (lastUserMessage.startsWith("Remember this preference:")) {
            return { text: `stored preference: ${normalizeStoredValue(lastUserMessage)}` };
          }
          if (lastUserMessage.startsWith("Update that preference:")) {
            return { text: `updated preference: ${normalizeStoredValue(lastUserMessage)}` };
          }
          if (lastUserMessage === "What preference do I have?") {
            return { text: `Your preference is ${preferenceHistory ?? "unknown"}.` };
          }
          if (lastUserMessage === "What language do I prefer now?") {
            return { text: `You now prefer ${preferenceHistory ?? "unknown"}.` };
          }
          if (lastUserMessage.startsWith("Remember this fact:")) {
            return { text: `stored fact: ${normalizeStoredValue(lastUserMessage)}` };
          }
          if (lastUserMessage === "Who is my advisor?") {
            return { text: `Your advisor is ${advisorFact ?? "unknown"}.` };
          }
          if (lastUserMessage === "Summarize the goal." && wantsThreeWords) {
            return { text: "three word summary" };
          }
          if (lastUserMessage.startsWith("For this task only,")) {
            return { text: "temporary instruction noted" };
          }
          return { text: `fallback: ${lastUserMessage}` };
        },
      }),
  });

  try {
    const loaded = await loadBenchmarkSuite(suitePath);
    const result = await runBenchmarkSuite(gateway, loaded);

    assert.equal(result.name, "manual-memory-benchmark-smoke");
    assert.equal(result.cases.length, 4);
    assert.equal(result.cases[0]?.turns.length, 2);
    assert.equal(result.cases[3]?.turns.length, 3);
    assert.match(result.cases[0]?.turns[1]?.assistantText ?? "", /concise answers/i);
    assert.match(result.cases[1]?.turns[1]?.assistantText ?? "", /Professor Lin/);
    assert.equal(result.cases[2]?.turns[1]?.assistantText, "three word summary");
    assert.match(result.cases[3]?.turns[2]?.assistantText ?? "", /Chinese/);
  } finally {
    dispose();
    await rm(tempRoot, { recursive: true, force: true });
  }
});

function normalizeStoredValue(message: string): string {
  return message.split(":").slice(1).join(":").trim().replace(/\.$/, "");
}

function extractLatestPreference(userMessages: string[]): string | undefined {
  for (let index = userMessages.length - 1; index >= 0; index -= 1) {
    const message = userMessages[index] ?? "";
    if (message.startsWith("Update that preference: now I prefer ")) {
      return message.replace("Update that preference: now I prefer ", "").replace(/\.$/, "");
    }
    if (message.startsWith("Remember this preference: I prefer ")) {
      return message.replace("Remember this preference: I prefer ", "").replace(/\.$/, "");
    }
  }
  return undefined;
}

function extractLatestFact(userMessages: string[], marker: string): string | undefined {
  for (let index = userMessages.length - 1; index >= 0; index -= 1) {
    const message = userMessages[index] ?? "";
    if (message.startsWith("Remember this fact:") && message.includes(marker)) {
      const start = message.indexOf(marker);
      return message.slice(start + marker.length).replace(/\.$/, "");
    }
  }
  return undefined;
}

function buildTestConfig(): string {
  return [
    "schemaVersion: 1",
    "agent:",
    "  model: test/mock-model",
    "model:",
    "  providers:",
    "    test:",
    "      protocol: openai",
    "      url: https://example.invalid/v1",
    "      apiKey: test-key",
    "      models:",
    "        mock-model:",
    "          capabilities:",
    "            supportsToolUse: false",
    "            supportsStreaming: true",
    "            supportsParallelToolCalls: false",
    "            supportsThinking: false",
    "            supportsJsonSchema: false",
    "            supportsSystemPrompt: true",
    "            supportsPromptCache: false",
    "            maxContextTokens: 32768",
    "            maxOutputTokens: 4096",
    "",
  ].join("\n");
}
