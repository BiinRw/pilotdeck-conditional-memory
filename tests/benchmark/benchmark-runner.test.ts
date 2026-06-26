import test from "node:test";
import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { createLocalGateway } from "../../src/cli/createLocalGateway.js";
import { createFakeModelRuntime } from "./fakeModelRuntime.js";
import { loadBenchmarkSuite, runBenchmarkSuite } from "./benchmarkHarness.js";

test("benchmark runner loads dataset and executes multi-turn sessions without frontend", async () => {
  const tempRoot = await mkdtemp(path.join(os.tmpdir(), "pilotdeck-benchmark-"));
  const pilotHome = path.join(tempRoot, "pilot-home");
  const projectRoot = path.join(tempRoot, "project");
  const configPath = path.join(pilotHome, "pilotdeck.yaml");
  const suitePath = path.join(tempRoot, "suite.json");

  await mkdir(pilotHome, { recursive: true });
  await mkdir(projectRoot, { recursive: true });
  await writeFile(configPath, buildTestConfig(), "utf8");

  const fixturePath = path.join(
    process.cwd(),
    "tests/benchmark/fixtures/sample-benchmark.json",
  );
  const rawFixture = await readFile(fixturePath, "utf8");
  const suite = JSON.parse(
    rawFixture.replaceAll("__PROJECT_ROOT__", projectRoot),
  );
  await writeFile(suitePath, JSON.stringify(suite, null, 2), "utf8");

  const { gateway, dispose } = createLocalGateway({
    projectRoot,
    pilotHome,
    skipDefaultProject: true,
    autoElicitation: true,
    __testModelFactory: () =>
      createFakeModelRuntime({
        responder: ({ lastUserMessage, userMessages, assistantMessages }) => {
          const turnIndex = userMessages.length;
          if (lastUserMessage.includes("What did I say before this?")) {
            const previousUser = userMessages.at(-2) ?? "nothing";
            return {
              text: `Assistant reply #${turnIndex}: Previously you said "${previousUser}".`,
            };
          }
          return {
            text: `Assistant reply #${turnIndex}: You said "${lastUserMessage}". Prior assistant turns: ${assistantMessages.length}.`,
          };
        },
      }),
  });

  try {
    const loaded = await loadBenchmarkSuite(suitePath);
    assert.equal(loaded.name, "sample-multi-turn-benchmark");

    const result = await runBenchmarkSuite(gateway, suite);
    assert.equal(result.cases.length, 1);
    assert.equal(result.cases[0]?.turns.length, 2);
    assert.match(result.cases[0]?.turns[0]?.assistantText ?? "", /Assistant reply #1/);
    assert.match(result.cases[0]?.turns[1]?.assistantText ?? "", /Hello there/);
    assert.equal(result.cases[0]?.turns[0]?.sessionId, "benchmark-session-1");
    assert.equal(result.cases[0]?.turns[1]?.sessionId, "benchmark-session-1");
  } finally {
    dispose();
    await rm(tempRoot, { recursive: true, force: true });
  }

});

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
