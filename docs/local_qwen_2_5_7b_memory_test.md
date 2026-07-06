# Local Qwen2.5 7B Memory Test

This project can use a local Qwen2.5 7B model through an OpenAI-compatible HTTP endpoint.

## 1. Start A Local Model Server

Recommended first option: vLLM.

```bash
npm run model:local-qwen:vllm
```

This starts the server in tmux. Attach with:

```bash
tmux attach -t local_qwen25_7b_vllm
```

Equivalent direct command:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --served-model-name Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8000
```

Alternative option: Ollama.

```bash
ollama serve
ollama pull qwen2.5:7b-instruct
```

For Ollama, generate the config with:

```bash
npm run model:local-qwen:config -- \
  --url http://127.0.0.1:11434/v1 \
  --model qwen2.5:7b-instruct
```

## 2. Generate A Local PilotDeck Config

For vLLM:

```bash
npm run model:local-qwen:config
```

This writes:

```text
.pilotdeck-local/pilotdeck.local-qwen.yaml
```

The generated config does not copy remote API keys. It defines a local provider:

```text
provider: local-qwen
model: Qwen/Qwen2.5-7B-Instruct
url: http://127.0.0.1:8000/v1
```

## 3. Probe The Local Model

```bash
npm run model:probe -- \
  --config .pilotdeck-local/pilotdeck.local-qwen.yaml
```

Expected output:

```json
{
  "ok": true,
  "status": 200,
  "content": "OK"
}
```

## 4. Run A Small Memory Benchmark

Use the same MemBench input format, only changing the config and extractor model:

```bash
npm run benchmark:long-memory:run -- \
  --config /home/wangbinrui/research_projects/agent_project/PilotDeck/.pilotdeck-local/pilotdeck.local-qwen.yaml \
  --cases /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_data_membench50_roles/long_memory_cases.sample.jsonl \
  --output-dir /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_runs/structured_membench50_roles_local_qwen \
  --project-root /home/wangbinrui/research_projects/agent_project/PilotDeck \
  --memory-strategy conditional \
  --structured-only \
  --structured-batch-size 5 \
  --structured-extractor-model local-qwen/Qwen/Qwen2.5-7B-Instruct
```

For a quick smoke test, add:

```bash
--limit 5
```

## Notes

Local Qwen is used for both stages when the local config is active:

```text
structured memory extraction
final answer generation
```

The current structured extractor does not require provider-native JSON schema support. It asks the model to return JSON text and then validates/parses it in code, which is better for local OpenAI-compatible servers.
