# 2026-07-02 Qwen2.5-7B MemBench State Replay 记录

记录时间：2026-07-02 09:53:35 CST

## 目标

在本机部署 `Qwen/Qwen2.5-7B-Instruct`，使用 structured conditional memory 流程跑 MemBench 50 条样例，并基于同一批已生成的 raw facts 离线验证 state 归一化和检索优化效果。

## 本地模型部署

本次实际可用的是 transformers OpenAI-compatible server，服务地址：

```text
http://127.0.0.1:8000/v1
```

启动命令：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck

tmux new-session -d -s local_qwen25_7b_transformers -c /home/wangbinrui/research_projects/agent_project/PilotDeck \
  "bash -lc 'CUDA_VISIBLE_DEVICES=3 python scripts/serve-qwen-openai-compatible.py --model Qwen/Qwen2.5-7B-Instruct --served-model-name Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --dtype bfloat16 2>&1 | tee /tmp/local_qwen25_7b_transformers.log'"
```

模型生成设置要点：

```text
model: Qwen/Qwen2.5-7B-Instruct
endpoint: http://127.0.0.1:8000/v1
context window: 32768
max output tokens: 4096
EOS: <|im_end|>, token id 151645
prompt format: 使用 tokenizer.apply_chat_template(..., add_generation_prompt=True)
```

也就是说 instruct 模型输入会带 Qwen 的 `<|im_start|>user` / `<|im_start|>assistant` 对话标记，不是普通字符串拼接。`max_new_tokens` 是上限；如果模型生成 EOS，会提前停止。

## PilotDeck 配置

生成 structured-only 本地配置：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck

npm run model:local-qwen:config -- \
  --output .pilotdeck-local/pilotdeck.local-qwen-structured.yaml \
  --max-output-tokens 4096 \
  --memory-enabled=false
```

关键配置：

```yaml
agent:
  model: local-qwen/Qwen/Qwen2.5-7B-Instruct
model:
  providers:
    local-qwen:
      protocol: openai
      url: http://127.0.0.1:8000/v1
      apiKey: EMPTY
      models:
        Qwen/Qwen2.5-7B-Instruct:
          capabilities:
            maxContextTokens: 32768
            maxOutputTokens: 4096
            supportsJsonSchema: false
memory:
  enabled: false
  model: local-qwen/Qwen/Qwen2.5-7B-Instruct
```

这里 `memory.enabled=false` 是为了避免 EdgeClaw 原生 memory 额外调用；本次实验只跑 structured conditional memory 链路。

## MemBench 50 运行命令

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck

tmux new-session -d -s structured_membench50_roles_local_qwen_maxtok -c /home/wangbinrui/research_projects/agent_project/PilotDeck \
  "bash -lc 'npm run benchmark:long-memory:run -- \
    --config /home/wangbinrui/research_projects/agent_project/PilotDeck/.pilotdeck-local/pilotdeck.local-qwen-structured.yaml \
    --cases /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_data_membench50_roles/long_memory_cases.sample.jsonl \
    --output-dir /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_runs/structured_membench50_roles_local_qwen_maxtok \
    --project-root /home/wangbinrui/research_projects/agent_project/PilotDeck \
    --memory-strategy conditional \
    --structured-only \
    --structured-batch-size 5 \
    --structured-extractor-model local-qwen/Qwen/Qwen2.5-7B-Instruct \
    --structured-max-output-tokens 4096 \
    --limit 50'"
```

运行结果：

```text
Exact accuracy: 37/50 = 74%
Value accuracy: 38/50 = 76%
Gold in raw facts: 47/50 = 94%
Gold in state: 41/50 = 82%
Gold in retrieved: 37/50 = 74%
Extractor batch errors: 2/200
```

对比之前 `maxOutputTokens=128` 的 Qwen 版本：

```text
Exact accuracy: 1/50 = 2%
Value accuracy: 2/50 = 4%
Extractor batch errors: 149/200
```

结论：之前主要问题是输出 token 上限过短，导致 structured JSON 抽取大量截断或失败。

## 离线 State Replay

这一步不重新调用模型，只复用上一版 trace 中的 snapshot raw facts，重新执行：

```text
raw facts -> normalize -> build state -> retrieve
```

命令：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck

npm run benchmark:long-memory:replay-structured -- \
  --cases /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_data_membench50_roles/long_memory_cases.sample.jsonl \
  --traces /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_runs/structured_membench50_roles_local_qwen_maxtok/traces.jsonl \
  --output-dir /home/wangbinrui/research_projects/agent_project/long_memory_benchmark_runs/structured_membench50_roles_local_qwen_replay_state_v3 \
  --retrieve-limit 6
```

离线 replay 结果：

```text
旧 state 覆盖:     41/50 = 82%
旧 retrieval 覆盖: 37/50 = 74%

优化后 raw facts 覆盖: 47/50 = 94%
优化后 state 覆盖:     47/50 = 94%
优化后 retrieval 覆盖: 47/50 = 94%
```

提升：

```text
state +6
retrieval +10
```

## 本阶段结论

本阶段最大收益来自两点：

```text
1. Qwen structured extraction 的 max output tokens 从 128 提高到 4096
2. state 归一化区分更细的关系类型，例如 hometown / work_location / employer / person name / occupation
```

当前剩余未覆盖的 3 条主要是 raw facts 阶段就没有抽到 gold，因此下一步若继续提升，需要回到 extractor 漏抽问题，而不是继续优化 state/retrieval。
