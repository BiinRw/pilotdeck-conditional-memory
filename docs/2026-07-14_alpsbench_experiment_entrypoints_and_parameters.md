# AlpsBench 实验入口、参数与运行命令

记录时间：2026-07-14

## 1. 当前推荐链路

```text
Task 1 历史对话
  -> 每 5 个用户轮次执行一次结构化抽取
  -> 广义用户记忆准入
  -> 条件记忆状态机
  -> Task 1 记忆输出
  -> Task 2 新对话更新与冲突处理
  -> Task 3 在干扰记忆中选择目标记忆
```

推荐配置：

- `--task1-extraction-interval 5`：每五个用户轮次抽取一次。
- `--experiment-setting conditional_memory`：使用条件记忆系统。
- `--memory-mode read_write`：同时开启记忆写入和读取。
- `--task1-memory-workflow replay`：重放历史对话并真实构建状态。
- 不设置 `PILOTDECK_CONDITIONAL_STATE_POLICY=preference_only`，保留偏好、事实、目标、关系、经历和项目背景等广义用户记忆。

`preference_only` 只用于偏好状态消融实验，不适合正式的 AlpsBench Task 1 测试。

## 2. 实验程序入口

| 功能 | TypeScript 源码入口 | 编译后入口 |
|---|---|---|
| Task 1、Task 4 主流程 | `scripts/run-alpsbench-agent.ts` | `dist/scripts/run-alpsbench-agent.js` |
| Task 2/3 生命周期 | `scripts/run-alpsbench-lifecycle.ts` | `dist/scripts/run-alpsbench-lifecycle.js` |
| Task 1/2 LLM 语义评估 | `scripts/evaluate-task1-value-coverage-llm.ts` | `dist/scripts/evaluate-task1-value-coverage-llm.js` |
| Task 4 最终答案评估 | `scripts/evaluate-task4-grounding-llm.ts` | `dist/scripts/evaluate-task4-grounding-llm.js` |

外部 AlpsBench 评估入口：

| 评估 | 文件 |
|---|---|
| 严格评估 | `AlpsBench/scripts/evaluate.py` |
| Soft F1 | `AlpsBench/scripts/evaluate_soft.py` |

修改 TypeScript 后必须重新构建：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck
npm run build
```

## 3. 主入口参数

`run-alpsbench-agent.js` 的参数如下。

| 参数 | 示例 | 含义 |
|---|---|---|
| `--config` | `tests/benchmark/configs/openai_gpt41_mini_memory.yaml` | 模型、API 端点和记忆配置 |
| `--alpsbench-root` | `/.../AlpsBench` | AlpsBench 仓库根目录 |
| `--task` | `task1`、`task4` | 当前运行的任务 |
| `--split` | `dev`、`dev_common100` | 数据划分目录 |
| `--ability` | `ability1` | Task 4 子能力 |
| `--distractors` | `100` | Task 3 干扰记忆数量；生命周期通常通过 `d100` 输入目录确定 |
| `--offset` | `0` | 从第几条样本开始 |
| `--limit` | `25` | 最大样本数量 |
| `--project-root` | `/.../PilotDeck` | PilotDeck 项目根目录 |
| `--pilot-home` | `/tmp/...` | 可选的独立实验状态目录 |
| `--output` | `.../predictions.jsonl` | 预测输出路径 |
| `--failures` | `.../failures.jsonl` | 失败样本输出路径 |
| `--trace-dir` | `.../traces` | 中间抽取、状态和选择结果目录 |
| `--reprocess-trace-dir` | `.../source/traces` | 复用原始抽取结果，离线重建状态，不调用抽取模型 |
| `--memory-mode` | `read_write` | `disabled`、`read_only` 或 `read_write` |
| `--experiment-setting` | `conditional_memory` | 记忆实现方式 |
| `--task1-memory-workflow` | `replay` | Task 1 重放历史并构建真实记忆 |
| `--task1-extraction-interval` | `5` | 每多少个用户轮次调用一次抽取模型 |
| `--max-turns` | `1` | 每个测试问题允许的 Agent 回合数 |
| `--resume` | 无值 | 跳过已有预测并继续实验 |
| `--continue-on-error` | 无值 | 单条失败后继续运行 |

抽取周期：

| 数值 | 行为 |
|---:|---|
| `0` | 整段历史结束后抽取一次 |
| `1` | 每个用户轮次抽取一次 |
| `N > 1` | 每 N 个用户轮次组成一个非重叠窗口；最后不足 N 轮的窗口仍会抽取 |

记忆实验类型：

| 取值 | 含义 |
|---|---|
| `agent_only` | 不使用长期记忆 |
| `retrieval_only` | 只读已有记忆 |
| `vanilla_memory` | 原始记忆流程 |
| `selective_memory` | 选择式记忆流程 |
| `conditional_memory` | 当前条件记忆系统 |
| `conditional_memory_turnwise` | 旧逐轮配置；新实验推荐显式指定抽取周期 |
| `oracle_memory` | Oracle 上界实验 |

## 4. Task 1 启动命令

当前 25 条、每五轮抽取、广义记忆准入实验：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck
bash scripts/run-alpsbench-gpt41mini-task1-common25-interval5.sh
```

对应的核心命令：

```bash
node dist/scripts/run-alpsbench-agent.js \
  --config tests/benchmark/configs/openai_gpt41_mini_memory.yaml \
  --alpsbench-root ../AlpsBench \
  --task task1 \
  --split dev_common100 \
  --limit 25 \
  --project-root . \
  --output ../AlpsBench/runs/manual/task1_interval5/predictions.jsonl \
  --failures ../AlpsBench/runs/manual/task1_interval5/failures.jsonl \
  --trace-dir ../AlpsBench/runs/manual/task1_interval5/traces \
  --experiment-setting conditional_memory \
  --memory-mode read_write \
  --task1-memory-workflow replay \
  --task1-extraction-interval 5 \
  --continue-on-error
```

Task 1 Soft F1@0.30：

```bash
cd /home/wangbinrui/research_projects/agent_project/AlpsBench
conda activate pilotdeck
python scripts/evaluate_soft.py \
  --task task1 \
  --split dev \
  --predictions runs/manual/task1_interval5/predictions.jsonl \
  --reference benchmark_data/dev_common100/task1/reference_output.jsonl \
  --limit 25 \
  --min-pair-score 0.30 \
  --output-dir runs/manual/task1_interval5/eval_soft030
```

## 5. Task 2 启动命令

Task 2 必须读取 Task 1 的状态 trace。当前脚本会先离线重建广义状态，再执行更新和冲突处理：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck
bash scripts/run-alpsbench-gpt41mini-common25-interval5-broad-task23.sh
```

Task 2 输出：

```text
task2.predictions.jsonl
diagnostics.jsonl
eval_task2_soft030/summary.soft.json
eval_task2_llm_gpt41mini_t030/summary.llm_value_coverage.json
```

## 6. Task 3 启动命令

Task 3 使用 Task 2 更新后的状态，因此与 Task 2 使用同一个生命周期脚本：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck
bash scripts/run-alpsbench-gpt41mini-common25-interval5-broad-task23.sh
```

生命周期核心命令：

```bash
node dist/scripts/run-alpsbench-lifecycle.js \
  --config tests/benchmark/configs/openai_gpt41_mini_memory.yaml \
  --project-root . \
  --task1-trace-dir ../AlpsBench/runs/manual/task1_broad/traces \
  --task2-input ../AlpsBench/benchmark_data/dev_common100/task2/model_input.jsonl \
  --task3-input ../AlpsBench/benchmark_data/dev_common100/task3/d100/model_input.jsonl \
  --task3-reference ../AlpsBench/benchmark_data/dev_common100/task3/d100/reference_output.jsonl \
  --output-dir ../AlpsBench/runs/manual/task23_broad \
  --limit 25
```

干扰规模由 Task 3 输入路径决定：`d100`、`d300`、`d500`、`d700` 或 `d1000`。Task 3 的 `selected_memory_id` 准确率保存在 `<output-dir>/summary.json`。

生命周期参数：

| 参数 | 含义 |
|---|---|
| `--config` | 模型配置 |
| `--project-root` | PilotDeck 根目录 |
| `--task1-trace-dir` | Task 1 广义条件状态 trace |
| `--task2-input` | Task 2 输入文件 |
| `--task3-input` | 指定干扰规模的 Task 3 输入文件 |
| `--task3-reference` | Task 3 gold 文件 |
| `--output-dir` | Task 2/3 输出目录 |
| `--limit` | 共同 session 数量 |

## 7. Task 4 启动命令

Task 4 五个子能力分别执行。正式实验不要设置 `preference_only`：

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck

for ability in ability1 ability2 ability3 ability4 ability5; do
  output="../AlpsBench/runs/manual/task4_${ability}_dev20"
  mkdir -p "$output/traces"
  PILOTDECK_ALPS_LIFECYCLE=1 \
  node dist/scripts/run-alpsbench-agent.js \
    --config tests/benchmark/configs/openai_gpt41_mini_memory.yaml \
    --alpsbench-root ../AlpsBench \
    --task task4 \
    --split dev \
    --ability "$ability" \
    --limit 20 \
    --project-root . \
    --output "$output/predictions.jsonl" \
    --failures "$output/failures.jsonl" \
    --trace-dir "$output/traces" \
    --experiment-setting conditional_memory \
    --memory-mode read_write \
    --continue-on-error
done
```

Task 4 评估最终答案是否正确使用目标记忆：

```bash
node dist/scripts/evaluate-task4-grounding-llm.js \
  --config tests/benchmark/configs/openai_gpt41_mini_memory.yaml \
  --project-root . \
  --predictions ../AlpsBench/runs/manual/task4_ability1_dev20/predictions.jsonl \
  --reference ../AlpsBench/benchmark_data/dev/task4_ability1/reference_output.jsonl \
  --limit 20 \
  --threshold 0.65 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir ../AlpsBench/runs/manual/task4_ability1_dev20/eval_answer_judge
```

## 8. tmux 启动方式

长实验统一使用：

```bash
tmux new-session -d -s <session_name> \
  "cd /home/wangbinrui/research_projects/agent_project/PilotDeck && \
   bash <experiment_script> 2>&1 | tee <run_log>"
```

监控与退出：

```bash
tmux attach -t <session_name>
# 按 Ctrl-b，再按 d，退出监控但不停止实验
```

## 9. 主要输出文件

| 文件 | 内容 |
|---|---|
| `predictions.jsonl` | Task 1 或 Task 4 最终预测 |
| `task2.predictions.jsonl` | Task 2 更新后的记忆集合 |
| `task3.predictions.jsonl` | Task 3 目标记忆选择结果 |
| `traces/*.trace.json` | 抽取、准入、状态和选择中间结果 |
| `diagnostics.jsonl` | Task 2/3 状态更新与检索诊断 |
| `failures.jsonl` | 失败样本及错误原因 |
| `summary.soft.json` | Task 1/2 Soft F1 |
| `summary.llm_value_coverage.json` | Task 1/2 LLM 语义覆盖评估 |
| `summary.json` | 生命周期汇总和 Task 3 准确率 |
| `summary.llm_task4_answer.json` | Task 4 最终答案正确率 |

每次实验应记录数据划分、样本数、模型配置、抽取周期、准入策略、输出目录和代码提交版本。

## 10. 共同 100 条与抽取周期消融

参数化完整链路脚本：

```text
scripts/run-alpsbench-gpt41mini-common-broad-task123.sh
```

参数格式：

```bash
bash scripts/run-alpsbench-gpt41mini-common-broad-task123.sh <抽取周期> <样本数>
```

共同 100 条、每五轮抽取：

```bash
bash scripts/run-alpsbench-gpt41mini-common-broad-task123.sh 5 100
```

抽取周期消融：

```bash
bash scripts/run-alpsbench-gpt41mini-common-broad-task123.sh 1 100
bash scripts/run-alpsbench-gpt41mini-common-broad-task123.sh 5 100
bash scripts/run-alpsbench-gpt41mini-common-broad-task123.sh 10 100
```

不同周期会改变模型输入窗口，需要分别运行抽取模型。每组实验完成后，可以固定对应的原始抽取结果，离线比较准入、状态组织和最终选择策略。

中间结果保存位置：

```text
task1/traces/*.trace.json       每个窗口的原始抽取、准入、拒绝、事件和状态
task23/checkpoints/*.json       每个 session 的 Task 2、Task 3 和诊断检查点
task23/diagnostics.jsonl        状态更新和检索诊断
run_manifest.json               抽取周期、样本数、模型配置和状态策略
```

脚本默认启用 `--resume`。实验中断后，使用相同参数和输出目录重新运行即可跳过已完成的 Task 1 样本，并从 Task 2/3 session 检查点继续。
