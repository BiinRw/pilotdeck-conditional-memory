# 2026-07-10 MemBench RT / WT Timing Smoke

本记录用于保存当前 conditional structured memory 系统在 MemBench 论文 8 组数据上的结果。准确率使用此前完整跑完的正式结果；RT / WT 使用每组 2 条样例的 timing smoke 结果，用于估计读写效率。

## 实验设置

- 方法：Conditional Structured Memory + Query-plan Executor
- 基模型：Qwen2.5-7B-Instruct，本地 OpenAI-compatible 服务
- 准确率来源：此前完整跑完的 8 组 MemBench 论文数据结果
- RT / WT 来源：每组 2 条 timing smoke
- 写入批大小：`structured-batch-size=32`
- 读取口径 RT：一次问题读取阶段，包含 query plan、结构化检索、executor、记忆上下文构建，不包含最终 LLM 回答生成
- 写入口径 WT：主表使用按历史 turn 摊销后的 `writeTimeSecondsPerTurn`，更接近 MemBench 的 seconds per write operation
- 说明：主表中的准确率是正式完整结果；RT / WT 是小样例计时结果，主要用于估计读写效率量级

输出目录：

```text
/home/wangbinrui/research_projects/agent_project/long_memory_benchmark_runs/membench_timing_8groups_qwen_20260710_timing_limit2_batch32
```

## Results

准确度、RT 和 WT 统一放在下表中。`Acc` 为严格选项准确率，`Value Acc` 为答案值匹配准确率；RT / WT 来自每组 2 条 timing smoke。

| Method | Scenario | Memory Type | Context | n | Acc | Value Acc | RT s/read | WT s/turn | WT s/batch | GoldInState | GoldInRetrieved |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ours | Participation | Factual | 10k | 360 | 0.556 | 0.672 | 0.159 | 0.481 | 14.463 | 0.683 | 0.600 |
| Ours | Participation | Factual | 100k | 90 | 0.389 | 0.467 | 0.777 | 0.363 | 11.448 | 0.733 | 0.589 |
| Ours | Observation | Factual | 1k | 280 | 0.532 | 0.564 | 0.060 | 1.258 | 25.150 | 0.696 | 0.411 |
| Ours | Observation | Factual | 10k | 84 | 0.560 | 0.583 | 0.499 | 0.270 | 8.655 | 0.714 | 0.500 |
| Ours | Participation | Reflective | 10k | 120 | 0.675 | 0.708 | 0.072 | 0.618 | 12.358 | 0.417 | 0.392 |
| Ours | Participation | Reflective | 100k | 30 | 0.433 | 0.533 | 0.674 | 0.365 | 11.501 | 0.433 | 0.300 |
| Ours | Observation | Reflective | 1k | 60 | 0.817 | 0.850 | 0.058 | 0.749 | 7.119 | 0.350 | 0.350 |
| Ours | Observation | Reflective | 10k | 15 | 0.533 | 0.533 | 0.671 | 0.286 | 8.837 | 0.467 | 0.400 |

## Overall Timing

完整准确率与 timing smoke 加权耗时汇总：

| Metric | Value |
|---|---:|
| Total full-evaluation cases | 1039 |
| Full strict accuracy | 0.560 |
| Full value accuracy | 0.627 |
| Timing-smoke RT s/read | 0.371 |
| Timing-smoke WT s/turn | 0.369 |
| Timing-smoke WT s/batch | 11.340 |

## Notes

- 主表中的准确率和覆盖率来自完整实验结果，RT / WT 来自每组 2 条 timing smoke。
- 由于本次使用 `structured-batch-size=32`，真实程序执行中的写入操作是 batch 写入；为了和 MemBench 论文口径更接近，主表展示按 turn 摊销后的 WT。
- Observation 长上下文在当前转换后的论文数据中对应 10k message-list 设置，因此表头使用 1k / 10k。
- RT / WT 的样本量较小，适合报告效率量级；正式论文中最好再用更大样本复测效率。
