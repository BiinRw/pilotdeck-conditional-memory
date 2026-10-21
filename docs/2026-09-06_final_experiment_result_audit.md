# CPMem 最终实验结果审计

时间：2026-09-06（Asia/Shanghai）

## 1. 结果锁定原则

本文只把同一运行目录、同一配置和同一评估口径产生的结果称为“完整系统结果”。不同样本量、不同后处理版本或不同评分器得到的阶段性最佳值不得拼接成一行。

## 2. LoCoMo 完整系统最终结果

唯一主结果文件：

```text
long_memory_benchmark_runs/locomo_state_v2_state_evidence_fallback_finalqa_qwen_20260828/summary.json
```

设置：LoCoMo 全量 1,986 题；CPMem evidence-aware conditional state v2；Top-10；注入预算 1,024 tokens；回答模型 Qwen2.5-7B-Instruct。

| 类别 | n | 最终回答 F1 |
|---|---:|---:|
| Single-hop | 841 | 48.85% |
| Multi-hop | 282 | 27.12% |
| Temporal | 321 | 20.99% |
| Open-domain | 96 | 14.13% |
| Adversarial | 446 | 78.70% |
| **Overall** | **1,986** | **46.29%** |
| **Non-adversarial** | **1,540** | **36.90%** |

因此，旧行 `49.81 / 26.28 / 15.98 / 12.20 / 79.37 / 46.29` 混合了两次运行，必须整体替换为上表。

与原始对话 BM25 的同题配对结果：

| 范围 | CPMem | Raw-dialogue BM25 | 差值 | 对话聚类 95% CI | p |
|---|---:|---:|---:|---:|---:|
| 全部 1,986 题 | 46.29% | 46.31% | -0.03 | [-1.24, 1.41] | 0.9785 |
| 非对抗 1,540 题 | **36.90%** | 33.62% | **+3.28** | **[1.89, 4.80]** | **0.0020** |

这里 `[1.29, 5.26]` 不是当前对话聚类 Bootstrap 的最终区间。论文若写 dialogue-clustered，应使用 `[1.89, 4.80]`。两层分层 Bootstrap 的非对抗区间为 `[0.86, 5.72]`。

独立的向量检索对照结果如下，不应与最终问答 F1 混为同一指标：

| 检索单元 | Answer Hit@10 | Evidence Recall@10 | MRR |
|---|---:|---:|---:|
| Raw dialogue chunks + Contriever | 31.37% | **76.15%** | 0.1997 |
| Conditional states + Contriever | **51.45%** | 74.17% | **0.3399** |

准确表述：条件状态提高答案定位和排序质量，源证据召回略低但总体接近原始对话检索。

## 3. MemBench 同配置完整系统结果

主结果文件：

```text
long_memory_benchmark_runs/membench_ablation_full_qwen_8groups_20260715_current/summary.all.json
```

该目录包含同一完整配置下的八组结果。模型为 Qwen2.5-7B-Instruct，读取阶段启用程序化查询规划、结构化检索、执行器、实体画像和优先注入。

| 子集 | n | Strict Acc. | Value Acc. | Gold in State | Gold in Retrieval |
|---|---:|---:|---:|---:|---:|
| Subdataset 1 PS-FM 10k | 360 | 55.28% | 65.56% | 69.44% | 61.11% |
| Subdataset 1 OS-FM 1k | 280 | 70.71% | 74.29% | 71.43% | 62.86% |
| Subdataset 1 PS-RM 10k | 120 | 68.33% | 71.67% | 41.67% | 40.00% |
| Subdataset 1 OS-RM 1k | 60 | 80.00% | 83.33% | 35.00% | 35.00% |
| Subdataset 2 PS-FM 100k | 90 | 43.33% | 48.89% | 72.22% | 58.89% |
| Subdataset 2 OS-FM 10k | 84 | 70.24% | 72.62% | 72.62% | 57.14% |
| Subdataset 2 PS-RM 100k | 30 | 43.33% | 53.33% | 43.33% | 30.00% |
| Subdataset 2 OS-RM 10k | 15 | 73.33% | 73.33% | 46.67% | 40.00% |
| **全部** | **1,039** | **62.46%** | **68.53%** | **64.20%** | **55.92%** |

`docs/2026-07-14_alpsbench_membench_best_results.md` 中的 `62.75% / 69.68%` 是八个分组历史最佳目录的拼接汇总，不是同一冻结版本。它可以标注为“best per-group results”，但不能作为完整系统单次配置主结果。

该完整运行的平均读取时间为 0.582 s/read。写入阶段复用了已生成状态，因此没有可比较的 WT。另一个每组 2 条样本的 timing smoke 得到 RT 0.371 s/read、WT 0.369 s/turn，只能作为小样本效率估计，不能与主准确率伪装成同一次实验。

## 4. AlpsBench 完整链路结果与评分口径

Task 1--3 的同批主运行：

```text
AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714
```

设置：100 个共同 session；GPT-4.1-mini；每 5 轮写入；关闭 `preference_only`；Task 2 使用 Task 1 状态；Task 3 使用 Task 2 更新后状态；Task 3 为 d100。

| Task | n | 评估口径 | 结果 |
|---|---:|---|---:|
| Task 1 | 100 | 本地扩展 soft F1@0.30 | 53.15% |
| Task 1 | 100 | 本地 GPT-4.1-mini judge F1@0.30 | 53.67% |
| Task 2 | 100 | 本地扩展 soft F1@0.30 | 63.21% |
| Task 2 | 100 | 本地 GPT-4.1-mini judge F1@0.30 | 74.61% |
| Task 3 | 100 | selected-memory exact accuracy，d100 | 88.00% |

按 `docs/evaluation_metric.md` 描述的 legacy 四字段公式重新离线计算，同一批预测的结果为：

| Task | Precision | Recall | F1 |
|---|---:|---:|---:|
| Task 1 | 46.17% | 58.47% | 47.25% |
| Task 2 | 59.78% | 61.94% | 58.42% |

这只是对文档所述四字段 greedy matcher 的本地复算，不应写成官方服务器结果。仓库中的 `scripts/evaluate_soft.py` 当前为未跟踪的本地扩展评分器，权重为 label/value/type/confidence/preference/time/emotion = 0.35/0.35/0.10/0.05/0.05/0.05/0.05；它不是 unmodified official scorer。公共 `src/benchmark/metrics.py` 则是严格字段匹配代理。因此，现有 Table 2 必须标注为 local extended soft scorer 或 local LLM judge；若要写 official，必须另行获得并运行官方评估器。

历史记录中的 Task 1 `58.49%` 来自 dev50，Task 2 `81.63%` 和 Task 3 `95.00%` 来自 dev20。它们是不同小样本的阶段性最佳值，不能合并成完整系统主表。当前结果文件中也没有证据支持把 `74.88%` 写成 Task 1 的最终 F1。

Task 4 的完整写入、状态维护、实体画像、查询规划、检索、注入和最终回答链路使用以下目录，每个 ability 10 条，共 50 条：

```text
AlpsBench/runs/manual/pilotdeck_gpt41mini_task4_interval5_ablation_20260717_fullflow_dev10_v3
```

主指标为本地 GPT-4.1-mini answer-centric judge 的 `answer_correct_accuracy`，阈值 0.65。

| Ability | n | Answer accuracy |
|---|---:|---:|
| Ability 1 | 10 | 80.00% |
| Ability 2 | 10 | 50.00% |
| Ability 3 | 10 | 100.00% |
| Ability 4 | 10 | 90.00% |
| Ability 5 | 10 | 90.00% |
| **Overall** | **50** | **82.00%** |

这些是本地最终答案 judge 结果，不是 AlpsBench 官方隐藏评估结果。

## 5. Table 10 应拆分的结果

### 5.1 表示方式对照

数据为 MemBench 全部八组，共 1,039 题；固定原始事实、问题、规划器、执行器和注入预算，不调用模型。

| Representation | Gold in State | Injection coverage | Recall given State |
|---|---:|---:|---:|
| Textual conditional memory | 40.04% | 33.11% | 82.69% |
| Structured states without version evolution | 59.19% | 51.20% | 86.50% |
| Full CPMem | **59.19%** | **52.94%** | **89.43%** |

Full 相对 textual 的注入覆盖提升为 19.83 个百分点，95% CI `[17.42, 22.43]`；Full 相对无版本演化状态提升 1.73 个百分点，95% CI `[0.58, 2.89]`。

### 5.2 状态维护评估

| 数据与指标 | n | CPMem | Comparator |
|---|---:|---:|---:|
| MemBench paper-format knowledge-update 最终答案准确率 | 76 | 68.42% | w/o State Controller: 59.21% |
| ThirdAgent/knowledge_update/roles 更新值准确率 | 300 | 87.67% | - |
| ThirdAgent/knowledge_update/roles 更新后状态覆盖率 | 300 | 97.67% | - |
| ThirdAgent/knowledge_update/roles 更新后检索覆盖率 | 300 | 94.33% | - |
| AlpsBench Task 2 直接模型更新规划器决策准确率 | 290 decisions | 68.97% | Always Keep: 65.52% |
| AlpsBench Task 2 直接模型更新规划器 Macro-F1 | 290 decisions | 65.85% | Always Keep: 39.58% |

`68.97% / 65.85%` 是 AlpsBench 直接模型更新规划器的操作分类结果；`68.42% / 59.21%` 是 MemBench 最终问答准确率。二者不是同一个实验，也不是同一种指标。

## 6. 方法和消融定义核对

冲突解除规则应补入算法或附录：

> For a conflicted state, later evidence resolves the conflict only when it explicitly confirms one candidate or provides a durable correction. The selected value becomes the active version, while rejected alternatives and their evidence remain in the transition history.

该规则与当前实现一致：明确更新证据触发 `update`，旧候选被写入 previous values 和 transition history，新值变为 active。

`w/o Conditional Representation` 的准确实现定义应为：

> Serializes the subject, attribute, context, and value as flat text with independent flat keys. Conditional information may remain in the text but is no longer available as executable fields.

检索相关消融必须沿用代码名称：

| 代码参数 | 准确论文名称 | 实际作用 |
|---|---|---|
| `no_query_planner` | w/o Query Planner | 固定为直接查询计划，仍保留检索和执行器 |
| `no_executor` | w/o Executor | 保留查询规划与候选检索，不执行结构化操作 |
| `no_query_executor` | w/o Query-aware Retrieval and Execution | 关闭查询感知结构化路径，退回基础召回 |

因此当前的 `-Analyzer / -Retriever / -A+R` 不对应实际参数，应改回上表名称。代码中没有独立的 `no_retriever` 消融。

同一套 1,039 题消融的完整结果为：

| Variant | Strict Acc. | Value Acc. |
|---|---:|---:|
| w/o Conditional Representation | 54.48% | 59.77% |
| w/o State Controller | 61.12% | 67.28% |
| w/o Entity Profile | 58.23% | 64.87% |
| w/o Query Planner | 51.68% | 60.44% |
| w/o Executor | 52.55% | 58.42% |
| w/o Query-aware Retrieval and Execution | 35.51% | 38.79% |
| w/o Priority-guided Injection | 62.18% | **68.62%** |
| **Full CPMem** | **62.46%** | 68.53% |

优先注入消融的 Value Acc. 比完整系统高 0.09 个百分点，属于近似持平，不能声称该组件在 Value Acc. 上产生稳定正增益。它的作用需要结合严格准确率、执行可控性或其他独立指标表述。

## 7. 论文中应采用的限定表述

- LoCoMo：CPMem 在全量数据上与 raw-dialogue BM25 相当，在非对抗问题上取得统计显著提升。
- 检索：条件状态提高 Answer Hit@10 和 MRR；Evidence Recall@10 从 76.15% 变为 74.17%，应如实报告为近似水平而非全面提升。
- Token 预算：应写“1,024 tokens 后 Overall F1 收益递减，且具有较好的性能、上下文长度和延迟折中”，不能写“完全饱和”。
- 受控语义测试 8/8 只证明确定性状态语义正确，不代表开放自然语言中的条件识别准确率为 100%。
- AlpsBench：在官方评估器未重新运行前，不得写 `unmodified official benchmark scorer`。
