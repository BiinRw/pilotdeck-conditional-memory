# CPMem 核心主张补强实验

时间：2026-09-04（Asia/Shanghai）

## 1. 实验目的

本轮实验直接验证四个问题：

1. 状态控制器能否正确执行创建、保留、更新、例外和冲突处理；
2. 结构化条件表示与版本演化是否分别带来可测增益；
3. LoCoMo 上的主要差异是否具有统计显著性；
4. ECSMem 在不同记忆注入预算下的准确率与开销关系。

## 2. 状态转移语义评估

### 2.1 AlpsBench Task 2 自然样本

- 数据：`dev_common100` 中 Task 2 的 100 个共同会话。
- 已有状态来源：GPT-4.1-mini，每 5 轮写入一次，关闭 `preference_only`。
- 输入：Task 2 旧记忆、更新对话和直接模型更新规划器生成的更新计划。
- 评估对象：直接模型规划器对旧记忆的 `keep/update/delete` 决策、更新目标、更新值和新增记忆。该结果不是独立程序状态控制器的准确率。
- 更新值与新增值采用局部词项相似度，阈值为 0.30；该值相似度仅是诊断指标，不等同于 AlpsBench 的 LLM-as-judge。

| 指标 | 结果 |
|---|---:|
| 会话数 | 100 |
| 旧记忆决策数 | 290 |
| 直接模型规划器决策准确率 | 68.97% |
| 直接模型规划器宏平均 F1 | 65.85% |
| 保留 F1（190 条） | 84.63% |
| 更新 Precision / Recall / F1（100 条） | 88.89% / 32.00% / 47.06% |
| 更新值命中率（阈值 0.30） | 22.00% |
| 新增记忆 Precision / Recall / F1（阈值 0.30） | 9.68% / 12.00% / 10.71% |

同一标签集上的 `Always Keep` 基线准确率为 65.52%，宏平均 F1 为 39.58%。直接模型规划器相对该基线的准确率仅提高 3.45 个百分点，但宏平均 F1 提高 26.27 个百分点，说明主要收益来自识别部分更新，而不是类别分布。Task 2 的这批样本没有真实删除标签，因此不能据此报告删除准确率。当前最明显的问题是更新召回不足，而非更新决策精度不足。

### 2.2 受控状态机语义测试

使用 8 个确定性受控场景直接调用状态控制器和执行器，不调用语言模型。

| 语义能力 | 结果 |
|---|---:|
| 长期值更新并保留旧值 | 通过 |
| 局部例外识别 | 通过 |
| 局部条件下例外覆盖默认值 | 通过 |
| 离开局部条件后恢复默认值 | 通过 |
| 未解决冲突识别 | 通过 |
| 后续明确证据解除冲突 | 通过 |
| 不同条件下并行状态 | 通过 |
| 历史问题选择旧版本 | 通过 |
| 总计 | **8/8（100.00%）** |

修复后，状态库为被替代值保存有效时间区间，为短期例外保存独立的适用条件；查询规划器识别局部条件和历史关系，执行器在读取前投影出当前问题下的有效值。上述测试经过真实的查询规划和执行链路，不只是检查内部字段。

## 3. 条件表示与版本演化受控对比

### 3.1 设置

- 数据：MemBench 论文格式全部 8 组，共 1,039 个问题。
- 状态来源：同一批 Qwen2.5-7B-Instruct 已抽取事实和持久化快照。
- 固定项：原始事实、问题、选项、查询规划器、混合检索器、执行器和注入预算。
- 不调用语言模型，不重新抽取状态。
- 三个变体：
  - `Textual Conditional Memory`：条件和值仅序列化为普通文本，每条事实独立存放；
  - `Conditional State w/o Evolution`：保留结构化条件键，但不执行合并、更新、冲突和版本演化；
  - `Full ECSMem`：结构化条件键与完整状态演化均启用。
- `Gold in State`：答案值是否存在于状态或状态历史。
- `Gold in Injected Context`：答案值是否进入最终注入集合。
- `Recall given State`：在答案已经入库的样本中，答案进入注入集合的比例。

| 方法 | Gold in State | Gold in Injected Context | Recall given State |
|---|---:|---:|---:|
| Textual Conditional Memory | 40.04% | 33.11% | 82.69% |
| Conditional State w/o Evolution | 59.19% | 51.20% | 86.50% |
| Full ECSMem | **59.19%** | **52.94%** | **89.43%** |

按记忆场景拆分的注入覆盖率如下。

| 方法 | PS-FM（450） | OS-FM（364） | PS-RM（150） | OS-RM（75） |
|---|---:|---:|---:|---:|
| Textual Conditional Memory | 35.33% | 30.49% | 31.33% | 36.00% |
| Conditional State w/o Evolution | 52.00% | **60.44%** | 34.00% | 36.00% |
| Full ECSMem | **56.22%** | 58.52% | **38.00%** | 36.00% |

### 3.2 成对显著性

采用按问题配对的非参数百分位 Bootstrap，重采样 10,000 次，随机种子 `20260904`，报告双侧 95% 置信区间。

| 对比（Gold in Injected Context） | 平均差值 | 95% CI |
|---|---:|---:|
| Full ECSMem - Textual Conditional Memory | +19.83 个百分点 | [17.42, 22.43] |
| Full ECSMem - Conditional State w/o Evolution | +1.73 个百分点 | [0.58, 2.89] |

条件结构相对文本条件记忆的增益较大且显著。版本演化的总体增益较小但显著，并且存在子集差异：它改善 PS-FM 和 PS-RM，但在 OS-FM 上略有下降。因此论文中应表述为“总体改善检索注入覆盖”，不应声称所有场景均单调提升。

## 4. LoCoMo 成对统计检验

### 4.1 设置

- 数据：LoCoMo 全量 1,986 个问题；另报告排除 446 个对抗问题后的 1,540 个问题。
- 方法 A：CPMem evidence-aware conditional state v2，Top-10。
- 方法 B：原始对话 BM25，Top-10。
- 最终回答模型：Qwen2.5-7B-Instruct。
- 指标：LoCoMo 官方分类感知回答 F1。
- 统计方法：按对话进行成对聚类 Bootstrap，并补充对话-问题两层分层 Bootstrap；10,000 次，种子 `20260904`，95% 置信区间。LoCoMo 的 10 个对话作为独立聚类单元。

| 测试范围 | CPMem | 原始对话 BM25 | 差值 | 聚类 95% CI | 精确符号翻转检验 p |
|---|---:|---:|---:|---:|---:|
| 全部 1,986 题 | 46.29% | 46.31% | -0.03 个百分点 | [-1.24, 1.41] | 0.9785 |
| 排除对抗问题，1,540 题 | **36.90%** | 33.62% | **+3.28 个百分点** | **[1.89, 4.80]** | **0.0020** |

排除对抗问题后的两层分层 Bootstrap 95% CI 为 [0.86, 5.72] 个百分点，结论仍显著。全量差异不显著。LoCoMo 对抗题主要奖励固定拒答，原始 BM25 更容易不提供可回答状态；更多有效记忆会降低固定拒答命中率。因此不应声称 CPMem 在 LoCoMo 全量上优于 BM25，可以声称其在非对抗长期记忆问答上取得显著提升。

## 5. 注入 Token 预算敏感性

### 5.1 设置

- 母集：LoCoMo 全量 1,986 题。
- 样本：固定随机抽样 500 题，种子 `20260904`。
- 类别：多跳 81、时间 88、开放域 23、单跳 203、对抗 105。
- 固定候选：先构建 2,048-token 上限的统一排序上下文，再从尾部确定性截断到 1,024、512 和 256；候选排序完全一致。
- 检索：`state_evidence_fallback`，状态 Top-10，dense-k=20，lexical-k=20，fallback-k=50。
- 融合权重：程序检索 1.0、Contriever 向量检索 1.0、BM25 0.8、已有查询规划结果 0.35。
- 向量模型：本地 `facebook/contriever`，CPU，最大输入 384 tokens。
- 回答模型：Qwen2.5-7B-Instruct，BF16，温度 0，采样关闭，最大输出 96 tokens，使用官方 chat template 和 EOS。
- 模型最大上下文：32,768 tokens；实验变量仅为记忆注入输入预算。
- 所有 2,000 次回答均成功，无 API 错误。

| 预算上限 | 实际平均输入 Tokens | 全部 F1 | 排除对抗 F1 | 平均回答时间 |
|---:|---:|---:|---:|---:|
| 256 | 243.97 | 34.49% | 20.87% | 0.124 s |
| 512 | 480.82 | 44.81% | 33.94% | 0.149 s |
| 1,024 | 994.83 | 47.23% | 37.50% | 0.202 s |
| 2,048 | 2,033.49 | **47.90%** | **40.89%** | 0.309 s |

全部问题上的相邻预算成对 Bootstrap 结果：

| 对比 | F1 差值 | 95% CI |
|---|---:|---:|
| 512 - 256 | +10.32 个百分点 | [7.54, 13.18] |
| 1,024 - 512 | +2.42 个百分点 | [0.38, 4.54] |
| 2,048 - 1,024 | +0.67 个百分点 | [-1.70, 3.07] |

在全量指标上，1,024 tokens 以后增益不显著；在排除对抗问题后，2,048 相比 1,024 仍提升 3.38 个百分点，95% CI 为 [1.07, 5.75]。因此 1,024 tokens 是兼顾总体效果、延迟和拒答鲁棒性的默认预算，2,048 更适合强调可回答问题覆盖的设置。

主实验全量 1,986 题的 46.29% 与预算实验固定 500 题的 47.23% 不应直接比较。将主实验限制到完全相同的 500 个问题后，其 F1 为 47.15%，与预算实验 1,024-token 结果仅相差 0.08 个百分点，95% CI 为 [-2.51, 2.68]，差异不显著。因此数值差异来自样本范围，而不是默认配置不一致。

## 6. LoCoMo 时间推理状态语义重放

- 数据：LoCoMo 时间推理全量 321 题。
- 状态：Qwen2.5-7B-Instruct 每 5 轮写入的 evidence-aware state v2；不重新抽取。
- 检索：`state_evidence_fallback`，状态 Top-10，dense-k=20，lexical-k=20，fallback-k=50。
- 注入预算：1,024 tokens。
- 修改：历史型问题在状态行中加入紧凑版本时间线，并将答案覆盖严格改为检查实际注入文本，不再检查未展示的内部状态历史。
- 模型调用：0；本轮只重建真实注入上下文，未重新生成最终答案。

| 指标 | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| 实际注入文本答案覆盖 | 28.04%（90/321） | 27.41%（88/321） | -0.62 个百分点 |
| 证据召回 | 69.44% | 69.03% | -0.42 个百分点 |
| 平均输入 Tokens | 1,010.57 | 1,011.74 | +1.17 |
| 检测为历史版本型问题 | - | 27/321 | - |

逐题对照中，4 题由未覆盖变为覆盖，6 题由覆盖变为未覆盖；在 27 条注入版本时间线的问题中，分别为 1 条改善、2 条退化。该结果表明，版本时间线能够表达历史版本，但不是 LoCoMo 时间推理的主要瓶颈。Qwen 状态库中的时间类答案入库率仅为 22.43%，多数失败来自相对时间归一化、事件与日期绑定及时间事实抽取不足。额外时间线还会轻微挤占原始证据预算，因此不应声称该修改提升了 LoCoMo 时间类性能。

## 7. 运行环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 24GB，实验使用 GPU 3 |
| GPU 驱动 | 590.48.01 |
| Python | 3.12.2 |
| Node.js / npm | 24.14.1 / 11.11.0 |
| PyTorch | 2.5.1+cu124 |
| Transformers | 4.57.1 |
| NumPy / NLTK | 1.26.4 / 3.9.1 |
| 本地服务 | 项目内 OpenAI-compatible Transformers server |

本机 vLLM 自定义 CUDA 算子与当前环境不兼容，因此本轮 Qwen 推理使用项目内 Transformers 服务。服务使用 `apply_chat_template(..., add_generation_prompt=True)`，并配置模型 EOS；生成不会强制达到最大输出长度。

## 8. 复现入口

```bash
# AlpsBench Task 2 状态转移诊断
python scripts/evaluate-alpsbench-transition-semantics.py \
  --input ../AlpsBench/benchmark_data/dev_common100/task2/model_input.jsonl \
  --reference ../AlpsBench/benchmark_data/dev_common100/task2/reference_output.jsonl \
  --diagnostics ../AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714/task23/diagnostics.jsonl \
  --output-dir ../experimental_results/2026-09-04_alpsbench_transition_semantics_common100 \
  --value-threshold 0.30

# 受控状态机语义测试
node dist/scripts/evaluate-controlled-transition-semantics.js \
  ../experimental_results/2026-09-04_controlled_transition_semantics/summary.json

# MemBench 表示控制实验，替换 group、cases 和 variant 可重放全部 8 组
node dist/scripts/evaluate-membench-hybrid-retrieval.js \
  --cases <group-cases.jsonl> \
  --traces <persistent-group-traces.jsonl> \
  --output <output.json> \
  --variant full

# LoCoMo token 预算曲线
bash scripts/run-locomo-token-budget-curve.sh

# 成对 Bootstrap
python scripts/paired-bootstrap.py \
  --a <method-a-predictions.jsonl> \
  --b <method-b-predictions.jsonl> \
  --metric-key official_f1 \
  --samples 10000 \
  --seed 20260904 \
  --output <result.json>
```

## 9. 对论文主张的影响

可以加强的主张：结构化条件身份相对文本条件记忆显著提高状态保真度和注入覆盖；版本演化在总体上提供较小但显著的额外增益；CPMem 在非对抗长期记忆问答上相对原始 BM25 有显著提升；约 1K token 的注入预算已获得较好的总体效果与延迟平衡；受控实验验证了局部例外激活、默认状态恢复和历史版本读取的执行语义。

需要保留限制性表述：8 条受控用例只验证确定性语义，不代表自然语言条件解析在开放场景中的准确率；Task 2 的更新召回仍然偏低；LoCoMo 全量结果与原始对话 BM25 无显著差异。
