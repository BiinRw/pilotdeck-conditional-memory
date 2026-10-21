# ECSMem Reproducibility Parameters

记录时间：2026-09-03

本文档根据当前实验脚本、模型配置和结果文件恢复论文所需的复现参数。论文中不应再保留“关键参数未保存”的表述。

## 1. 版本与模型

### 1.1 数据集代码版本

| 数据集 | 仓库 | 本地提交 |
|---|---|---|
| MemBench | `import-myself/Membench` | `f66d8d1028d3f68627d00f77a967b93fbb8694b6` |
| AlpsBench | `ThisIsCosine/AlpsBench` | `90eaf5df62ee828d5d8b76dc3d4e855394984967` |
| LoCoMo | `snap-research/LoCoMo` | `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` |

注意：MemBench 目录新增了论文数据压缩包及解压目录，AlpsBench 的本地评测数据和脚本存在修改，LoCoMo 工作树干净。论文发布复现包时应固定实际输入文件的校验和，而不能只报告上游提交号。

### 1.2 软件环境

| 软件 | 版本 |
|---|---:|
| Python | 3.12.2 |
| PyTorch | 2.5.1 |
| Transformers | 4.57.1 |
| NumPy | 1.26.4 |
| CUDA runtime used by PyTorch | 12.4 |
| cuDNN | 9.1.0 |
| Node.js | 24.14.1 |
| npm | 11.11.0 |

### 1.3 基础模型

| 用途 | 模型 | 上下文上限 | 服务方式 |
|---|---|---:|---|
| MemBench、LoCoMo 主实验 | `Qwen/Qwen2.5-7B-Instruct` | 32,768 tokens | 本地 OpenAI-compatible 服务 |
| AlpsBench 主实验 | `gpt-4.1-mini` 或对应表中标明的 `gpt-5-mini` | 128K / 400K | OpenAI-compatible API |
| LoCoMo 稠密检索 | `facebook/contriever` | 模型上限 512，实验截断 384 | Transformers 本地推理 |

本地 Contriever 权重由以下哈希唯一标识：

```text
model.safetensors  SHA256 1fd5db87456c0879d8dae3f9b4a012714273fa37da0199b24582b0c6a35bbd44
config.json        SHA256 7a577f28fdb160085d94af814c9a51225514b5d61b6a5062748ade8ca09d3b42
tokenizer.json     SHA256 d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66
```

Contriever 使用最后一层隐状态的 attention-mask mean pooling，并对输出向量进行 L2 归一化；查询与记忆采用点积计算余弦相似度。批大小为 16，最大输入长度为 384，在 CPU 上完成离线编码。

### 1.4 Qwen 推理配置

- 权重：`Qwen/Qwen2.5-7B-Instruct`。
- 数据类型：`bfloat16`。
- 使用模型自带 chat template，并设置 `add_generation_prompt=true`。
- `temperature=0`，因此采用 greedy decoding；`top_p=1.0` 但在非采样模式下不生效。
- EOS 使用模型 `generation_config.eos_token_id`，允许提前停止，并非强制生成至最大长度。
- 服务端生成上限为 4,096 tokens。
- LoCoMo 最终问答的客户端上限为 96 tokens。
- MemBench 最终问答的配置上限为 4,096 tokens，实际生成可由 EOS 提前结束。

## 2. 写入阶段参数

### 2.1 MemBench

完整八组准确率实验采用：

| 参数 | 数值 |
|---|---:|
| 结构化抽取批大小 | 1 turn |
| 抽取最大输出 | 4,000 tokens |
| 抽取温度 | 0 |
| 聚合模式 | program executor |
| 实体消解器 | 关闭 |
| 模型查询规划器 | 关闭；使用程序化查询规划 |
| 状态消融模式 | `full` |

RT/WT 小样本计时实验单独采用 `structured-batch-size=32`。因此计时表中的 WT 应报告为总批处理时间除以历史 turn 数所得的秒/turn，不能把它描述成准确率实验的写入批大小。

### 2.2 LoCoMo

Qwen 主状态构建运行采用：

| 参数 | 数值 |
|---|---:|
| 结构化抽取批大小 | 5 turns |
| 抽取最大输出 | 4,096 tokens |
| 实体消解最大输出 | 2,048 tokens |
| 模型查询规划最大输出 | 1,200 tokens |
| 抽取、消解、规划温度 | 0 |

`gpt-4.1-mini` 抽取消融采用每 turn 一次抽取、最大输出 2,048 tokens，并关闭额外实体消解器和模型查询规划器。

### 2.3 AlpsBench

正式条件记忆链路应采用广义用户记忆准入，而不是 `preference_only`：

| 参数 | 数值 |
|---|---|
| 记忆模式 | `read_write` |
| 实验设置 | `conditional_memory` |
| Task 1 工作流 | `replay` |
| 主写入间隔 | 每 5 个用户轮次形成一个非重叠窗口 |
| 尾部不足 5 轮 | 仍执行一次抽取 |
| Task 1 紧凑逐轮抽取最大输出 | 2,000 tokens |
| Task 1 replay 抽取最大输出 | 4,000 tokens |
| Task 4 最终结构化回答最大输出 | 2,400 tokens |
| 温度 | 0 |
| thinking | 关闭 |

写入间隔消融分别取 1、5、10 个用户轮次；除该变量外复用相同数据、模型和下游状态处理流程。

## 3. LoCoMo 检索参数

### 3.1 BM25

BM25 参数为 `k1=1.5`、`b=0.75`。分词器执行以下操作：

1. 文本转小写。
2. 使用正则 `[a-z0-9]+` 提取英文词项和数字。
3. 删除长度不超过 1 的词项。
4. 删除代码中固定的英文停用词表。

IDF 使用：

```text
log(1 + (N - df + 0.5) / (df + 0.5))
```

### 3.2 LoCoMo 离线混合检索

LoCoMo 的 RRF 定义为：

```text
score(d) = sum_b w_b / (60 + rank_b(d))
```

其中 rank 从 1 开始，`kappa_RRF=60`。各分支权重为：

| 分支 | 权重 |
|---|---:|
| 程序检索 | 1.00 |
| Contriever 稠密检索 | 1.00 |
| BM25 词项检索 | 0.80 |
| 模型规划扩展分支 | 0.35 |

候选参数：`dense_k=20`、`lexical_k=20`、最终状态 `top_k=10`、原始证据回退 `fallback_k=50`。注入上下文的 token budget 为 1,024，最终回答上限为 96 tokens。

### 3.3 在线结构化检索

主系统在线读取路径使用另一套较小的 RRF 常数，不应与 LoCoMo 离线实验混写：

```text
score(d) = sum_b w_b / (20 + rank_b(d))
```

有向量服务时，结构化分支权重为 2.0，向量分支为 1.2。无外部向量服务时，程序结构分支、内部语义分支和词项分支的权重分别为 2.0、1.2 和 0.7。向量候选最低余弦相似度为 0.1，候选池为最终预算的 3 倍且不少于 24 条。

不同查询计划的状态检索预算分别为：直接查询 12、反向查询 16、转换 10、比较 12 至 32、聚合 64、推荐 20、抽象 24。

## 4. 消融实验的精确定义

| 消融 | 删除内容 | 替代路径 |
|---|---|---|
| w/o Conditional Representation | 删除可执行的 subject-attribute-context 条件键 | 将原 subject、attribute、context 和 value 拼成普通文本；每条事实使用独立 flat key，后续流程保持不变 |
| w/o State Controller | 删除同键合并、版本更新、强化、冲突和例外处理 | 每条抽取事实直接成为独立 active state，只保留一次 create history |
| w/o Entity Profile | 删除由状态派生的实体级聚合视图 | executor 仅访问状态项，并设置 `useEntityProfiles=false` |
| w/o Query Planner | 删除查询类型路由 | 使用固定 `direct_lookup` 计划；仍从原问题推断基础 subject/attribute，并保留 executor |
| w/o Executor | 删除聚合、比较、反向查询、转换等确定性执行结果 | 保留查询计划和候选检索，由最终模型根据检索候选生成答案 |
| w/o Query Planner and Executor | 删除完整结构化执行读取路径 | 使用原问题的基础结构化查询并取最多 6 条状态，不进行计划扩展、实体画像执行或程序答案生成 |
| w/o Priority-guided Injection | 保留 executor 结果，但取消执行状态优先提升、可靠结果下的 fallback suppression，并把结果降级为普通候选证据 | 最终模型同时接收普通候选和非优先 executor evidence |

重要实现核查：当前 `w/o Priority-guided Injection` 仍可能被 `structuredExecutorAnswerOverride()` 直接覆盖为 executor 的高置信选项。因此它尚不是完全干净的“去优先注入”消融。论文正式报告前应让该模式同时禁止最终 override，并重新计算该行；否则应将名称改为“w/o retrieval-side priority”。

`w/o Conditional Representation` 删除的是条件字段的可执行结构，而不是从文本中抹去条件语义。这是“结构化条件表示”消融，不应写成“完全移除所有条件信息”。

## 5. 中间指标的操作性定义

### 5.1 Answer Hit@k

对每个非对抗问题，若前 k 个检索状态中至少一项的 current value、canonical value、history value 或 evidence 与 gold answer 匹配，则记为 1，否则为 0。文本先转小写并删除标点；匹配条件为规范化后相等、任一字符串包含另一字符串，或长度至少为 5 的数字序列完全一致。最终指标是问题级命中的宏平均。

### 5.2 Evidence Recall@k

从前 k 个状态的 `sourceTurnId`、history、transition 和 source fact 中恢复来源 turn ID。对单个问题：

```text
EvidenceRecall@k(q) = |RetrievedTurnIds@k(q) intersect GoldTurnIds(q)| / |GoldTurnIds(q)|
```

多证据问题按 gold turn ID 的覆盖比例计算。Macro Recall 是各问题 Recall 的算术平均；Micro Recall 是所有问题已覆盖 gold turn 总数除以 gold turn 总数。

### 5.3 Gold in State / State Hit

若完整状态库中至少存在一个满足 Answer Hit 所用规范化匹配规则的状态，则该问题 `Gold in State=1`。论文若使用 `State Hit`，应明确它与这一布尔事件同义。分母为参与该指标计算的问题数，而不是状态数。

### 5.4 Gold in Retrieved / Retrieval Hit

若最终注入前选中的状态集合中至少存在一个答案匹配状态，则 `Gold in Retrieved=1`。论文若使用 `Retrieval Hit`，应明确它与这一布尔事件同义。该指标的分母为全部参与问题。

### 5.5 Answer Recall Given State

该指标只在 `Gold in State=1` 的问题上计算：

```text
AnswerRecallGivenState@k = # questions with GoldInState=1 and AnswerHit@k=1
                           / # questions with GoldInState=1
```

它用于隔离读取阶段性能，不受写入阶段未入库问题直接影响。

### 5.6 Reflective Evidence Recall

MemBench reflective memory 使用 gold evidence turn ID。系统首先按 source ID 判断覆盖；若 source ID 不可用，再以规范化 evidence 文本对齐，要求包含关系成立，或长度足够的词项集合重叠率不低于 0.8。论文同时报告 macro recall 和按 gold turn 汇总的 micro recall时，应明确主表采用哪一种。

### 5.7 对抗问题

LoCoMo category 5 没有答案承载状态，因此不纳入 Answer Hit、Gold in State、Retrieval Hit 和 Answer Recall Given State 的主定位统计。其最终问答单独评估拒答：输出包含 `No information available` 或 `not mentioned` 记为正确。无 gold evidence 时，代码中的 evidence recall 占位值为 1.0，因此不得把对抗问题混入 Evidence Recall 主表。

## 6. AlpsBench 评估口径

Task 1/2 的本地 soft scorer 对所有 gold-prediction memory pair 计算分数并进行一对一 greedy matching。当前实现为：

```text
pair_score = 0.35 label_similarity
           + 0.35 value_similarity
           + 0.10 type_match
           + 0.05 confidence_score
           + 0.05 preference_attitude_match
           + 0.05 time_scope_match
           + 0.05 emotion_match
```

其中 `value_similarity = 0.6 * token_jaccard + 0.4 * sequence_ratio`，接受阈值为 0.30。匹配数作为 TP，未匹配预测为 FP，未匹配 gold 为 FN；样本级 precision、recall、F1 再做宏平均。

注意：AlpsBench 文档描述的 legacy 默认公式是 label/value/type/confidence 四项权重 0.40/0.40/0.10/0.10，并支持 greedy 或 Hungarian matching；当前 `evaluate_soft.py` 是扩展后的本地代理评估器。论文必须把两者分开命名，不能把扩展 scorer 的结果直接称为官方指标。

LLM-as-judge 评估按每个 gold memory 寻找语义覆盖最强的预测项。覆盖分数在 0 至 1 之间，达到设定阈值且存在有效预测索引时记为命中；Task 1/2 的结果同时报告宏平均和汇总计数得到的 micro precision/recall。Task 4 的主指标是最终答案二元正确率，judge score 达到 0.65 且 `answer_correct=true` 才记为正确。

## 7. 基线来源的论文写法

每个结果表应在题注或表下注明来源，推荐采用以下固定格式：

- MemBench：非 ECSMem 行若来自原论文，写为 “Baseline results are transcribed from the original MemBench paper; ECSMem is evaluated locally on the authors' released data split.”
- LoCoMo：发布模型和 RAG-D/RAG-O 行写为来自原 LoCoMo 论文；ECSMem 行为本地运行。由于回答模型不同，该表是跨模型参考比较，不是严格同骨干比较。
- AlpsBench：原论文或 leaderboard 行分别明确标注；本地 soft scorer 和本地 LLM judge 结果必须单独列出，不能与官方 evaluator 分数混为同一列。
- Same-backbone 表：仅当两种方法确实使用同一答案模型、同一问题集合、同一解码参数和同一候选预算时，才能称为 controlled comparison。

当前无法仅从代码判断论文 Table 2、Table 3 和 Table 4 中每一行究竟是引用还是本地重跑。提交前必须逐行增加 `Source` 字段或在表注中列出行范围及对应引用。

## 8. 提交前必须处理的复现风险

1. 当前 ECSMem 核心实现和大量实验脚本仍是未提交修改，现有 Git HEAD 不能代表论文实验版本。应提交最终代码并在论文附录记录 commit hash。
2. OpenAI 配置文件中仍存在明文 API key。发布前必须轮换密钥、从工作树和 Git 历史中移除，并改为环境变量读取。
3. 修复 `w/o Priority-guided Injection` 仍触发 executor answer override 的问题，或收窄该消融名称和结论。
4. 对修改过的 benchmark 数据文件生成 SHA256 清单，随复现包发布。
5. 明确主表使用官方评估、扩展 soft scorer 还是 LLM judge，避免不同口径共用同一指标名称。
