# 条件作为状态身份的受控实验

日期：2026-09-08，Asia/Shanghai。

## 实验目的

区分结构化抽取本身、条件文本、可执行条件字段和条件状态身份的作用。独立实验入口，不修改在线记忆系统和已有实验输出。

## 四组对照

| 标识 | 状态键 | 可执行条件字段 | 注入中的条件 |
|---|---|---|---|
| unconditional | subject + attribute | scope 固定 long_term，删除 context | 不额外序列化条件 |
| condition_text | subject + attribute | 同上 | 活跃事实的原始 scope/context 作为普通文本 |
| key_only_removed | subject + attribute | 保留原始 scope/context | 保留结构化条件 |
| full | subject + attribute + scope + context | 保留原始 scope/context | 保留结构化条件 |

所有组保持 kind、value、canonicalValue、evidence、置信度、来源轮次和时间相同。所有组均通过同一个状态构建器从原始 facts 重建，不能只让完整版复用已有 states。

状态键去掉条件后，同主体、同属性但不同条件的事实进入同一组，继续由同一状态控制器决定 reinforce/update/exception/conflict。不人为指定最新值胜出，不强制所有事实各占一个独立键。无条件组和条件文本组的状态构建结果相同，仅输出序列化不同。

full 对比 key_only_removed 是隔离状态身份的主要对比；其他对比同时涉及可执行条件访问，不能只归因为状态键。

证据原文在所有组保持可访问，原文可能自然包含条件表达。删除结构化条件不等于从证据中删除所有条件语义。控制器仍可根据原始证据识别例外或更新信号。

## 数据及固定参数

- MemBench 论文格式八组，1,039 个问题：PS-FM 360/90，PS-RM 120/30，OS-FM 280/84，OS-RM 60/15。
- 事实来源：既有 Qwen2.5-7B-Instruct 抽取快照。
- 定位快照：`long_memory_benchmark_runs/membench_ablation_full_qwen_8groups_20260715_current/<group>/traces.jsonl`。
- 同一问题的四组共用一个程序查询计划、同一混合检索函数和同一执行器。
- 候选预算：40 条；注入状态预算：10 条；执行器证据优先，同样作用于所有组。
- 总记忆上下文预算：1,024 个 cl100k_base tokens，包含执行器结果、状态及证据，尾部确定性截断。
- cl100k_base 是本实验统一预算单位，不宣称等于 Qwen 原生 tokenizer 的 token 数。
- 每条状态按相同规则显示最近一条有效历史证据。
- 不重新抽取，不调用最终答案模型，不调用 LLM judge，模型调用次数为零。

## 指标与限制

1. 当前值覆盖：只检查 state.value，不把 previous values 或未展示历史算作当前值。
2. 候选覆盖：检查候选实际序列化内容。
3. 注入覆盖：检查预算截断后的真实 context 文本。
4. 执行器答案覆盖：程序结果是否包含目标答案，不等同于最终答案准确率。
5. 状态数量、冲突状态数量、更新转移数量和平均注入 tokens。
6. 按八组分别报告；额外报告存在跨条件键合并的 case 子集。
7. full 与其他组逐题配对，报告改善/退化数量及按 group/session 聚类的 95% 百分位 Bootstrap 区间，10,000 次，种子 20260908。

覆盖采用 NFKC、小写、标点空白归一化后的单向完整词项序列包含，拒绝空字符串、反向包含和词内子串。它是答案定位代理指标，不是语义正确性、状态操作正确性或最终问答准确率。对于归纳类答案，该指标可能偏保守。

跨条件子集的定义只依赖输入 facts：同一 subject/attribute 存在多个 scope/context。该定义不保证问题正好询问这些冲突属性，分析时需保留这一限制。所有样本都保留，无按 gold 筛选。

预算上限一致，实际 token 数可能不同，将一并报告。证据访问规则一致，但状态合并会改变最终被选择的证据，这是状态身份改变的下游效应。

## 入口与产物

```bash
cd /home/wangbinrui/research_projects/agent_project/PilotDeck
node --import tsx scripts/evaluate-condition-identity.ts \
  --output ../experimental_results/2026-09-08_condition_identity \
  --top-k 10 --token-budget 1024
```

`--limit-per-group 1` 用于八组各一条通路验证；正式实验省略该参数。`--root` 可指定 agent_project 根目录。

正式 tmux：`membench_condition_identity_20260908`。

日志：`/tmp/membench_condition_identity_20260908.log`。

产物：`experimental_results/2026-09-08_condition_identity/` 下的 `summary.json`、`report.md` 和八个 `*.rows.jsonl`。逐题记录包含实际上下文和原始事实 SHA256；汇总包含输入路径、样本文件 SHA256、脚本 SHA256、全部固定参数及配对统计。

## 已完成验证

- TypeScript 类型检查通过。
- 测试覆盖：移除状态键条件产生跨条件冲突；仅移除状态键不改变原始语义字段；无条件组与条件文本组具有相同状态转移；单向答案匹配拒绝误命中。
- 八组各一条、四个变体均成功运行。该八条只用于通路验证，不作论文性能结论。
- 正式 1,039 题已用 tmux 启动，最终结果以生成的 summary.json 为准。

本轮固定了新的严格注入口径和统一预算，不能把新数字与此前 33.11/51.20/52.94 直接当作同一实验比较。若主要对比无改善，也应报告其差值及置信区间，并相应收窄条件身份收益的主张。
