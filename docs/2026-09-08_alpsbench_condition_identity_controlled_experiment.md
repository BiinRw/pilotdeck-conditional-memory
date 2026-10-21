# AlpsBench 条件身份离线对照

记录日期：2026-09-08。

## 数据与目的

- 数据：`AlpsBench/benchmark_data/dev_common100`，100 个共同会话，Task 1 参考记忆和 Task 3 d100 查询、候选记忆。
- 固定抽取来源：`AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714/task1/traces`。
- 来源配置：GPT-4.1-mini，每 5 个用户轮次抽取，关闭 preference-only。本实验直接读取各窗口保存的原始事实，不重新抽取、不读取 gold 构建状态、不调用模型。
- 目的：检验相同事实在条件身份被保留或移除时，记忆保留与检索是否变化。不是寻找能使某一组胜出的样例。

## 四组对照

| 组别 | 状态键 | 可执行条件 | 注入条件文本 |
|---|---|---|---|
| unconditional | 主体、属性 | 无 | 不额外添加 |
| condition_text | 主体、属性 | 无 | 有 |
| key_only_removed | 主体、属性 | 保留 | 有 |
| full | 主体、属性、范围、上下文 | 保留 | 有 |

所有组保留原始 value/evidence，因此“无条件”不意味着删除原文中所有条件词。仅 `full` 与 `key_only_removed` 隔离状态身份差异；其余对照同时改变下游可执行条件访问。

## 实现与统一设置

入口：`scripts/evaluate-alps-condition-identity.ts`。

使用与 MemBench 条件身份实验相同的 `projectFacts`、结构化状态控制器、程序查询规划、混合检索、执行器和上下文格式。AlpsBench 原始事实通过独立适配器接入：保留 dimension、condition、scope、value、evidence；因旧格式无独立 subject，固定为 user。按已保存抽取窗口顺序重放，不从文字猜测实体、不从 gold 补字段。

**这属于统一表示层迁移对照，不是历史 AlpsBench 原生 conditional 状态机的完整重放。** 两套状态控制器不同，不可把结果称为旧完整版的官方任务分数。

- 候选状态预算 40；执行器命中优先，最多注入 10 条；上下文上限 1024 个 cl100k_base token。
- 原始证据访问政策一致，每条状态保留最近有效证据。
- condition_text 的条件仅供文本注入，不重新解析成检索器可执行字段。
- Task 3 候选程序排序：0.68 查询词项覆盖 + 0.32 已选状态词项覆盖；报告首位命中和前 24 位命中。不是原来最终调用模型的选择器结果。
- 候选正确性以参考值的规范化全文相等判断，不使用可能重复的 memory_id。
- 不同条件且不同值的同主体/属性组另行统计；这是结构碰撞分层，不代表问题必然要求区分这些条件。
- 每个会话配对，10,000 次会话级 bootstrap，随机种子 20260908。

## 指标边界

词项覆盖率 = 目标文本中在候选文本出现的去重词项数 / 目标去重词项数。状态层取最佳单条值，再按 gold、会话宏平均；注入层在实际裁剪后的整个上下文计算。二者不可当成相同粒度的指标。状态记录包含未解决冲突时的值，覆盖不代表该值已经验证有效。

不属于语义评估、官方软 F1 或最终模型问答准确率。Task 1 没有问题驱动查询，因此只报告其原始事实与状态覆盖；Task 3 才使用原始查询。

**Task 2 暂不报告更新准确率**：旧诊断中的抽取更新事件省略了 condition，不能忠实还原不同条件下的更新。不能把已保存模型的最终更新决定直接当成各组的新决定。

旧抽取维度可能非常粗，如 interest、project_context。多个值被归到同一维度不一定真的互斥；条件身份收益与这类粒度问题需分别讨论。本实验也不单独证明局部例外、历史查询正确性。

## 启动与产物

在 PilotDeck 目录运行：

```bash
node --import tsx scripts/evaluate-alps-condition-identity.ts \
  --limit 100 --top-k 10 --token-budget 1024 \
  --output ../experimental_results/2026-09-08_alps_condition_identity
```

正式 tmux：`alps_condition_identity_20260908`。

产物：`summary.json`（参数、来源哈希、配对统计）、`rows.jsonl`（逐会话状态、注入文本、候选排名）、`report.md`（结果表及限制）。

验证：TypeScript 检查通过；两个相关测试文件通过；2 会话冒烟测试通过。正式结果以完整 100 会话输出为准，不把冒烟测试当主实验。
