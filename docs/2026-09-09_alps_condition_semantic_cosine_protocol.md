# 条件身份对照：新版语义与向量评估

日期：2026-09-09。固定旧100会话、400组的事实与状态，不修改抽取、合并、检索、注入算法；本次只修订评估。

## 模型评估

入口 `scripts/judge-alps-condition-identity.py --protocol v3`，其余输入仍为 `2026-09-08_alps_condition_identity/rows.jsonl` 与 dev_common100 Task1 reference。

- 本地 Qwen2.5-7B-Instruct，原 Transformers 服务，temperature=0，输出上限1800 token，最多3次重试。
- 单条状态输入包含主体、属性、值、状态及该组可访问的条件。无条件组不补条件；文本条件组从原始trace恢复活跃来源的条件文本，不新造条件。
- Task1/Task3分别测单条支持和多条联合支持；Task3另测原始已裁剪的注入文本。联合评估不允许跨不兼容条件拼接，不默认冲突记录为确定事实。
- 只要求gold明确表达的语义，不要求额外解释或例子。同义改写可算完整支持。仍区分full、partial、none，完整覆盖与辅助分级分开报告。
- 改进JSON包装解析：允许规范代码围栏和末尾单独围栏；拒绝额外JSON或任意额外解释，避免宽松解析挑选有利答案。索引错位只允许通过唯一原文引用定位修正。
- 缓存键包含新提示词，不能复用旧口径判分。失败单独报告，按各阶段四组均成功的会话配对汇总。
- 单条与联合评估是不同口径；不能混在一个覆盖率里，也不能直接与旧版value-only分数做性能增益比较。

tmux：`alps_condition_semantic_v3_20260909`。
输出：`experimental_results/2026-09-09_alps_condition_semantic_v3`。

## 向量相似度

入口 `scripts/similarity-alps-condition-identity.py`，同一输入，采用相同结构化状态文本和相同原始注入上下文。

- 本地 `facebook-contriever-safetensors`，CPU、4线程，masked mean pooling、L2归一化、余弦相似度。
- 384 token窗口、320步长覆盖长文本，不仅保留前512 token。每个目标窗口在候选条目的窗口中取最佳余弦，目标窗口平均，再选择最佳单条候选。
- 逐gold平均后会话宏平均；空候选得0且不通过阈值。每条目标保留匹配索引与分数。
- 报平均最大余弦及0.5、0.6、0.7、0.8四个预设阈值下的比例。阈值未用人工标注校准，不能称为准确率；不挑选使完整组最好看的阈值。
- 不提供“联合状态向量正确率”：向量相似不等价于逻辑联合蕴含；否定与同话题冲突可能仍得到高分。Contriever语言适用性也可能影响中英混合样本。

tmux：`alps_condition_cosine_20260909`。
输出：`experimental_results/2026-09-09_alps_condition_cosine`。

## 限制

保留了旧表示适配器，粗属性合并、错配证据问题未在本次修复，所以本次仍不能作为原完整AlpsBench生命周期的官方任务分数。模型判分不是人工真值，向量不是蕴含模型，两者分开解释。修订评估不能保证涨分，应按结果报告。

验证：解析围栏、拒绝额外JSON、完整条件字段以及联合模式的测试通过。两条路径通过tmux启动后仅检查启动状态，后续由用户监控。
