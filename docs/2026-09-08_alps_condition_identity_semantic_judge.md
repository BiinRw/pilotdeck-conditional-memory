# 条件身份对照：语义覆盖评估

日期：2026-09-08。

复用 `experimental_results/2026-09-08_alps_condition_identity/rows.jsonl` 的100会话、4组状态和已裁剪注入内容，不重新抽取、检索或生成最终答案。

入口：`scripts/judge-alps-condition-identity.py`，仅使用 Python 标准库。

## 评估口径

- Task1 状态：逐条 gold 记忆与状态值列表比较，必须由单条状态支持，不跨条拼合；先对会话内 gold 平均，再对会话平均。
- Task3 状态：目标记忆与状态值列表比较，取单条支持。
- Task3 注入：目标记忆与实际完整注入上下文比较，允许组合证据。
- 模型输出 full、partial、none。完整覆盖率的分子为判为 full 的目标数，分母为目标总数；按上述两级宏平均。
- 分级覆盖给 full=1、partial=0.5、none=0，再宏平均。这是预设的辅助诊断分，不是官方评分公式。
- 完整支持要求主体、取值、否定方向、适用条件和时间等重要内容一致；同义改写可接受，只有话题接近不算支持。
- partial/full 必须返回真实支持条目和原文子串；无法解析、输出截断或无效证据最多重试3次，仍失败则记录错误，不算零分。汇总仅采用该阶段四组均成功的配对会话，并显示排除数量。

状态指标仅评估取值文本的语义支持，未额外传入独立 condition 字段；用于替换上版“状态取值词项覆盖”的同口径指标。不能据此声称评估了整个条件状态的语义正确性。注入层保留已保存的条件、证据与执行信息。

## 模型与参数

- Qwen/Qwen2.5-7B-Instruct，本地原权重，项目现有 Transformers OpenAI-compatible chat 接口，使用模型聊天模板。
- GPU1；bfloat16；服务入口 `scripts/serve-qwen-openai-compatible.py`；权重位于 `external_benchmarks/models/Qwen2.5-7B-Instruct`。使用权重配置的上下文限制，不额外截断评估输入。
- 最初尝试的 vLLM 因 CUDA rms_norm 算子不可用启动失败，未产生评估结果；已回退 Transformers，不使用最初 vLLM 的16384上下文配置。
- 评估请求串行；temperature=0；max_tokens=1800（上限，不要求生成满；正常EOS停止）。输出到达长度上限按失败处理。
- 不显示方法名给评估模型。相同目标、模式及待评文本完全相同的请求使用哈希缓存，各组共享同一判断，减少调用和随机差异。
- 缓存、逐次响应、重试、token用量、耗时和完整提示词均保存。脚本和输入文件哈希写入manifest；配置变化要求新目录。

Qwen 的判断不是人类标注，不是官方 AlpsBench F1，也不代表最终任务答案准确率。建议抽查判断，尤其是 partial 与 full 的边界。

## 启动

在 PilotDeck 目录：

```bash
/home/wangbinrui/miniconda3/bin/python scripts/judge-alps-condition-identity.py \
  --input ../experimental_results/2026-09-08_alps_condition_identity/rows.jsonl \
  --reference ../AlpsBench/benchmark_data/dev_common100/task1/reference_output.jsonl \
  --output ../experimental_results/2026-09-08_alps_condition_identity_semantic_qwen_v2 \
  --endpoint http://127.0.0.1:8000/v1 --limit 100
```

模型服务：`qwen25_7b_judge_gpu1_20260908`。

评估：`alps_condition_identity_semantic_qwen_20260908`。

输出：manifest.json、results.jsonl、summary.json、calls.jsonl、cache/。断点恢复使用原命令，已成功请求不重新调用；失败请求重试。运行等待服务最多900秒，超时显式退出。

启动校验发现模型偶尔返回正确原文引用但索引偏移。仅当引用在输入中唯一定位时，程序纠正索引并记录 original_support_index；不改变语义判定。非唯一或不存在的引用仍报错。正式结果使用 `_v2` 目录，初始目录仅为启动调试，不合并入正式结果。
