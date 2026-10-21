"""Rebuild seven paper figures from frozen experimental artifacts."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'docs/paper_figures_times_2026-10-13'
FONT = Path.home() / '.local/share/fonts/microsoft-times-new-roman'
os.environ['PAPER_FONT_DIR'] = str(FONT)
os.environ['PAPER_EXPORT_DIR'] = str(OUT)
os.environ.setdefault('MPLCONFIGDIR', '/tmp/cpmem-matplotlib')
OUT.mkdir(parents=True, exist_ok=True)

runpy.run_path(str(HERE / 'plot-qualitative-paired-cases.py'), run_name='__main__')
spec = importlib.util.spec_from_file_location('paper_mechanisms', HERE / 'plot-qualitative-mechanisms.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.condition_and_time()
runpy.run_path(str(HERE / 'plot-memory-population-statistics.py'), run_name='__main__')

DOCS = {
'01_content_compression': ('从历史文本到问题相关记忆', '''## 要说明的问题
压缩并非单纯截断历史，而是保留回答当前问题需要的实体、属性值及来源，省去与该问题无关的交谈内容。

## 如何读图
左侧展示历史片段，中间以颜色对齐实体与地点，右侧展示结构化记录及系统结果。问题是“有多少活动在 San Jose, CA 举行”，三条地点事实对应三个活动。问候、活动感想和背景讨论不参与这次计数。

完整历史为 28,042 个 UTF-16 字符单位，紧凑当前状态表示为 3,911，实际注入上下文为 2,565，相比历史减少约 90.9%。这些长度不是 token 数；当前状态长度也不包含完整证据和历史版本，不能解释为磁盘存储压缩率。

## 数据与边界
MemBench S1 PS-FM，aggregative/events:10。最终正确答案由结构化执行器覆盖输出，并非模型独立完成计数。图中结构化片段是展示摘要，不是完整提示词。不能据此声称所有被省略信息都不重要或压缩无损。活动名称中的服务商标符号仅在绘图时省略，原始数据未修改。

来源：`../qualitative_figure_data_2026-10-10/paired_case_figures/paired_case_audit.json`。

## Suggested Caption
Question-focused compression of an archived MemBench example. Location facts and source links are retained for counting, while conversational background is omitted from the illustrated view. The final system answer is produced through an executor override.
'''),
'02_conditional_state_evolution': ('条件区分与状态更新', '''## 要说明的问题
条件用于区分不同情境下可并存的值；明确纠正则用于改变当前值并保留旧证据。这两种情况不应混为同一种覆盖操作。

## 如何读图
上半部分以 technical explanations 和 brainstorming 为不同条件，分别保留 concise 和 exploratory。下半部分展示地点从 Miami, CA 被明确纠正为 Miami, FL，旧值留在历史中，新值成为当前值。

## 数据与边界
上半部分是机制示意，不是实验样本或实测回答。下半部分的写入轨迹来自 MemBench PS-FM knowledge_update/events:0，状态键为 `climb_fest::location::long_term`，来源为 0:30:user 和 0:33:user。图中“Where is Climb Fest now?”是为解释读出而补充的示意问题，不是该样本实际评测问题；图示当前值也不是另一次模型回答结果。

因此本图说明条件表示及已记录的更新行为，不证明局部例外、历史查询或最终问答准确率。时间线长度不表示实际时间间隔。论文题注必须保留“illustration/observed update”的区别。

来源：`../qualitative_figure_data_2026-10-10/qualitative_cases.jsonl`；生成函数 `condition_and_time`。

## Suggested Caption
Conditional applicability (schematic, top) and an observed state correction (bottom). The illustrative questions explain value selection; they are not additional evaluated questions. The recorded correction activates the new location while preserving the previous evidence.
'''),
'03_executor_case_comparison': ('检索到信息之后为何还需要执行', '''## 要说明的问题
包含目标事实不等于能够正确回答聚合问题；实体组织、去重及结构化计算会影响最终答案。

## 如何读图
两条路径回答同一道上半年生日人数问题。左侧无执行器，16 条状态中已经包含四人的目标生日，但模型选择 C，即 3 人。右侧整理匹配实体并计算不同实体数，系统通过执行器覆盖输出 B，即 4 人。

## 数据与边界
MemBench S1 PS-FM aggregative/roles:7。两侧保存快照的事实与状态哈希一致，包含 208 条事实和 117 条状态。完整路径注入 12 条状态及执行摘要，基线注入 16 条状态；回答来源不同。因此这不是等预算、单变量的检索实验，也不是“基线未召回目标事实”的例子。

同组 40 道聚合题中：两者正确 6，只有完整路径正确 14，只有基线正确 2，两者错误 18。本图是其中一个案例，不代表所有问题均获益。

来源：`../qualitative_figure_data_2026-10-10/paired_case_figures/paired_case_audit.json` 和 `candidate_screen.csv`。

## Suggested Caption
An archived paired aggregation example with identical saved memory snapshots. Both paths contain the target birthdays, but entity-level counting and an executor override yield the correct full-path answer. Injection budgets and answer routes differ.
'''),
'04_compression_distribution': ('整体历史注入长度分布', '''## 要说明的问题
不同数据与历史长度下，实际注入内容占原始历史的比例如何变化，而不是只展示一个压缩案例。

## 坐标与解读
横轴为 100 × 注入上下文长度 / 历史长度，使用对数刻度；纵轴为累计问题占比。曲线越靠左，表示注入比例越小。标记点为中位数；比例超过 100% 表示结构化上下文比原历史更长。

MemBench S1 共 820 题，S2 共 219 题；LoCoMo 共 1,986 题、10 段对话。MemBench 1,039 题中有 170 题注入长度超过原历史。LoCoMo 中位注入比例约 3.52%，即相对历史减少约 96.48%。短历史不保证被压缩，结构化标签也有开销。

## 口径与边界
长度统一为 UTF-16 字符单位，不是 token。LoCoMo 按问题计权，不能当作 1,986 个独立对话。图只证明上下文长度变化，不证明无损压缩或因果上的性能提升。S1/S2 按原存档分组，不额外推定所有子任务的实际 token 长度。

来源：`../population_figures_2026-10-13/` 的压缩明细、汇总及 manifest。

## Suggested Caption
Empirical distributions of injected-context length relative to dialogue history. Lengths are measured in UTF-16 code units; ratios above 100% indicate expansion. MemBench S1/S2 and LoCoMo contain 820, 219, and 1,986 evaluated questions, respectively.
'''),
'05_stage_hit_diagnostics': ('状态命中与上下文命中的阶段诊断', '''## 要说明的问题
聚焦词项答案串在“状态库—检索上下文”两处的命中分布。只比较事实类与派生计算类，不再在同一张图中同时编码回答对错。

## 坐标与解读
两根柱分别直接标注事实查找/更新（421题）和聚合/比较/转换（293题）。绿色为状态库与上下文均命中，粉色为只在状态库命中，灰色为均未命中。只在上下文命中的类别为零，仍保留在图例中。颜色不再表示回答对错。

横轴为组内问题占比，分母分别为421和293。每个色段的分子为对应命中组合的题数；每根柱合计100%。事实类的三段为74.1%、10.5%、15.4%，派生类为38.6%、11.9%、49.5%。这突出两类任务的词项命中分布差异，而不是把整体差异都归因于检索损失。排除325道反思/推荐题，原始计数不变。

回答对错的细分仅在此保留：事实类 S+R+ 为312题（260对、52错），S+R- 为44题（20对、24错），S-R- 为65题（27对、38错）。派生类对应113（89/24）、35（18/17）、145（74/71）。两类 S-R+ 都为零。

## 口径与边界
命中沿用存档中的 `structured_gold_in_state` 与 `structured_gold_in_retrieved` 词项指标，不是模型语义评分。“状态有、上下文无”提示读取阶段可能损失信息，但不能直接归因于某一模块。聚合答案本就可能不以原文字符串存在，因此未命中不等于没有所需证据。本图不是严格的流水线漏斗，也不能把各格解释为因果错误率。

来源：`../population_figures_2026-10-13/` 的阶段诊断明细与汇总。

## Suggested Caption
Saved lexical state/context hit flags cross-tabulated with final value correctness. Fact-oriented and derived-answer questions are shown separately. A missing answer-string hit, particularly for derived answers, does not imply missing supporting evidence.
'''),
'06_paired_outcomes': ('完整路径与无执行器路径的配对结果', '''## 要说明的问题
除平均准确率外，展示同一问题上新增正确、退化和共同错误的比例，避免只展示有利案例。

## 坐标与解读
横轴为每组问题的百分比，纵轴为八个 MemBench 设置。蓝色是两者正确，绿色是仅完整路径正确，橙色是仅基线正确，紫色是两者错误。绿色减橙色才是净收益。

共 1,039 个配对问题：552 个共同正确，160 个仅完整路径正确，55 个仅基线正确，272 个共同错误。存档路径的净收益为 105/1,039，约 10.11 个百分点。下方面板单列 S1 PS-FM 的 40 道聚合题：6/14/2/18，完整路径 50%，基线 20%。

## 口径与边界
使用相同问题、选项与保存的 value_correct。全体样本未逐一验证快照哈希；只有图03案例验证了相同快照。两条存档路径的预算、版本及答案来源可能不同，因此不能据此孤立估计执行器的因果贡献，也不把这组存档宣称为最新最优版本。小比例段可能未在图内显示文字，明细保留完整数值。

来源：`../population_figures_2026-10-13/` 的配对明细及 manifest；完整路径为 `membench_ablation_full_qwen_8groups_20260715_current`，基线为 `membench_ablation_no_executor_qwen_8groups_20260715_corrected`。

## Suggested Caption
Paired correctness outcomes across eight archived MemBench settings (1,039 questions). Improvements and regressions are both shown. These are pipeline-level comparisons, not an equal-budget isolation of the executor alone.
'''),
'07_query_routing': ('查询路由、执行结果与读取成本', '''## 要说明的问题
展示系统实际使用了哪些查询路径，以及各路径的结果记录、最终表现和读取时间，说明并非所有问题都经过相同处理。

## 坐标与解读
纵轴为计划操作。左侧横轴为问题数，颜色表示是否记录同类型执行结果；中间点为最终 value 准确率；右侧点为读取时间中位数，线段为四分位间距，不是置信区间。下方展示最终答案来源。

共 1,039 题：直接 315、抽象 229、反向 169、推荐 100、聚合 94、比较 92、转换 40。最终由模型输出 648 题（62.4%），由执行器覆盖输出 391 题（37.6%）。聚合路径最终准确率约 52.13%，读取时间中位数约 0.367 秒/次。

## 口径与边界
此存档使用程序化查询规划，未开启可选模型规划器。有执行结果不代表计算正确；无执行结果也不等于失败，例如抽象路径可以只组织证据交给模型。中间准确率不是路由分类准确率。RT 为存档的记忆读取耗时，不包含最终答案生成；不同操作并非受控硬件上的纯算法性能比较。

来源：`../population_figures_2026-10-13/routing_summary.csv`、`routing_transitions.csv` 和 manifest。

## Suggested Caption
Planned operations, logged executor results, final value accuracy, and memory-read time across 1,039 archived MemBench questions. Time markers show medians and interquartile ranges. Logged execution and answer correctness are distinct measurements.
'''),
}
CAPTIONS = {
    '01_content_compression': 'Question-focused compression of an archived MemBench example. Lengths are measured in UTF-16 code units. The compact current-state summary excludes full evidence and historical versions, and the illustrated records are not the complete injected prompt. The answer is correct through an executor override; this example establishes neither lossless compression nor a reduction in total storage space.',
    '02_conditional_state_evolution': 'Conditional applicability in a schematic example (top) and an observed state correction (bottom). Context x and value v follow the method notation, with condition c comprising scope g and context x. The displayed subject, attribute, and scope are not a complete state key; no missing context is inferred. The bottom query is illustrative, and the displayed value is a stored current value, not an additional evaluated model response.',
    '03_executor_case_comparison': 'A paired reading-path comparison for an archived aggregation question. Saved fact/state snapshots are identical for this case, but the baseline injects 16 states and the full path injects 12 states plus an execution summary. Both contain all four target birthdays. The full answer uses an executor override, whereas the baseline uses model generation. Different injection budgets and answer routes prevent isolating the causal contribution of the executor.',
    '04_compression_distribution': 'Cumulative distributions of injected-context length relative to history length, measured in UTF-16 code units. MemBench S1 and S2 denote the archived first and second dataset groups; no additional per-scenario token-length assumption is made. The horizontal axes are logarithmic, dots indicate medians, and ratios above 100% indicate context expansion. No records are excluded. LoCoMo is question-weighted over 1,986 questions from ten dialogues. These character-ratio medians are not equivalent to mean token ratios reported elsewhere.',
    '05_stage_hit_diagnostics': 'Lexical answer-string hit distributions for fact lookup/update (421 questions) and aggregation/comparison/transformation (293 questions). Each bar sums to 100% within its task group. Segments indicate hits in both the state store and retrieved context, only the state store, only the context (zero in both groups), or neither. Colors do not encode final answer correctness. There are no missing diagnostic records. An absent literal answer, particularly for derived operations, does not establish missing evidence or a causal stage failure.',
    '06_paired_outcomes': 'Paired reading-path comparison across eight archived MemBench settings (1,039 questions). The lower panel contains the 40 aggregation questions already included in PS-FM S1, not additional samples. Percentages are rounded and small segments are left unlabelled. Injection budgets and answer routes can differ; this is not a strict executor ablation. Snapshot identity verified for the case in Figure 03 is not assumed for all paired questions.',
    '07_query_routing': 'Planned operations, logged execution results, final-answer accuracy under the archived value-based metric, and memory-read time for 1,039 MemBench questions. This archive uses programmatic planning with the optional model planner disabled. A logged result does not imply correct execution, and the middle panel is not routing-classification accuracy. Time excludes final answer generation; markers and segments show medians and interquartile ranges, not confidence intervals. Final-answer sources distinguish model generation from executor overrides.',
}
for stem, (title, body) in DOCS.items():
    body = body.split('## Suggested Caption')[0] + '## Suggested Caption\n' + CAPTIONS[stem] + '\n'
    if stem == '02_conditional_state_evolution':
        body += '\n## 符号对应\n条件 c 由作用范围 g 与情境 x 组成；concise/exploratory 是取值 v。下半图只展示 subject、attribute、scope，不将其称作完整状态键，也不补造缺失的 context。\n'
    if stem == '04_compression_distribution':
        body += '\n## 统计补充\n三组均无排除记录。该图的字符长度比中位数不等同于其他词元统计图中的平均比例。\n'
    if stem == '05_stage_hit_diagnostics':
        body += '\n## 统计补充\n两类任务均无诊断字段缺失记录。上文保留的回答对错细分沿用 value-based 判分，不是新增语义评估，且不再通过本图颜色呈现。\n'
        body += '\n## 单栏版式\n按约3.5英寸单栏宽度设计，两根柱直接标注任务名称，取消 upper/lower 位置指代及回答对错维度。使用统一百分比轴，不能沿用旧版的双面板或对错颜色题注。建议使用普通 figure 环境及 `width=\\columnwidth`。\n'
    (OUT / f'{stem}.md').write_text(f'# {title}\n\n![Figure]({stem}.png)\n\n{body}', encoding='utf-8')
(OUT / 'README.md').write_text('# 论文插图：Times New Roman\n\n'
    '生成日期：2026-10-13；紧凑布局更新：2026-10-14。复用已有数据，不重新调用模型或改变评测结果。\n\n'
    '每图提供 PDF（论文优先）、SVG、400 dpi PNG 和独立说明。图内移除总标题、案例标签和外围解释文字；解释及适用边界移至 Markdown。\n\n'
    + '\n'.join(f'- [{stem}：{title}]({stem}.md)' for stem, (title, _) in DOCS.items())
    + '\n\n重新生成：`python scripts/export-paper-figures-times.py`。需要当前用户已安装 Times New Roman。\n', encoding='utf-8')
(OUT / 'layout_notes.md').write_text('''# 紧凑布局与论文分页

更新日期：2026-10-14。字号沿用前一版，调整矢量元素的位置、框体内边距和绘图区高度，不对图片纵向缩放。

| 论文图号 | 文件编号 | 本次调整 |
| --- | --- | --- |
| 2 | 02 | 条件分支靠拢，缩小两面板间隔，历史保留改短箭头 |
| 9 | 03 | 两列输入框、处理说明及输出框对齐，四条记录合为紧凑列表 |
| 7 | 07 | 缩短操作行距，三个指标区保持对齐，答案来源条上移 |
| 8 | 06 | 缩短八组行距，聚合子集上移并用细线区分 |
| 12 | 01 | 减小问题框和摘录间距，上移长度统计区 |
| 5 | 05 | 两根100%堆叠柱直接比较任务类型，颜色仅编码词项命中位置；零计数类别保留在图例 |
| 11 | 04 | 保留原布局、对数刻度、中位数与图例 |

较长解释保留在对应 Markdown。字号和实验数值不变；图01的任务需求说明、图02的情境解释已由配套说明承载。

## LaTeX 分页

本工作区没有找到论文的 `.tex` 源文件，也未找到论文 `figures/` 目录，故本次未修改论文源文件或验证论文分页。插图仍统一输出在本目录。

对于图7至9，可先把单栏图的 `[H]` 改为 `[tbp]`，允许顶部、底部或浮动页排版；双栏跨栏图根据模板使用 `figure*` 和 `[t]`。检查相邻 `\\clearpage`、`\\newpage`、`\\FloatBarrier` 是否意外限制排版，不应机械删除必要的章节边界。插图仅指定 `width=\\linewidth`，不要同时指定固定高度。最终仍需编译论文检查浮动顺序、题注和分页。
''', encoding='utf-8')
(OUT / 'font_manifest.json').write_text(json.dumps({
    'family': 'Times New Roman', 'source': 'https://distfiles.gentoo.org/distfiles/b1/EUupdate.EXE',
    'installer_sha512': '93ee959dcd572354ebc5a9b1928c2cbfb1faa9658ef7b2ed030b97fd5a2cabe35b263424dba29087da903128c6c127f15d64803a8a7f1cd2fe691a3967aec42c',
    'font_files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in FONT.glob('*.ttf')},
    'figures': list(DOCS), 'font_directory': str(FONT),
}, indent=2) + '\n')
print('EXPORTED', OUT, flush=True)
