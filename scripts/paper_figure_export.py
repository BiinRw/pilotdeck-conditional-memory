"""Publication-only export; annotations remain documented in companion Markdown."""
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_hex
from matplotlib.text import Text
from matplotlib.transforms import Bbox

NAMES={
    '01_compression_content_contrast':'01_content_compression',
    '02_condition_and_state_evolution':'02_conditional_state_evolution',
    '03_paired_executor_contrast':'03_executor_case_comparison',
    '01_compression_distribution':'04_compression_distribution',
    '02_stage_diagnostic_paths':'05_stage_hit_diagnostics',
    '03_paired_outcome_distribution':'06_paired_outcomes',
    '04_routing_usage_outcomes_cost':'07_query_routing',
}


def revise_labels(fig, name):
    """Paper terminology only: keep the underlying measurements unchanged."""
    replacements = {
        'Task-relevant representation': 'Illustrative task-relevant records',
        '(a) Conditional applicability': '(a) Conditional applicability: schematic example',
        '(b) State update': '(b) Observed state correction',
        'c: technical explanation': 'x: technical explanation',
        'c: brainstorming': 'x: brainstorming',
        'p: concise': 'v: concise',
        'p: exploratory': 'v: exploratory',
        'Query context\ntechnical': 'Query context:\ntechnical\nexplanation',
        'Climb Fest / location / long-term': 'Subject: Climb Fest | Attribute: location | Scope: long-term',
        'Without executor': 'Baseline reading path\nwithout executor',
        'Same original question/options; saved facts + states verified by SHA-256.':
            'Same question and options; identical saved fact/state snapshots verified by SHA-256.',
        '12 state records + executor summary injected': '12 injected states + execution summary',
        'Fraction of questions': 'Cumulative fraction of questions',
        'Injected / history (%)': 'Injected-context /\nhistory length (%)',
        'Value-correct': 'Final answer correct',
        'Incorrect': 'Final answer incorrect',
        'Questions (branch totals labelled)': 'Number of questions',
        'Full only': 'Full-path only\ncorrect',
        'Ablation only': 'Baseline only\ncorrect',
        'PS-FM S1\nAggregate (n=40)': 'Aggregation subset\nof PS-FM S1 (n=40)',
        'Same-operation result': 'Result matches\nplanned operation',
        'Different-operation result': 'Result differs from\nplanned operation',
        'Value acc. (%)': 'Final-answer\naccuracy (%)',
        'RT (s/op)': 'Memory-read time\n(s/op)',
        'Median + IQR': 'Median and\ninterquartile range',
        'Final source': 'Final-answer\nsource',
    }
    for t in fig.findobj(Text):
        s = t.get_text()
        new = replacements.get(s, s)
        new = new.replace('Miami, FL  [0:33]', 'Miami, FL  [0:33:user]')
        new = new.replace('16 retrieved state records', '16 injected states')
        new = new.replace('Correct; executor override', 'Correct\nAnswer source: executor override')
        if new.startswith('Model:'):
            new = new.replace('Model:', 'Answer model:', 1)
        if 'Where is Climb Fest now?' in new:
            new = 'Illustrative query: Where is Climb Fest now?\nStored current value: Miami, FL'
        if ' chars' in new:
            new = new.replace('Current-state text', 'Compact current-state summary')
            new = new.replace(': ', '\n', 1).replace(' chars', ' UTF-16 code units')
        if 'shorter injection; successful answer' in new:
            new = 'Injected context is 90.9% shorter than the dialogue history in this example.'
        new = new.replace('MemBench: short histories', 'MemBench S1')
        new = new.replace('MemBench: long histories', 'MemBench S2')
        new = new.replace('; excluded=0', '').replace('; missing=0', '')
        t.set_text(new)
        if s == 'Without executor':
            t.set_position((.17, 3.43));t.set_fontsize(10)
        if s.startswith('Same original question/options'):
            t.set_fontsize(8.8)
        if s == 'Task-relevant representation':
            t.set_fontsize(10)
        if s == 'Query context\ntechnical':
            t.set_fontsize(9)
        if ' chars' in s:
            t.set_fontsize(8.5);t.set_y(.62)
    if name == '03_paired_outcome_distribution':
        fig.axes[0].set_xlabel('Proportion of paired questions (%)', fontsize=9.5)
        fig.axes[1].set_yticks([0], ['Aggregation subset\nof PS-FM S1 (n=40)'])
        fig.axes[1].tick_params(axis='y', labelsize=9)


def export(fig,name):
    root=Path(os.environ['PAPER_EXPORT_DIR']);root.mkdir(parents=True,exist_ok=True)
    if name not in NAMES:raise ValueError('Unexpected figure: '+name)
    font_manager.findfont(font_manager.FontProperties(family='Times New Roman'),fallback_to_default=False)
    if fig._suptitle is not None:
        fig._suptitle.remove();fig._suptitle=None
    for t in list(fig.texts):
        if t.get_text()!='Final source':t.remove()
    diagram=name in list(NAMES)[:3]
    removed=[]
    if diagram:
        for ax in fig.axes:
            for t in list(ax.texts):
                s=t.get_text()
                if not s:continue
                is_source=s.startswith('0:')
                is_quote=s.startswith(("I'm going to attend", "That's great to know!", 'Yes, I heard'))
                gray=to_hex(t.get_color()).lower() in ['#696969','#666666']
                required=s=='12 state records + executor summary injected'
                if s.startswith(('01  ','03  ')) or (gray and not is_source and not is_quote and not required):
                    removed.append(s);t.remove();continue
                if s.startswith('(a) '):t.set_text('(a) Conditional applicability')
                if s.startswith('(b) '):t.set_text('(b) State update')
                if s.startswith('Example Q:'):t.set_text(s.replace('Example Q:','Q:',1))
                t.set_color('#202020')
    revise_labels(fig, name)
    from paper_figure_layout import compact
    compact(fig, name)
    for t in fig.findobj(Text):
        t.set_fontfamily('Times New Roman')
        # The original Core Fonts glyph set lacks the service mark in some builds.
        if '\u2120' in t.get_text():t.set_text(t.get_text().replace('\u2120',''))
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    if diagram:
        visible=[]
        for ax in fig.axes:
            for a in [*ax.texts,*ax.patches,*ax.lines]:
                if a.get_visible():visible.append(a.get_window_extent(renderer))
        bbox=Bbox.union(visible).expanded(1.01,1.025).transformed(fig.dpi_scale_trans.inverted())
    else:
        bbox='tight'
    target=NAMES[name]
    for ext in ['png','pdf','svg']:
        fig.savefig(root/f'{target}.{ext}',dpi=400,bbox_inches=bbox,pad_inches=.035,facecolor='white')
    plt.close(fig)
    return target,removed
