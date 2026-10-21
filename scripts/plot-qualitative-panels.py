"""Render qualitative panels from frozen case data, without model calls."""
import csv
import json
import os
import textwrap
from collections import Counter
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cpmem-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1] / 'docs/qualitative_figure_data_2026-10-10'
CASES = [json.loads(line) for line in (ROOT / 'qualitative_cases.jsonl').read_text().splitlines() if line]
BLUE, GREEN, PINK, ORANGE, PURPLE = '#7DAEE0', '#66C2A5', '#E78AC3', '#EA8379', '#B395BD'
INK = '#29323B'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'text.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

def pick(dataset, label):
    return next(c for c in CASES if c['dataset'] == dataset and c['selection_label'] == label)

def wrap(text, width=47):
    return '\n'.join(textwrap.fill(str(line), width, break_long_words=False) for line in str(text).split('\n'))

def panel(title, subtitle, size=(15, 7)):
    fig = plt.figure(figsize=size)
    fig.text(.045, .95, title, fontsize=19, weight='bold', va='top')
    fig.text(.045, .885, subtitle, fontsize=10, color='#58616B', va='top')
    ax = fig.add_axes([.04, .16, .92, .66])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    return fig, ax

def box(ax, x, y, w, h, title, body, color, width=42, fs=10):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=.13, edgecolor='none'))
    ax.add_patch(Rectangle((x, y+h-.018), w, .018, facecolor=color, edgecolor='none'))
    ax.text(x+.012, y+h-.04, title, fontsize=11, weight='bold', va='top')
    ax.text(x+.012, y+h-.115, wrap(body, width), fontsize=fs, va='top', linespacing=1.5)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops={'arrowstyle': '->', 'color': PURPLE, 'lw': 1.7})

def save(fig, name, note):
    fig.text(.045, .095, note, fontsize=9, color='#58616B', va='top', linespacing=1.5)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(ROOT / f'{name}.{ext}', dpi=220, facecolor='white')
    plt.close(fig)

def flows():
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5))
    fig.subplots_adjust(left=.04, right=.98, bottom=.22, top=.76, wspace=.15)
    fig.text(.04, .95, 'Where recorded memory operations lead', fontsize=19, weight='bold')
    fig.text(.04, .89, 'Two operation logs and one candidate-selection trace; each panel uses its own count denominator.', fontsize=10)
    examples = [pick('MemBench', 'state_update_success'), pick('LoCoMo', 'temporal_success'), pick('AlpsBench', 'high_coverage_extraction')]
    export = []
    for ax, case in zip(axes, examples):
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
        if case['dataset'] == 'AlpsBench':
            counts = {'Selected output': len(case['selected_items']), 'Not selected': len(case['excluded_items'])}
            source = 'Candidates'; unit = 'candidates'
        else:
            counts = Counter(t['operation'] for s in case['states'] for t in s.get('transitions', []))
            source = 'Logged operations'; unit = 'operations'
        total = sum(counts.values())
        ax.text(0, 1.09, case['dataset'], fontsize=14, weight='bold')
        ax.text(0, 1.015, f'{total} {unit}', fontsize=10)
        ax.add_patch(Rectangle((.04, .10), .035, .73, color=BLUE))
        ax.text(.04, .88, source, fontsize=10)
        sy = .10; ty = .10
        entries = list(counts.items())
        gap = .10
        span = .73 - gap * (len(entries)-1)
        color_map = {'create':GREEN, 'reinforce':BLUE, 'update':PINK, 'conflict':ORANGE, 'exception':PURPLE, 'Selected output':PINK, 'Not selected':PURPLE}
        for label, n in entries:
            h1, h2 = .73*n/total, span*n/total
            verts = [(.075,sy),(.29,sy),(.40,ty),(.61,ty),(.61,ty+h2),(.40,ty+h2),(.29,sy+h1),(.075,sy+h1),(.075,sy)]
            codes = [MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.LINETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.CLOSEPOLY]
            color = color_map.get(label, PURPLE)
            ax.add_patch(PathPatch(MPath(verts,codes),facecolor=color,alpha=.52,edgecolor='none'))
            ax.add_patch(Rectangle((.61,ty),.03,h2,color=color))
            ax.text(.66, ty+h2/2, f'{label}\n{n} ({n/total:.1%})', va='center', fontsize=9)
            export.append({'dataset':case['dataset'],'case_id':case['case_id'],'source':source,'target':label,'count':n,'unit':unit})
            sy += h1; ty += h2+gap
    save(fig,'memory_information_flow','Widths encode counts, not tokens or semantic information. Logged operations may be truncated by retention limits.\nAlpsBench selection is Task-1 output selection, not observed prompt injection. No missing operations are inferred.')
    with (ROOT/'figure_flow_counts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(export[0]));writer.writeheader();writer.writerows(export)

def timeline():
    c=pick('MemBench','state_update_success')
    s=next(s for s in c['states'] if s['stateKey']=='climb_fest::location::long_term')
    ts=s['transitions']
    fig,ax=panel('An explicit correction changes the active memory','MemBench PS-FM / knowledge_update / events:0 | State: '+s['stateKey'])
    for i,t in enumerate(ts):
        x=.01+i*.35
        body=f"Value: {t['toValue']}\n\nEvidence: {t['evidence']}\n\nSource: {t['sourceTurnId']}"
        box(ax,x,.28,.30,.66,t['operation'].upper(),body,BLUE if i==0 else PINK,width=35)
    box(ax,.71,.28,.28,.66,'PERSISTED STATE',f"Current: {s['value']}\nStatus: {s['status']}\n\nPrevious: {s['previousValues'][0]['value']}\n\nOld evidence remains in history.",GREEN,width=31)
    arrow(ax,.315,.6,.35,.6);arrow(ax,.665,.6,.70,.6)
    ax.text(.02,.12,'Source order: 0:30:user  →  0:33',fontsize=12,color=INK)
    save(fig,'state_update_timeline','Observed correction within one state key. This example illustrates version maintenance, not exception handling.\nTimestamps in the snapshot are processing times; the diagram uses recorded source-turn order.')

def execution():
    c=pick('MemBench','complex_executor_success'); e=c['executor'];audit=e['aggregateAudit']
    fig,ax=panel('A question becomes an executable memory query',c['question'])
    box(ax,.01,.48,.27,.48,'1  QUERY PLAN','Operation: '+e['operation']+'\n\n'+'\n'.join(audit['filters']),BLUE,width=32)
    names='\n'.join(f"{m['displayName']}\n  San Jose, CA" for m in audit['matched'])
    box(ax,.365,.18,.28,.78,'2  MATCHED ENTITIES',names,GREEN,width=32)
    box(ax,.73,.48,.26,.48,'3  EXECUTION / ANSWER',f"Matched entities: {audit['matchedProfiles']}\nComputed: {e['answer']}\nModel: {c['prediction']['hypothesis']}\nGold: {c['gold_answer']}",PINK,width=29)
    arrow(ax,.285,.71,.36,.71);arrow(ax,.65,.71,.725,.71)
    save(fig,'query_execution_path','Source: MemBench PS-FM / aggregative / events:10. Entity names and filters come from the logged executor audit.\nTrendFusion matches through work_location; its location field contains a time expression. Correct output does not imply every stored field is correct.')

def evidence():
    c=pick('MemBench','complex_executor_success')
    names=['event_climbart_fest','event_innovatex','event_trendfusion']
    fig,ax=panel('What is retained from the original dialogue','Three source-linked facts used in the recorded aggregation example.',size=(15,8))
    ax.text(.01,1.02,'SOURCE EVIDENCE',fontsize=12,weight='bold')
    ax.text(.39,1.02,'CONDITIONAL STATE',fontsize=12,weight='bold')
    ax.text(.77,1.02,'EXECUTOR USE',fontsize=12,weight='bold')
    for i,name in enumerate(names):
        m=next(m for m in c['executor']['aggregateAudit']['matched'] if m['entityId']==name)
        f=next(f for f in m['matchedFields'] if f['value']=='San Jose, CA')
        s=next((s for s in c['states'] if s['stateKey']==f['stateKey']),None)
        y=.69-i*.32
        box(ax,.01,y,.32,.28,f['sourceTurnId'],f['evidence'],BLUE,width=43)
        key_parts=f['stateKey'].split('::')
        cond=s['condition'] if s else {'attribute':f['attribute'],'scope':key_parts[2],'context':'::'.join(key_parts[3:])}
        box(ax,.39,y,.32,.28,m['displayName'],f"{cond['attribute']} = {f['value']}\nscope={cond['scope']}; context={cond.get('context','unspecified')}",GREEN,width=43)
        box(ax,.77,y,.22,.28,'Included entity','San Jose filter matched\nCount contribution: 1',PINK,width=26)
        arrow(ax,.335,y+.14,.385,y+.14);arrow(ax,.715,y+.14,.765,y+.14)
    save(fig,'evidence_to_state','Evidence and source IDs come from the executor audit; scope/context use the snapshot or the logged structured key when absent.\nThis panel illustrates retained content. It does not label unquoted dialogue as irrelevant or prove lossless compression.')

def contrast():
    good=pick('MemBench','state_update_success');bad=pick('MemBench','retrieval_bottleneck_failure')
    fig,ax=panel('Where successful and failed answer paths diverge','Recorded stage diagnostics with a successful update query and a failed comparison query.',size=(15,7.5))
    for i,c in enumerate([good,bad]):
        y=.57-i*.48;p=c['prediction']; color=GREEN if i==0 else ORANGE
        ax.text(.01,y+.38,wrap(c['question'],100),fontsize=12,weight='bold')
        bodies=[('STATE STORE',f"Gold in state: {p['structured_gold_in_state']}"),('RETRIEVED CONTEXT',f"Gold in retrieval: {p['structured_gold_in_retrieved']}"),('FINAL ANSWER',f"Model: {p['hypothesis']}\nGold: {c['gold_answer']}")]
        for j,(title,body) in enumerate(bodies):
            x=.01+j*.345
            box(ax,x,y,.29,.30,title,body,BLUE if j==0 else color,width=35)
            if j<2:arrow(ax,x+.295,y+.15,x+.338,y+.15)
    save(fig,'success_failure_trace','MemBench cases: PS-FM knowledge_update/events:0 and OS-FM comparative/events:5.\nCoverage flags are the recorded lexical diagnostics, not new semantic judgments. The figure locates an observed retrieval miss.')

flows();timeline();execution();evidence();contrast()
print('Generated five figures in PNG, PDF and SVG:',ROOT)
