"""Compact publication figures from frozen observations; no model calls."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cpmem-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1] / 'docs/qualitative_figure_data_2026-10-10'
if os.environ.get('PAPER_FONT_DIR'):
    for path in font_manager.findSystemFonts(fontpaths=[os.environ['PAPER_FONT_DIR']]):
        font_manager.fontManager.addfont(path)
FONT = 'Times New Roman' if any(f.name == 'Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family': [FONT, 'DejaVu Sans'], 'font.size': 10.5, 'text.color': '#202020',
                     'pdf.fonttype': 42, 'svg.fonttype': 'path'})
BLUE,GREEN,PINK,ORANGE,PURPLE = '#7DAEE0','#66C2A5','#E78AC3','#EA8379','#B395BD'
CASES = [json.loads(line) for line in (ROOT/'qualitative_cases.jsonl').read_text().splitlines() if line]
SIZES = {}


def pick(dataset, label):
    return next(c for c in CASES if c['dataset']==dataset and c['selection_label']==label)


def save(fig, name):
    SIZES[name] = list(fig.get_size_inches())
    for ext in ['png','pdf','svg']:
        fig.savefig(ROOT/f'{name}.{ext}',dpi=400,bbox_inches='tight',pad_inches=.035,facecolor='white')
    plt.close(fig)
    print(name, FONT, flush=True)


def grid(name, headers, rows, widths, palette):
    # Measure at final physical font size, then allocate only the needed height.
    fig,ax=plt.subplots(figsize=(7,3))
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    ax.axis('off')
    renderer=fig.canvas.get_renderer()
    wrapped=[];heights=[]
    for ri,row in enumerate([headers]+rows):
        cells=[];counts=[]
        for text,width in zip(row,widths):
            limit=(7*width-.18)*fig.dpi
            lines=[]
            for para in str(text).split('\n'):
                line=''
                for word in para.split():
                    candidate=(line+' '+word).strip()
                    probe=ax.text(0,0,candidate,fontsize=10.5,weight='bold' if ri==0 else 'normal')
                    length=probe.get_window_extent(renderer).width;probe.remove()
                    if length>limit and line:
                        lines.append(line);line=word
                    else:
                        line=candidate
                lines.append(line)
            cells.append('\n'.join(lines));counts.append(len(lines))
        wrapped.append(cells);heights.append(max(counts)*12.3/72+.14)
    height=sum(heights);fig.set_size_inches(7,height)
    table=ax.table(cellText=wrapped,colWidths=widths,cellLoc='left',bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(10.5)
    for (r,c),cell in table.get_celld().items():
        cell.set_height(heights[r]/height);cell.PAD=.035
        cell.set_edgecolor('white');cell.set_linewidth(2)
        cell.set_facecolor(to_rgba(palette[c],.65 if r==0 else .13))
        cell.get_text().set_linespacing(1.12)
        if r==0:cell.get_text().set_weight('bold')
    save(fig,name)


def compression():
    with (ROOT/'compression_summary.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(7,3.55))
    fig.subplots_adjust(left=.02,right=.99,top=.84,bottom=.07,wspace=.18)
    fields=['raw_history_characters','compact_state_characters','injected_context_characters']
    labels={'MemBench':['Aggregation','Update','Comparison failure'],
            'LoCoMo':['Temporal','conv-49:65','Retrieval failure'],
            'AlpsBench':['High coverage','Empty extraction','Update']}
    for ax,(dataset,names) in zip(axes,labels.items()):
        group=[r for r in rows if r['dataset']==dataset]
        maximum=max(int(r[f]) for r in group for f in fields)
        for i,(r,label) in enumerate(zip(group,names)):
            base=i*1.55
            ax.text(0,base-.27,label,fontsize=10,weight='bold')
            for j,(field,color) in enumerate(zip(fields,[BLUE,GREEN,PINK])):
                value=int(r[field]);y=base+j*.28
                ax.barh(y,value/maximum,height=.22,color=color)
                ax.text(value/maximum+.025,y,f'{value:,}',fontsize=9,va='center')
            ratio=float(r['injection_character_reduction'])
            note='Empty output (failure)' if int(r['fact_count'])==0 else (f'{1-ratio:.2f}x history length' if ratio<0 else f'{ratio:.1%} shorter')
            ax.text(0,base+.92,note,fontsize=9,color='#923D38' if ratio<0 or int(r['fact_count'])==0 else '#333333')
        ax.set_title(dataset,fontsize=11,weight='bold',loc='left',pad=8)
        ax.set(xlim=(0,1.49),ylim=(4.35,-.55),xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set_visible(False)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip([BLUE,GREEN,PINK],['Dialogue','Current-state view','Final context / selection'])],loc='upper center',ncol=3,frameon=False,fontsize=10,bbox_to_anchor=(.5,1.01),columnspacing=1)
    fig.text(.02,.005,'Labels: character counts. Bar scales differ by dataset.',fontsize=9)
    save(fig,'compression_cases')


def flows():
    examples=[pick('MemBench','state_update_success'),pick('LoCoMo','temporal_success'),pick('AlpsBench','high_coverage_extraction')]
    rows=[]
    for c in examples:
        counts={'Selected':len(c['selected_items']),'Not selected':len(c['excluded_items'])} if c['dataset']=='AlpsBench' else Counter(t['operation'] for s in c['states'] for t in s.get('transitions',[]))
        total=sum(counts.values())
        rows.append([c['dataset'],f'{total} '+('candidates' if c['dataset']=='AlpsBench' else 'operations'), '\n'.join(f'{k.capitalize()}: {n} ({n/total:.1%})' for k,n in counts.items())])
    grid('memory_information_flow',['Dataset','Recorded input','Recorded outcomes'],rows,[.22,.28,.50],[BLUE,GREEN,PURPLE])


def timeline():
    c=pick('MemBench','state_update_success');s=next(s for s in c['states'] if s['stateKey']=='climb_fest::location::long_term');ts=s['transitions']
    grid('state_update_timeline',['1. Create','2. Explicit correction','3. Active state'],[[
        f"Climb Fest\nLocation: {ts[0]['toValue']}\n\"{ts[0]['evidence']}\"\nSource: {ts[0]['sourceTurnId']}",
        f"Climb Fest\nLocation: {ts[1]['toValue']}\n\"{ts[1]['evidence']}\"\nSource: {ts[1]['sourceTurnId']}",
        f"Current: {s['value']}\nStatus: {s['status']}\nPrevious: {s['previousValues'][0]['value']}\nPrevious evidence retained."
    ]],[.34,.36,.30],[BLUE,PINK,GREEN])


def execution():
    c=pick('MemBench','complex_executor_success');e=c['executor'];audit=e['aggregateAudit']
    grid('query_execution_path',['1. Query and plan','2. Matching entities','3. Result'],[[
        c['question']+'\nOperation: '+e['operation']+'\n'+'\n'.join(audit['filters']),
        '\n'.join(m['displayName']+'\nSan Jose, CA' for m in audit['matched']),
        f"Count: {audit['matchedProfiles']}\nComputed: {e['answer']}\nModel: {c['prediction']['hypothesis']}\nGold: {c['gold_answer']}"
    ]],[.40,.31,.29],[BLUE,GREEN,PINK])


def evidence():
    c=pick('MemBench','complex_executor_success');rows=[]
    for m in c['executor']['aggregateAudit']['matched']:
        f=next(f for f in m['matchedFields'] if f['value']=='San Jose, CA');parts=f['stateKey'].split('::')
        rows.append([f['evidence']+'\nSource: '+f['sourceTurnId'],f"{m['displayName']}\n{f['attribute']} = {f['value']}\nScope: {parts[2]}; context: {'::'.join(parts[3:])}",'San Jose match\nCount: +1'])
    grid('evidence_to_state',['Source evidence','Conditional record','Executor use'],rows,[.39,.40,.21],[BLUE,GREEN,PINK])


def contrast():
    rows=[]
    for label in ['state_update_success','retrieval_bottleneck_failure']:
        c=pick('MemBench',label);p=c['prediction']
        rows.append([c['question'],'Yes' if p['structured_gold_in_state'] else 'No','Yes' if p['structured_gold_in_retrieved'] else 'No',f"Model: {p['hypothesis']}\nGold: {c['gold_answer']}"])
    grid('success_failure_trace',['Question','In state','Retrieved','Final answer'],rows,[.40,.12,.13,.35],[BLUE,GREEN,ORANGE,PINK])


compression();flows();timeline();execution();evidence();contrast()
(ROOT/'paper_figure_style.json').write_text(json.dumps({'font':FONT,'body_pt':10.5,'target_width_inches':7,'figure_sizes_inches':SIZES},indent=2)+'\n')
