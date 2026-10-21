"""Evidence-backed mechanism diagrams, with explicit labels for illustrations."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cpmem-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[1]/'docs/qualitative_figure_data_2026-10-10'
OUT = ROOT/'mechanism_figures'
OUT.mkdir(exist_ok=True)
if os.environ.get('PAPER_FONT_DIR'):
    for path in font_manager.findSystemFonts(fontpaths=[os.environ['PAPER_FONT_DIR']]):
        font_manager.fontManager.addfont(path)
FONT = 'Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':10,
                     'pdf.fonttype':42,'svg.fonttype':'path','mathtext.fontset':'stix'})
BLUE,GREEN,PINK,ORANGE,PURPLE = '#7DAEE0','#66C2A5','#E78AC3','#EA8379','#B395BD'
INK,GRAY = '#242424','#696969'
CASES = [json.loads(s) for s in (ROOT/'qualitative_cases.jsonl').read_text().splitlines() if s]
MANIFEST = {'font':FONT,'data':'../qualitative_cases.jsonl','figures':{}}


def pick(label):
    return next(c for c in CASES if c['dataset']=='MemBench' and c['selection_label']==label)


def canvas(h):
    fig=plt.figure(figsize=(7.2,h))
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,7.2),ylim=(0,h));ax.axis('off')
    return fig,ax


def text(ax,x,y,s,size=10,bold=False,color=INK,ha='left',va='center'):
    return ax.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',color=color,
                   ha=ha,va=va,linespacing=1.15,zorder=5)


def node(ax,x,y,w,h,s,color=BLUE,size=10,dashed=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=0.055',
                              fc=matplotlib.colors.to_rgba(color,.16),ec=color,lw=1.1,
                              linestyle='--' if dashed else '-',zorder=3))
    t=text(ax,x+w/2,y+h/2,s,size,ha='center')
    return t


def arrow(ax,a,b,color=GRAY,dashed=False,curve=0):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'-|>','lw':1.2,'color':color,
                'linestyle':'--' if dashed else '-','connectionstyle':f'arc3,rad={curve}',
                'shrinkA':3,'shrinkB':3},zorder=2)


def heading(ax,y,label,tag):
    text(ax,.13,y,label,11,True)
    text(ax,7.07,y,tag,9,color=GRAY,ha='right')


def save(fig,name,case_ids,notes):
    if os.environ.get('PAPER_EXPORT_DIR'):
        from paper_figure_export import export
        target,removed=export(fig,name)
        MANIFEST['figures'][target]={'cases':case_ids,'notes':notes,'removed_annotations':removed}
        print('Paper export:',target,flush=True)
        return
    fig.canvas.draw()
    # Catch clipped text before exporting (node padding is checked visually).
    bounds=fig.bbox;renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        for t in ax.texts:
            b=t.get_window_extent(renderer)
            if b.x0 < bounds.x0-1 or b.x1 > bounds.x1+1 or b.y0 < bounds.y0-1 or b.y1 > bounds.y1+1:
                raise ValueError(f'Text outside canvas: {t.get_text()}')
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=350,bbox_inches='tight',pad_inches=.025,facecolor='white')
    MANIFEST['figures'][name]={'cases':case_ids,'notes':notes,'inches':list(fig.get_size_inches())}
    plt.close(fig);print(name,flush=True)


def compression():
    c=pick('complex_executor_success');audit=c['executor']['aggregateAudit']
    fig,ax=canvas(5.25)
    heading(ax,5.05,'(a) Evidence becomes query-ready memory','Observed trace')
    node(ax,.16,4.45,6.84,.39,'Q: '+c['question'],BLUE,11)
    text(ax,.2,4.18,'Required: event identities + matching locations; count distinct matching entities.',10)
    for x,label in [(.16,'Dialogue evidence'),(2.8,'Structured read view'),(5.35,'Injected context')]:
        text(ax,x,3.88,label,10.5,True)
    matches=audit['matched'];cols=[GREEN,BLUE,PINK]
    for i,(m,color) in enumerate(zip(matches,cols)):
        f=next(f for f in m['matchedFields'] if f['value']=='San Jose, CA')
        y=3.02-i*.78
        # Verbatim factual clauses; service mark retained in the source excerpt.
        clause=f['evidence'].replace(' is happening in ','\nis happening in ').replace(' is located in ','\nis located in ').replace(' is based in ','\nis based in ')
        node(ax,.16,y,2.18,.61,clause,color,9.3)
        text(ax,.21,y-.095,f['sourceTurnId'],8.5,color=GRAY)
        node(ax,2.8,y,2.04,.61,m['displayName']+'\n'+f['attribute']+' = San Jose, CA',color,9.5)
        arrow(ax,(2.37,y+.3),(2.77,y+.3),color)
        arrow(ax,(4.87,y+.3),(5.35,2.6),color,curve=(i-1)*.18)
    node(ax,5.35,2.13,1.65,.94,'3 matched entities\n+ source links\nDerived answer: 3',PURPLE,10)
    arrow(ax,(6.17,2.10),(6.17,1.85),PINK)
    node(ax,5.35,1.32,1.65,.49,'System: '+c['prediction']['hypothesis']+'\nGold: '+c['gold_answer'],PINK,9.5)
    text(ax,3.82,1.25,'scope = session; context = event',9,ha='center',color=GRAY)
    node(ax,.16,.88,2.18,.35,'Other dialogue omitted here',BLUE,9,dashed=True)
    text(ax,2.8,.96,'Only selected paths shown; not lossless compression.',9,color=GRAY)
    ax.plot([.16,7],[.69,.69],color='#DDDDDD',lw=.7)
    lengths=[c['metrics'][k]['characters'] for k in ['raw_history','compact_state_view','injected_memory_context']]
    for x,w,value,label,color in zip([.16,2.8,5.35],[2.18,2.04,1.65],lengths,['History','Current-state text','Full injection'],[BLUE,GREEN,PINK]):
        text(ax,x,.53,f'{label}: {value:,} chars',9)
        ax.add_patch(Rectangle((x,.24),w,.12,fc='#EFEFEF',ec='none'))
        ax.add_patch(Rectangle((x,.24),w*value/lengths[0],.12,fc=color,ec='none'))
    text(ax,7,.08,f"{c['metrics']['injection_character_reduction']:.1%} shorter injection",9,True,ha='right')
    save(fig,'01_compression_alignment',[c['case_id']],
         'Evidence/structured links are from executor audit, not necessarily the same derived keys as the saved state snapshot. Injection panel is an excerpt; lengths describe entire exported texts. No semantic losslessness claim.')


def condition_and_time():
    c=pick('state_update_success');s=next(s for s in c['states'] if s['stateKey']=='climb_fest::location::long_term')
    assert s['value']=='Miami, FL' and s['previousValues'][0]['value']=='Miami, CA'
    fig,ax=canvas(5.8)
    ax.set_ylim(-.65,5.15)
    heading(ax,4.97,'(a) Separate applicability from preference','Illustration, not a test')
    node(ax,.16,4.39,6.84,.38,'Example Q: How should you explain a technical concept to me?',BLUE,10.5)
    text(ax,6.98,4.29,'Required: answer-style preference under the technical-explanation condition',9,ha='right')
    node(ax,.16,3.35,1.46,.69,'Same subject\nSame attribute',BLUE)
    node(ax,2.16,3.8,1.65,.40,'c: technical explanation',GREEN,9.5)
    node(ax,2.16,3.04,1.65,.40,'c: brainstorming',PURPLE,9.5)
    node(ax,4.34,3.8,1.39,.40,'p: concise',GREEN)
    node(ax,4.34,3.04,1.39,.40,'p: exploratory',PURPLE)
    arrow(ax,(1.65,3.77),(2.13,4),GREEN);arrow(ax,(1.65,3.59),(2.13,3.24),PURPLE)
    arrow(ax,(3.84,4),(4.31,4),GREEN);arrow(ax,(3.84,3.24),(4.31,3.24),PURPLE)
    node(ax,5.98,3.45,1.03,.59,'Query context\ntechnical',PINK,9.5)
    arrow(ax,(5.98,3.8),(5.72,4),GREEN)
    text(ax,3.6,2.70,'Applicable: concise  |  Not applicable here: exploratory',10,ha='center')
    ax.plot([.15,7.05],[2.46,2.46],color='#DDDDDD',lw=.8)
    heading(ax,2.25,'(b) Explicit correction changes the current value','Observed MemBench trace')
    text(ax,.16,1.96,'Climb Fest / location / long-term',10,True)
    node(ax,.2,1.20,2.20,.53,'Initial statement\nMiami, CA  [0:30:user]',BLUE)
    node(ax,3.08,1.20,2.50,.53,'"I just want to clarify ..."\nMiami, FL  [0:33]',PINK)
    arrow(ax,(2.44,1.47),(3.05,1.47),PINK)
    text(ax,2.75,1.77,'update',9,ha='center')
    arrow(ax,(1.3,1.17),(1.3,.82),BLUE);arrow(ax,(4.33,1.17),(4.33,.82),PINK)
    ax.add_patch(Rectangle((.2,.49),2.43,.30,fc=BLUE,alpha=.65))
    ax.add_patch(Rectangle((2.63,.49),4.38,.30,fc=GREEN,alpha=.65))
    text(ax,1.41,.64,'Current: Miami, CA',10,ha='center')
    text(ax,4.82,.64,'Current: Miami, FL  |  active',10,ha='center')
    arrow(ax,(1.3,.47),(4.05,.22),BLUE,curve=.13)
    text(ax,4.14,.2,'Miami, CA retained in history',9.5)
    node(ax,.2,-.51,6.81,.40,'Example Q: Where is Climb Fest now?  →  Required current value: Miami, FL',BLUE,10)
    text(ax,3.6,.04,'Illustrative readout only; no recorded model answer to this question.',9,color=GRAY,ha='center')
    save(fig,'02_condition_and_state_evolution',[c['case_id']],
         'Top panel is synthetic, including the example question and applicable value. Bottom state update is observed, but its current-location question is illustrative and was not run. No exception or historical-query success is inferred.')


def execution_and_failure():
    c=pick('complex_executor_success');bad=pick('retrieval_bottleneck_failure');audit=c['executor']['aggregateAudit']
    fig,ax=canvas(5.95)
    ax.set_ylim(-.3,5.65)
    heading(ax,5.43,'(a) Query-guided evidence graph','Observed aggregation')
    text(ax,.2,5.07,'Required: identify events, verify their locations, then count matching entities.',10)
    node(ax,.17,4.52,6.83,.39,c['question'],BLUE,11)
    node(ax,.17,2.92,1.37,.84,'Query predicate\nevent + location\nSan Jose, CA',PURPLE,9.5)
    arrow(ax,(.9,4.49),(.9,3.79),PURPLE)
    for i,m in enumerate(audit['matched']):
        y=3.78-i*.75
        f=next(f for f in m['matchedFields'] if f['value']=='San Jose, CA')
        node(ax,2.01,y,2.05,.53,m['displayName']+'\nSan Jose, CA',GREEN,10)
        text(ax,4.21,y+.26,f['sourceTurnId'],9,color=GRAY)
        arrow(ax,(1.57,3.34),(1.98,y+.27),GREEN)
        arrow(ax,(4.99,y+.27),(5.48,3.29),GREEN,curve=(i-1)*.15)
        ax.plot([4.09,4.18],[y+.27,y+.27],color=GREEN,lw=1)
    node(ax,5.5,2.86,1.5,.86,'COUNT = 3\nSystem: '+c['prediction']['hypothesis']+'\nGold: '+c['gold_answer'],PINK,9.5)
    node(ax,2.01,1.70,2.05,.39,'DesignCon 2024: Houston',ORANGE,9)
    arrow(ax,(1.54,3.02),(1.98,1.9),ORANGE,dashed=True,curve=.18)
    text(ax,4.2,1.91,'Not selected: location mismatch',9,color=GRAY)
    ax.plot([.15,7.05],[1.47,1.47],color='#DDDDDD',lw=.8)
    heading(ax,1.26,'(b) A retrieval miss breaks the answer path','Recorded lexical diagnostics')
    text(ax,.17,1.02,'Q: '+bad['question'],9.5)
    text(ax,.17,.77,'Required: duration of each named event + a comparison on the same scale.',9.5,color=GRAY)
    node(ax,.17,.16,1.64,.43,'Gold in state: yes',GREEN)
    node(ax,2.46,.16,2.0,.43,'Gold in retrieval: no',ORANGE)
    node(ax,5.08,.16,1.92,.43,'Model: unknown',ORANGE)
    arrow(ax,(1.84,.38),(2.43,.38),ORANGE,dashed=True)
    text(ax,2.14,.38,'x',13,True,color='#9F3A30',ha='center')
    arrow(ax,(4.49,.38),(5.05,.38),ORANGE)
    text(ax,.17,-.1,'Gold: '+bad['gold_answer']+'  |  Lexical presence does not establish complete duration evidence.',9,color=GRAY)
    save(fig,'03_query_graph_and_retrieval_break',[c['case_id'],bad['case_id']],
         'Matched entities and excluded DesignCon are from executor audit. TrendFusion uses work_location. Failure flags are lexical diagnostics, not a new semantic evaluation; unknown is the saved model answer.')


if __name__=='__main__':
    compression();condition_and_time();execution_and_failure()
    (OUT/'manifest.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
    sources=[]
    for label in ['complex_executor_success','state_update_success','retrieval_bottleneck_failure']:
        c=pick(label)
        sources.append({k:c[k] for k in ['case_id','source_run','source_snapshot','question',
                                        'gold_answer','prediction','metrics','executor']})
        if label=='state_update_success':
            sources[-1]['illustrated_state']=next(s for s in c['states'] if s['stateKey']=='climb_fest::location::long_term')
    (OUT/'source_records.json').write_text(json.dumps(sources,indent=2,ensure_ascii=False)+'\n')
