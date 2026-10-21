"""Descriptive population figures from archived runs; no new model calls."""
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/cpmem-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, ScalarFormatter, NullFormatter, FuncFormatter

PROJECT=Path(__file__).resolve().parents[2]
RUNS=PROJECT/'long_memory_benchmark_runs'
FULL=RUNS/'membench_ablation_full_qwen_8groups_20260715_current'
BASE=RUNS/'membench_ablation_no_executor_qwen_8groups_20260715_corrected'
LOCO=RUNS/'locomo_state_v2_state_evidence_fallback_finalqa_qwen_20260828'
OUT=PROJECT/'PilotDeck/docs/population_figures_2026-10-13'
OUT.mkdir(exist_ok=True)
COLORS=['#66C2A5','#EA8379','#7DAEE0','#E78AC3','#B395BD']
GREEN,ORANGE,BLUE,PINK,PURPLE=COLORS
if os.environ.get('PAPER_FONT_DIR'):
    for p in font_manager.findSystemFonts(fontpaths=[os.environ['PAPER_FONT_DIR']]):
        font_manager.fontManager.addfont(p)
FONT='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':10,'axes.titlesize':11,
                     'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':10,
                     'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,
                     'axes.spines.right':False})
GROUPS=['s1_ps_fm','s1_os_fm','s1_ps_rm','s1_os_rm','s2_ps_fm','s2_os_fm','s2_ps_rm','s2_os_rm']


def readlines(path):
    with path.open() as f:
        for line in f:
            if line.strip():yield json.loads(line)


def unique(path,key):
    result={}
    for row in readlines(path):
        k=row[key]
        if k in result:raise ValueError(f'Duplicate {k} in {path}')
        result[k]=row
    return result


def chars(s):
    return len(s.encode('utf-16-le'))//2


def history_len(c):
    return chars('\n'.join(t.get('content',t.get('text','')) for s in c['sessions'] for t in s['turns']))


def label(g):
    subset,scenario,kind=g.split('_')
    # S2 observation files are under data2test/100k; do not silently call them 10K.
    return f'{scenario.upper()}-{kind.upper()} {subset.upper()}'


def csvout(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def save(fig,name):
    if os.environ.get('PAPER_EXPORT_DIR'):
        from paper_figure_export import export
        target,_=export(fig,name)
        print('Paper export:',target,flush=True)
        return
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=350,bbox_inches='tight',pad_inches=.045,facecolor='white')
    plt.close(fig)
    print('Rendered',name,flush=True)


def clean(ax):
    ax.spines['left'].set_visible(False);ax.tick_params(axis='both',length=0)
    ax.grid(axis='x',color='#E6E6E6',lw=.5,zorder=0)


MEM=[];PAIR=[];SOURCES=[];COMP=[];COUNTS=[]
for g in GROUPS:
    summary=json.loads((FULL/g/'summary.json').read_text())
    cp=Path(summary['casesPath'])
    lengths={c['case_id']:history_len(c) for c in readlines(cp)}
    traces=unique(FULL/g/'traces.jsonl','case_id')
    baseline=unique(BASE/g/'traces.jsonl','case_id')
    COUNTS.append({'group':g,'source_cases':len(lengths),'full_traces':len(traces),'baseline_traces':len(baseline),
                   'paired_cases':len(traces.keys()&baseline.keys()),'reported_total':summary['total']})
    for cid,t in traces.items():
        mc=t['memory_context'];s=mc.get('structured') or {};p=t['prediction']
        context=mc.get('context')
        raw=lengths.get(cid)
        injected=chars(context) if isinstance(context,str) else None
        plan=(s.get('queryPlan') or {}).get('operation','missing')
        executor=s.get('executor');op=executor.get('operation','missing') if isinstance(executor,dict) else 'none'
        timing=mc.get('readTiming') or {}
        rt=timing.get('meanSecondsPerOp')
        row={'dataset':'MemBench','group':g,'case_id':cid,'task':p['question_type'].split('/')[-2],
             'history_chars':raw,'context_chars':injected,'ratio':injected/raw if raw and injected is not None else None,
             'empty_context':injected==0,'fact_count':s.get('factCount'),'state_count':s.get('stateCount'),
             'state_hit':p.get('structured_gold_in_state'),'retrieval_hit':p.get('structured_gold_in_retrieved'),
             'value_correct':p.get('value_correct'),'plan':plan,'executor_result':op,
             'answer_source':t.get('answer_source','missing'),'rt_seconds':rt}
        MEM.append(row);COMP.append(row)
        if cid in baseline:
            b=baseline[cid];bp=b['prediction'];bs=b['memory_context'].get('structured') or {}
            assert t['base_final_prompt']==b['base_final_prompt'],cid
            aok=p.get('value_correct');bok=bp.get('value_correct')
            assert type(aok) is bool and type(bok) is bool
            outcome='both_correct' if aok and bok else 'full_only' if aok else 'baseline_only' if bok else 'both_wrong'
            PAIR.append({'group':g,'case_id':cid,'task':row['task'],'outcome':outcome,
                         'full_answer_source':row['answer_source'],'baseline_answer_source':b.get('answer_source'),
                         'full_selected':s.get('retrievedCount'),'baseline_selected':bs.get('retrievedCount'),
                         'baseline_sources':'|'.join(b['memory_context'].get('sources',[]))})
    for p in [FULL/g/'traces.jsonl',BASE/g/'traces.jsonl',cp]:
        SOURCES.append({'path':str(p.relative_to(PROJECT)),'bytes':p.stat().st_size})
    print('Loaded',g,len(traces),flush=True)

# LoCoMo histories are repeated by question. Stream source rows; do not retain dialogue text.
locopred=unique(LOCO/'predictions.jsonl','case_id')
lococontext=unique(LOCO/'contexts.jsonl','case_id')
locorows=[]
for conv in sorted({cid.split(':')[0] for cid in lococontext}):
    p=PROJECT/'long_memory_benchmark_data_locomo_cpmem'/conv/'long_memory_cases.sample.jsonl'
    SOURCES.append({'path':str(p.relative_to(PROJECT)),'bytes':p.stat().st_size})
    for c in readlines(p):
        cid=c['case_id']
        if cid not in lococontext or cid not in locopred:continue
        ctx=lococontext[cid]['memory_context'];raw=history_len(c);n=chars(ctx)
        r={'dataset':'LoCoMo','group':'locomo','case_id':cid,'task':str(c.get('question_type')),
           'history_chars':raw,'context_chars':n,'ratio':n/raw if raw else None,
           'empty_context':n==0,'conversation':conv}
        locorows.append(r)
COMP+=locorows
assert len({r['case_id'] for r in locorows})==len(locorows)
for p in [LOCO/'predictions.jsonl',LOCO/'contexts.jsonl']:
    SOURCES.append({'path':str(p.relative_to(PROJECT)),'bytes':p.stat().st_size})
csvout('membench_per_case.csv',MEM)
csvout('paired_outcomes.csv',PAIR)
csvout('group_counts.csv',COUNTS)
csvout('compression_per_case.csv',[{k:r.get(k) for k in ['dataset','group','case_id','history_chars','context_chars','ratio','empty_context','fact_count','state_count']} for r in COMP])


def compression_plot():
    fig,axes=plt.subplots(1,3,figsize=(7.5,3.55))
    fig.subplots_adjust(left=.075,right=.985,bottom=.18,top=.76,wspace=.30)
    summary=[]
    for ax,groups,title in zip(axes,[GROUPS[:4],GROUPS[4:],['locomo']],['MemBench: short histories','MemBench: long histories','LoCoMo: full histories']):
        total=0;excluded=0
        for i,g in enumerate(groups):
            rr=[r for r in COMP if r['group']==g]
            valid=[r['ratio']*100 for r in rr if r['ratio'] is not None and r['context_chars']>0]
            total+=len(rr);excluded+=len(rr)-len(valid)
            if not valid:continue
            a=np.sort(valid);q=np.percentile(a,[25,50,75])
            summary.append({'group':g,'n_all':len(rr),'n_nonempty_valid':len(a),'empty':sum(r['empty_context'] for r in rr),
                            'median_retained_percent':q[1],'q25':q[0],'q75':q[2],
                            'above_history_count':sum(x>100 for x in a),'max_retained_percent':max(a)})
            name=f'{label(g)} (n={len(a)})' if g!='locomo' else f'1,986 Q / 10 dialogues' if len(a)==1986 else f'n={len(a)} questions'
            ax.step(np.r_[a[0],a],np.r_[0,np.arange(1,len(a)+1)/len(a)],where='post',lw=1.7,color=[BLUE,GREEN,PINK,PURPLE][i],label=name)
            ax.plot(q[1],.5,'o',ms=4,color=[BLUE,GREEN,PINK,PURPLE][i])
        ax.set_xscale('log')
        ticks=[1,10,100,500] if len(groups)>1 and groups[0].startswith('s1') else [.1,.3,1,3] if len(groups)>1 else [2,3,4,5,7]
        ax.set_xticks(ticks);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if groups[0].startswith('s1'):
            ax.axvline(100,color='#666666',ls='--',lw=.8)
        ax.set_ylim(0,1.02);ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title+'\n'+f'n={total}; excluded={excluded}',fontsize=10)
        ax.set_xlabel('Injected / history (%)',fontsize=9.5)
        ax.grid(color='#E6E6E6',lw=.5)
        ax.legend(loc='lower right',fontsize=7.9,frameon=True,facecolor='white',edgecolor='none',framealpha=.85,handlelength=1.2,borderpad=.2)
        if g=='locomo':
            ax.text(.03,.94,f'Median: {q[1]:.2f}%',transform=ax.transAxes,va='top',fontsize=9)
    axes[0].set_ylabel('Fraction of questions')
    fig.suptitle('01  How broadly does memory reduce injected history?',x=.07,ha='left',fontsize=12,fontweight='bold')
    fig.text(.07,.035,'UTF-16 character ratios, not tokens. Log x-axis; dots mark medians. Empty contexts excluded, not counted as wins.',fontsize=8.5)
    save(fig,'01_compression_distribution');csvout('compression_summary.csv',summary)


def stage_plot():
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.9),sharey=True)
    fig.subplots_adjust(left=.25,right=.98,top=.72,bottom=.20,wspace=.25)
    groups=[{'simple','noisy','conditional','knowledge_update'},{'aggregative','comparative','post_processing'}]
    labels=['State + / Context +','State + / Context -','State - / Context +','State - / Context -']
    combos=[(True,True),(True,False),(False,True),(False,False)]
    export=[]
    for ax,tasks,title in zip(axes,groups,['Fact lookup / update','Aggregation / comparison / transform']):
        rr=[r for r in MEM if r['task'] in tasks]
        valid=[r for r in rr if type(r['state_hit']) is bool and type(r['retrieval_hit']) is bool and type(r['value_correct']) is bool]
        for y,(s,h) in enumerate(combos):
            branch=[r for r in valid if r['state_hit']==s and r['retrieval_hit']==h]
            yes=sum(r['value_correct'] for r in branch);no=len(branch)-yes
            ax.barh(y,yes,color=GREEN,height=.56,zorder=3)
            ax.barh(y,no,left=yes,color=ORANGE,height=.56,zorder=3)
            ax.text(len(branch)+2,y,str(len(branch)),va='center',fontsize=9)
            export.append({'stratum':title,'n_total':len(valid),'state_hit':s,'context_hit':h,'correct':yes,'incorrect':no,'n_branch':len(branch)})
        ax.set_title(title+f'\nn={len(valid)}; missing={len(rr)-len(valid)}',fontsize=10)
        ax.set_xlabel('Questions (branch totals labelled)');clean(ax)
        ax.set_xlim(0,max(sum(x['n_branch'] for x in export if x['stratum']==title and x['state_hit']==s and x['context_hit']==h) for s,h in combos)*1.17+1)
    axes[0].set_yticks(range(4),labels);axes[0].invert_yaxis()
    fig.suptitle('02  Where lexical hits and answer correctness diverge',x=.04,ha='left',fontsize=12,fontweight='bold')
    fig.legend(handles=[Patch(color=GREEN,label='Value-correct'),Patch(color=ORANGE,label='Incorrect')],loc='upper center',bbox_to_anchor=(.60,.90),ncol=2,frameon=False,fontsize=10)
    fig.text(.04,.045,'MemBench, both lengths pooled by task. + / - are saved lexical hits, NOT complete semantic-evidence coverage.\nDerived answers can be correct without a literal gold string. Reflective/recommendation tasks excluded.',fontsize=8.5)
    save(fig,'02_stage_diagnostic_paths');csvout('stage_paths.csv',export)


def paired_plot():
    outcomes=['both_correct','full_only','baseline_only','both_wrong']
    colors=[BLUE,GREEN,ORANGE,PURPLE]
    fig=plt.figure(figsize=(7.5,5.0))
    ax=fig.add_axes([.23,.20,.73,.59]);detail=fig.add_axes([.23,.035,.73,.065])
    export=[]
    def bars(axis,y,rr):
        counts=Counter(r['outcome'] for r in rr);start=0
        for o,col in zip(outcomes,colors):
            width=100*counts[o]/len(rr)
            axis.barh(y,width,left=start,height=.63,color=col,zorder=3)
            if width>=3:axis.text(start+width/2,y,f'{width:.0f}%',ha='center',va='center',fontsize=9 if width>=7 else 8,zorder=4)
            start+=width
        return counts
    for y,g in enumerate(GROUPS):
        rr=[r for r in PAIR if r['group']==g];counts=bars(ax,y,rr)
        export.append({'group':g,'n':len(rr),**{o:counts[o] for o in outcomes},
                       'net_gain_pp':100*(counts['full_only']-counts['baseline_only'])/len(rr)})
    ax.set_yticks(range(8),[label(g)+f' (n={sum(r["group"]==g for r in PAIR)})' for g in GROUPS]);ax.invert_yaxis()
    ax.set_xlim(0,100);ax.xaxis.set_major_formatter(PercentFormatter());clean(ax)
    rr=[r for r in PAIR if r['group']=='s1_ps_fm' and r['task']=='aggregative'];counts=bars(detail,0,rr)
    detail.set(yticks=[0],yticklabels=[f'PS-FM S1\nAggregate (n={len(rr)})'],xticks=[],xlim=(0,100));clean(detail)
    fig.suptitle('03  Paired outcomes: full pipeline vs. without executor',x=.035,ha='left',fontsize=12,fontweight='bold')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Both correct','Full only','Ablation only','Both incorrect'])],loc='upper center',bbox_to_anchor=(.52,.915),ncol=4,frameon=False,fontsize=9.5,columnspacing=1)
    fig.text(.035,.13,'Value accuracy; paired by case ID and identical question/options. Budgets and answer routes differ.\nBottom: the same 40-case stratum used to select the qualitative example; all outcomes retained.',fontsize=8.5)
    save(fig,'03_paired_outcome_distribution');csvout('paired_summary.csv',export)


def routing_plot():
    ops=[op for op,n in Counter(r['plan'] for r in MEM).most_common()]
    fig=plt.figure(figsize=(7.5,5.15));axs=[fig.add_axes(b) for b in [[.18,.30,.32,.46],[.58,.30,.15,.46],[.80,.30,.17,.46]]]
    labels={'direct_lookup':'Direct','reverse_lookup':'Reverse','aggregate':'Aggregate','compare':'Compare','transform':'Transform','abstract':'Abstract','recommendation':'Recommend'}
    export=[]
    for y,op in enumerate(ops):
        rr=[r for r in MEM if r['plan']==op]
        counts=[sum(r['executor_result']==op for r in rr),sum(r['executor_result'] not in [op,'none'] for r in rr),sum(r['executor_result']=='none' for r in rr)]
        offset=0
        for n,col in zip(counts,[GREEN,PINK,BLUE]):
            axs[0].barh(y,n,left=offset,color=col,height=.60,zorder=3);offset+=n
        axs[0].text(offset+4,y,str(offset),va='center',fontsize=9)
        acc=np.mean([r['value_correct'] for r in rr]);axs[1].plot(acc*100,y,'o',color=PURPLE,ms=6)
        axs[1].text(acc*100+5,y,f'{acc:.0%}',va='center',fontsize=8.5)
        times=[r['rt_seconds'] for r in rr if r['rt_seconds'] is not None and r['rt_seconds']>=0]
        q=np.percentile(times,[25,50,75]) if times else [float('nan')]*3
        axs[2].plot([q[0],q[2]],[y,y],color=ORANGE,lw=3)
        axs[2].plot(q[1],y,'o',color='#654039',ms=4)
        export.append({'planned_operation':op,'n':len(rr),'matching_result':counts[0],'different_result':counts[1],
                       'no_result':counts[2],'value_accuracy':acc,'rt_n':len(times),'rt_q25_seconds':q[0],
                       'rt_median_seconds':q[1],'rt_q75_seconds':q[2]})
    for ax in axs:
        ax.set_ylim(len(ops)-.5,-.5);clean(ax)
    axs[0].set_yticks(range(len(ops)),[labels.get(o,o) for o in ops]);axs[0].set_xlabel('Queries by planned operation');axs[0].set_xlim(0,max(Counter(r['plan'] for r in MEM).values())*1.18)
    axs[1].set(yticks=[],xlim=(0,128),xticks=[0,50,100]);axs[1].set_xlabel('Value acc. (%)')
    axs[2].set(yticks=[]);axs[2].set_xlabel('RT (s/op)');axs[2].set_title('Median + IQR',fontsize=9)
    sourceax=fig.add_axes([.18,.13,.79,.055]);count=Counter(r['answer_source'] for r in MEM);offset=0
    for (name,n),col in zip(count.items(),[BLUE,PINK,PURPLE,ORANGE]):
        sourceax.barh(0,n,left=offset,height=.8,color=col)
        shown='Model' if name=='model' else 'Executor override' if name=='structured_executor_override' else name
        sourceax.text(offset+n/2,0,f'{shown}: {n} ({n/len(MEM):.1%})',ha='center',va='center',fontsize=9)
        offset+=n
    sourceax.set(xlim=(0,len(MEM)),xticks=[],yticks=[]);sourceax.axis('off')
    fig.text(.035,.15,'Final source',fontsize=9)
    fig.suptitle(f'04  Planned paths, logged executor results and answer sources (n={len(MEM):,})',x=.035,ha='left',fontsize=11.5,fontweight='bold')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip([GREEN,PINK,BLUE],['Same-operation result','Different-operation result','No executor result'])],loc='upper center',bbox_to_anchor=(.54,.91),ncol=3,frameon=False,fontsize=9,columnspacing=1)
    fig.text(.035,.025,'MemBench, eight settings pooled. A logged result is not proof of successful execution.\nNo-result can be intentional (e.g. abstraction). RT is logged memory read time, not answer latency.',fontsize=8.5)
    save(fig,'04_routing_usage_outcomes_cost');csvout('routing_summary.csv',export)
    csvout('routing_transitions.csv',[{'plan':p,'logged_executor_operation':e,'answer_source':a,'n':n} for (p,e,a),n in Counter((r['plan'],r['executor_result'],r['answer_source']) for r in MEM).items()])


compression_plot();stage_plot();paired_plot();routing_plot()
(OUT/'manifest.json').write_text(json.dumps({'font':FONT,'membench_n':len(MEM),'locomo_n':len(locorows),'paired_n':len(PAIR),
    'full_run':str(FULL),'baseline_run':str(BASE),'locomo_run':str(LOCO),'sources':SOURCES,
    'metric':'saved value_correct (MemBench); no new scoring','length_unit':'UTF-16 code units',
    'population':'complete available deduplicated archived traces; not a claim of latest or best runs'},indent=2)+'\n')
print('DONE',len(MEM),len(locorows),len(PAIR),flush=True)
