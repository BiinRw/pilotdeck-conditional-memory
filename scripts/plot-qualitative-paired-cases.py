"""Audited archival comparison; no model execution or synthetic outcomes."""
import hashlib
import csv
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mechanisms',HERE/'plot-qualitative-mechanisms.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
PROJECT=HERE.parents[1]
RUNS=PROJECT/'long_memory_benchmark_runs'
CID='membench:paper:subdataset1:ps-fm:aggregative:roles:7'
FULL=RUNS/'membench_ablation_full_qwen_8groups_20260715_current/s1_ps_fm'
BASE=RUNS/'membench_ablation_no_executor_qwen_8groups_20260715_corrected/s1_ps_fm'
OUT=m.ROOT/'paired_case_figures'
OUT.mkdir(exist_ok=True)
m.OUT=OUT
node,text,arrow=m.node,m.text,m.arrow
BLUE,GREEN,PINK,ORANGE,PURPLE=m.BLUE,m.GREEN,m.PINK,m.ORANGE,m.PURPLE


def rows(p):
    return [json.loads(l) for l in p.open() if l.strip()]


def trace(path,cid):
    return next(t for t in rows(path/'traces.jsonl') if t['case_id']==cid)


def snapshot(t):
    for p in (Path(t['pilot_home'])/'structured-memory').rglob('states.json'):
        d=json.loads(p.read_text())
        if d.get('sessionId')==t['session_id']:
            digest=hashlib.sha256(json.dumps({'facts':d['facts'],'states':d['states']},sort_keys=True).encode()).hexdigest()
            return p,d,digest
    raise ValueError('No saved snapshot for '+t['case_id'])


full,base=trace(FULL,CID),trace(BASE,CID)
fp,fs,fh=snapshot(full);bp,bs,bh=snapshot(base)
assert fh==bh, 'Not a same-snapshot comparison'
assert full['base_final_prompt']==base['base_final_prompt']
assert base['memory_context']['sources']==['structured_memory_states']
assert full['prediction']['value_correct'] and not base['prediction']['value_correct']
assert full['answer_source']=='structured_executor_override' and base['answer_source']=='model'
source=next(c for c in rows(PROJECT/'long_memory_benchmark_data_membench_paper_subdataset1_ps_fm/long_memory_cases.sample.jsonl') if c['case_id']==CID)
audit=full['memory_context']['structured']['executor']['aggregateAudit']
assert audit['matchedProfiles']==4
for person,date in [('Avery Caldwell','March 1st'),('Chloe Mercer','April 16th'),
                    ('Ethan Blake','May 30th'),('Maya Sinclair','February 6th')]:
    assert person in base['memory_context']['context'] and date in base['memory_context']['context']


def compression():
    c=m.pick('complex_executor_success')
    ft=trace(FULL,c['case_id'])
    assert ft['answer_source']=='structured_executor_override'
    turns={t['turn_id']:t for t in c['raw_turns']}
    fig,ax=m.canvas(5.25)
    m.heading(ax,5.05,'01  Less dialogue, retained task evidence','One observed case')
    node(ax,.16,4.45,6.84,.39,'Q: '+c['question'],BLUE,10.5)
    text(ax,.2,4.17,'Needed: event identity + location; greetings and design commentary do not supply either.',9.5)
    text(ax,.17,3.89,'Original dialogue excerpts',11,True)
    text(ax,4.12,3.89,'Task-relevant representation',11,True)
    excerpts=[
        ('0:0:user',"I'm going to attend TrendFusion.",'Identity also appears in the location statement.',None),
        ('0:1:user','TrendFusion is based in San Jose, CA.','',PINK),
        ('0:1:assistant',"That's great to know! San Jose has a vibrant\ntech scene and a lot of innovation happening.",'Conversational elaboration',None),
        ('0:2:user','Yes, I heard it will have a lot of focus\non design trends.','Different attribute, not needed for this count',None),
        ('0:16:user','InnovateX\u2120 is located in San Jose, CA.','',BLUE),
        ('0:82:user','ClimbArt Fest is happening in San Jose, CA.','',GREEN),
    ]
    retained=[]
    for i,(sid,clause,note,color) in enumerate(excerpts):
        assert clause.replace('\n',' ') in turns[sid]['content']
        y=3.36-i*.43
        ax.add_patch(m.Rectangle((.16,y),3.38,.35,fc=m.matplotlib.colors.to_rgba(color or '#BBBBBB',.17),ec='none'))
        text(ax,.22,y+.175,clause,8.7,color=m.INK if color else m.GRAY)
        text(ax,3.50,y+.045,sid,7.5,color=m.GRAY,ha='right')
        if color:retained.append((sid,y,color))
    names=['TrendFusion','InnovateX','ClimbArt Fest']
    for j,((sid,y,color),name) in enumerate(zip(retained,names)):
        dest=3.12-j*.59
        node(ax,4.15,dest,2.85,.43,name+' | San Jose, CA\nsource: '+sid,color,9.5)
        arrow(ax,(3.57,y+.175),(4.12,dest+.215),color,curve=.08*(j-1))
    text(ax,5.57,1.68,'Entity and location retained; source links preserved.',8.8,ha='center',color=m.GRAY)
    node(ax,4.15,1.08,2.85,.43,'System output: 3 events = gold\nAnswer source: executor override',PURPLE,9.5)
    text(ax,.17,.97,'Grey text is omitted from this displayed task view, not necessarily from all memory.',9,color=m.GRAY)
    text(ax,.17,.79,'Place/time suffixes and intervening turns are omitted from these source excerpts.',8.7,color=m.GRAY)
    vals=[c['metrics'][k]['characters'] for k in ['raw_history','compact_state_view','injected_memory_context']]
    for x,value,label,col in zip([.17,2.50,4.83],vals,['Full dialogue','Current-state text','Full injected context'],[BLUE,GREEN,PINK]):
        text(ax,x,.57,f'{label}: {value:,} chars',9)
        ax.add_patch(m.Rectangle((x,.29),2.1,.12,fc='#EEEEEE'))
        ax.add_patch(m.Rectangle((x,.29),2.1*value/vals[0],.12,fc=col))
    text(ax,7,.10,f'{1-vals[2]/vals[0]:.1%} shorter injection; successful answer in this case',9,True,ha='right')
    m.save(fig,'01_compression_content_contrast',[c['case_id']],
           'Shown task view is an explanatory selection of real executor evidence, not a new stored snapshot. All quotes verified against raw turns. Original suffix metadata omitted. Final answer is executor override, not model generation.')
    return {'case_id':c['case_id'],'excerpt_source_ids':[e[0] for e in excerpts],
            'raw_turns':[turns[e[0]] for e in excerpts],'metrics':c['metrics'],
            'answer_source':ft['answer_source'],'final_answer':ft['assistant_text']}


def comparison():
    fig,ax=m.canvas(5.6)
    m.heading(ax,5.40,'03  Same memory, different reading paths','Archived paired case')
    node(ax,.16,4.76,6.84,.39,'Q: How many people have birthdays in the first half of the year?',BLUE,10.5)
    text(ax,.17,4.53,'Same original question/options; saved facts + states verified by SHA-256.',9.5)
    node(ax,1.75,3.93,3.70,.39,'Shared snapshot: 208 facts / 117 states',BLUE,10)
    arrow(ax,(2.5,3.90),(1.7,3.56),ORANGE)
    arrow(ax,(4.6,3.90),(5.3,3.56),GREEN)
    text(ax,.17,3.40,'Without executor',11,True,color='#894B46')
    text(ax,3.90,3.40,'Full reading path',11,True,color='#276A58')
    node(ax,.17,1.62,3.06,1.58,
         '16 retrieved state records\n\nAvery: Mar 1 [multiple keys]\nChloe: Apr 16 [duplicate records]\nEthan: May 30 [alias keys]\nMaya: Feb 6 [record #15]\n+ second-half birthdays',ORANGE,10)
    text(ax,.2,1.39,'All four target birthdays are present.',9.5,True)
    text(ax,.2,1.17,'No deterministic entity-level count supplied.',9,color=m.GRAY)
    # Right path visualizes the actual distinct-entity aggregate audit.
    for i,entry in enumerate(audit['matched']):
        value=next(f['value'] for f in entry['matchedFields'] if f['attribute']=='birthday')
        y=2.83-i*.34
        node(ax,3.9,y,3.09,.25,entry['displayName']+'  |  '+value,GREEN,9.5)
    text(ax,5.44,1.58,'Filter: birthday month in January-June',9.3,ha='center')
    text(ax,5.44,1.36,'COUNT distinct matching entities = 4',9.5,True,ha='center')
    text(ax,5.44,1.13,'12 state records + executor summary injected',9,ha='center',color=m.GRAY)
    arrow(ax,(1.70,1.03),(1.70,.87),ORANGE)
    arrow(ax,(5.44,1.03),(5.44,.87),GREEN)
    node(ax,.17,.36,3.06,.47,'Model output: C = 3 people\nIncorrect (gold: B = 4)',ORANGE,10)
    node(ax,3.9,.36,3.09,.47,'System output: B = 4 people\nCorrect; executor override',GREEN,10)
    text(ax,.17,.13,'Pipeline contrast, not equal-budget retrieval: 16 vs 12 states; answer routes differ.',9,color=m.GRAY)
    m.save(fig,'03_paired_executor_contrast',[CID],
           'Same saved facts/states hashes and base question. Both have aggregate plans. Baseline has no conditional-memory fallback; all four target birthdays present. Difference is executed organization and answer route, not missing target recall. Budgets differ; qualitative pipeline comparison only.')


compression_data=compression();comparison()
record={
    'comparison_case':CID,'question':source['question'],'choices':source['choices'],'gold':source['answer'],
    'full_trace_path':str(FULL/'traces.jsonl'),'baseline_trace_path':str(BASE/'traces.jsonl'),
    'full_snapshot':str(fp),'baseline_snapshot':str(bp),'facts_states_sha256':fh,
    'snapshot_fact_count':len(fs['facts']),'snapshot_state_count':len(fs['states']),
    'full':full,'baseline':base,'compression':compression_data,
    'limitations':['Not equal injection budgets','Full answer uses executor override, baseline uses model',
                   'Saved snapshot counts differ from runtime derived counts (229 facts / 139 states)',
                   'All four target birthdays present in baseline; no recall gain claimed',
                   'Archival example does not isolate version, model stochasticity, or every runtime setting']}
(OUT/'paired_case_audit.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
(OUT/'manifest.json').write_text(json.dumps(m.MANIFEST,indent=2)+'\n')
baseline_by_id={t['case_id']:t for t in rows(BASE/'traces.jsonl')}
screen=[]
for t in rows(FULL/'traces.jsonl'):
    b=baseline_by_id.get(t['case_id'])
    if not b or ':aggregative:' not in t['case_id']:continue
    screen.append({'case_id':t['case_id'],'full_value_correct':t['prediction']['value_correct'],
                   'baseline_value_correct':b['prediction']['value_correct'],
                   'full_answer_source':t['answer_source'],'baseline_answer_source':b['answer_source'],
                   'baseline_context_sources':'|'.join(b['memory_context']['sources']),
                   'selected':t['case_id']==CID})
with (OUT/'candidate_screen.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(screen[0]));writer.writeheader();writer.writerows(screen)
