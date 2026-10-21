import { useEffect, useRef, useState } from 'react';
import { Check, Download, Layers, MessageSquare, Network, Pencil, Plus, RefreshCw, Search, Upload, UserRound, X } from 'lucide-react';
import { authenticatedFetch } from '../../utils/api';
import { EntityGraph, StateTimeline } from './MemoryVisuals';
import MemoryChat from './MemoryChat';
import './ecsmem.css';

type State = {
  stateKey: string; kind: string; value: string; status: string; confidence: number;
  condition: { subject: string; attribute: string; scope: string; context?: string };
  evidenceCount?: number; history?: unknown[]; transitions?: unknown[]; previousValues?: unknown[]; exceptions?: unknown[];
  linkedFacts?: unknown[]; manualCorrection?: { reason: string; at: string };
};
type RecordRow = { id: string; revision: number; enabled: boolean; state: State };
type Collection = { id: string; name: string; dataset: string; session: string; source: string; count?: number };
type Profile = { entityId: string; subject: string; displayName: string; stateKeys: string[]; evidenceCount: number; fields: Record<string, { value: string; stateKey: string }[]> };
type Bundle = { collection: Collection; states: RecordRow[]; profiles: Profile[] };
type Example = { id: string; name: string; dataset: string; count: number };
type Audit = { id: number; created: string; reason: string; before: { state: State }; after: { state: State } };
const kindNames: Record<string, string> = { preference: '偏好', fact: '事实', constraint: '约束', goal: '目标' };
const scopeNames: Record<string, string> = { long_term: '长期', session: '会话', task_local: '任务局部' };
const statusNames: Record<string, string> = { active: '有效', pending: '待定', conflicted: '冲突' };
function errorMessage(e: unknown) { return e instanceof Error ? e.message : String(e); }

export default function ECSMemPanel({ projectPath }: { projectPath: string }) {
  const [collections, setCollections] = useState<Collection[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [collectionId, setCollectionId] = useState('');
  const [bundle, setBundle] = useState<Bundle | null>(null);
  const [selected, setSelected] = useState('');
  const [tab, setTab] = useState('states');
  const [query, setQuery] = useState('');
  const [kind, setKind] = useState('');
  const [scope, setScope] = useState('');
  const [status, setStatus] = useState('');
  const [subject, setSubject] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);
  const [editing, setEditing] = useState(false);
  const [audit, setAudit] = useState<Audit[]>([]);
  const [detailTab, setDetailTab] = useState('evidence');
  const [refresh, setRefresh] = useState(0);
  const fileInput = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLFormElement>(null);
  const current = bundle?.states.find(row => row.id === selected);
  const api = async (url: string, options: RequestInit = {}) => {
    const response = await authenticatedFetch(`/api/ecsmem${url}${url.includes('?') ? '&' : '?'}projectPath=${encodeURIComponent(projectPath)}`, options);
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    return body;
  };
  useEffect(() => {
    if (!editing) return;
    const previous = document.activeElement as HTMLElement;
    dialog.current?.querySelector<HTMLInputElement>('input')?.focus();
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !busy) setEditing(false);
      if (event.key !== 'Tab') return;
      const nodes = dialog.current?.querySelectorAll<HTMLElement>('button:not(:disabled),input,textarea,select');
      if (!nodes?.length) return;
      const first = nodes[0], last = nodes[nodes.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', handleKey);
    return () => { document.removeEventListener('keydown', handleKey); previous?.focus(); };
  }, [editing, busy]);
  useEffect(() => {
    let cancelled = false;
    setBundle(null); setCollectionId(''); setSelected(''); setSubject(''); setError('');
    Promise.all([api('/collections'), api('/examples')]).then(([rows, ex]) => {
      if (cancelled) return;
      setCollections(rows); setExamples(ex); setCollectionId(rows[0]?.id || '');
    }).catch(e => { if (!cancelled) setError(errorMessage(e)); });
    return () => { cancelled = true; };
  }, [projectPath]);
  useEffect(() => {
    let cancelled = false;
    setEditing(false); setBundle(null); setError(''); setLoading(Boolean(collectionId));
    if (collectionId) Promise.all([api(`/collections/${collectionId}`), api('/collections')]).then(([data, rows]) => {
      if (!cancelled) { setBundle(data); setCollections(rows); setSelected(old => data.states.some((s: RecordRow) => s.id === old) ? old : data.states[0]?.id || ''); }
    }).catch(e => { if (!cancelled) setError(errorMessage(e)); }).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [collectionId, projectPath, refresh]);
  useEffect(() => {
    let cancelled = false; setAudit([]);
    if (selected && bundle?.collection.id === collectionId && bundle.states.some(row => row.id === selected)) api(`/collections/${collectionId}/states/${selected}/audit`)
      .then(rows => { if (!cancelled) setAudit(rows); }).catch(e => { if (!cancelled) setError(errorMessage(e)); });
    return () => { cancelled = true; };
  }, [selected, collectionId, projectPath, refresh, bundle]);
  async function importData(body: unknown, exampleId?: string) {
    setBusy(true); setError('');
    try {
      const result = await api(exampleId ? `/examples/${exampleId}` : '/collections', { method: 'POST', body: JSON.stringify(body) });
      setCollections(await api('/collections')); setCollectionId(result.id); setSubject(''); setRefresh(x => x + 1);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function newChat() {
    setBusy(true); setError('');
    try {
      const result = await api('/chat', { method: 'POST', body: JSON.stringify({ name: `在线对话 ${new Date().toLocaleString()}` }) });
      setCollections(await api('/collections')); setCollectionId(result.id); setSelected(''); setTab('chat');
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function upload(file?: File) {
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) { setError('文件超过20 MB'); return; }
    try {
      const data = JSON.parse(await file.text());
      await importData(data.snapshot ? data : { name: file.name, dataset: 'Imported', source: file.name, snapshot: data });
    } catch (e) { setError(errorMessage(e)); }
    if (fileInput.current) fileInput.current.value = '';
  }
  async function save(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!current) return;
    const form = new FormData(event.currentTarget);
    setBusy(true); setError('');
    try {
      await api(`/collections/${collectionId}/states/${current.id}`, { method: 'PATCH', body: JSON.stringify({
        revision: current.revision, value: form.get('value'), reason: form.get('reason'),
        status: form.get('status'), enabled: form.get('enabled') === 'on',
        condition: { subject: form.get('subject'), attribute: form.get('attribute'), context: form.get('context'), scope: form.get('scope') },
      }) });
      setEditing(false); setRefresh(x => x + 1);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  function exportData() {
    if (!bundle) return;
    const snapshot = { version: 1, sessionId: bundle.collection.session, states: bundle.states.map(row => ({ ...row.state, managerEnabled: row.enabled, managerRevision: row.revision })),
      facts: bundle.states.flatMap(row => row.state.linkedFacts || []) };
    const blob = new Blob([JSON.stringify({ name: bundle.collection.name, dataset: bundle.collection.dataset, source: bundle.collection.source, snapshot }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob); const a = document.createElement('a');
    a.href = url; a.download = 'ecsmem-snapshot.json'; a.click(); URL.revokeObjectURL(url);
  }
  const visible = (bundle?.states || []).filter(({ state: s, enabled }) =>
    (!kind || s.kind === kind) && (!scope || s.condition.scope === scope) &&
    (!status || (status === 'disabled' ? !enabled : enabled && s.status === status)) &&
    (!subject || s.condition.subject === subject) &&
    [s.value, s.condition.subject, s.condition.attribute, s.condition.context || ''].join(' ').toLowerCase().includes(query.toLowerCase()));
  const active = bundle?.states.filter(row => row.enabled && row.state.status === 'active') || [];
  return <div className="ecsmem">
    <header className="em-header">
      <div className="em-brand"><Layers size={23}/><div><h1>ECSMem</h1><span>条件化记忆 · {bundle?.collection.dataset === 'Live' ? '在线对话' : '实验工作副本'}</span></div></div>
      <div className="em-actions">
        <button disabled={busy} onClick={() => void newChat()} title="新建在线对话"><Plus size={15}/><span>新对话</span></button>
        <input type="file" accept=".json,application/json" ref={fileInput} hidden onChange={e => void upload(e.target.files?.[0])}/>
        <button disabled={busy} onClick={() => fileInput.current?.click()}><Upload size={15}/>导入快照</button>
        <button title="导出当前快照" aria-label="导出当前快照" disabled={!bundle} onClick={exportData}><Download size={16}/></button>
        <button title="刷新状态" aria-label="刷新状态" disabled={!collectionId || busy} onClick={() => setRefresh(x => x + 1)}><RefreshCw size={16}/></button>
      </div>
    </header>
    {error && <div role="alert" className="em-error">{error}<button aria-label="关闭错误" onClick={() => setError('')}><X size={15}/></button></div>}
    <div className="em-workspace">
      <aside className="em-sidebar">
        <h2>记忆集合 <span>{collections.length}</span></h2>
        <div className="em-collections">{collections.map(c => <button key={c.id} className={c.id === collectionId ? 'selected' : ''} onClick={() => { setCollectionId(c.id); setSubject(''); setSelected(''); setTab(c.dataset === 'Live' ? 'chat' : 'states'); }}>
          <span className="em-dataset">{c.dataset}</span><strong>{c.name}</strong><small>{c.count} 条状态</small>
        </button>)}</div>
        <h2>实验样例</h2>
        {examples.map(ex => <button className="em-example" key={ex.id} disabled={busy} onClick={() => void importData({}, ex.id)}>
          <span>{ex.dataset}</span><small>{ex.count} 条</small><strong>{ex.name}</strong>
        </button>)}
      </aside>
      <main className="em-main">
        {!bundle ? <div className="em-empty"><Layers size={36}/><h2>{loading ? '正在读取状态…' : '选择记忆集合'}</h2>
          {!loading && <button disabled={busy || !examples.length} onClick={() => void importData({}, examples[0]?.id)}>载入实验样例</button>}</div> : <>
          <div className="em-summary"><div><small>全部状态</small><strong>{bundle.states.length}</strong></div><div><small>当前有效</small><strong>{active.length}</strong></div><div><small>冲突</small><strong>{bundle.states.filter(r => r.enabled && r.state.status === 'conflicted').length}</strong></div><div><small>实体画像</small><strong>{bundle.profiles.length}</strong></div></div>
          <div className="em-tabs"><button className={tab === 'states' ? 'selected' : ''} onClick={() => setTab('states')}><Layers size={16}/>条件记忆</button><button className={tab === 'profiles' ? 'selected' : ''} onClick={() => setTab('profiles')}><UserRound size={16}/>用户与实体画像</button><button className={tab === 'graph' ? 'selected' : ''} onClick={() => setTab('graph')}><Network size={16}/>关系图</button><span title={bundle.collection.source}>{bundle.collection.dataset} · {bundle.collection.session}</span></div>
          {bundle.collection.dataset === 'Live' && <div className="em-tabs"><button className={tab === 'chat' ? 'selected' : ''} onClick={() => setTab('chat')}><MessageSquare size={16}/>在线对话</button></div>}
          {tab === 'chat' && bundle.collection.dataset === 'Live' ? <MemoryChat key={collectionId} id={collectionId} api={api} onChanged={() => setRefresh(x => x + 1)}/> : tab === 'states' ? <>
            <div className="em-filters"><label className="em-search"><Search size={16}/><input aria-label="搜索记忆" placeholder="搜索主体、条件或取值" value={query} onChange={e => setQuery(e.target.value)}/></label>
              <select aria-label="记忆类型" value={kind} onChange={e => setKind(e.target.value)}><option value="">全部类型</option>{Object.entries(kindNames).map(([k,v]) => <option key={k} value={k}>{v}</option>)}</select>
              <select aria-label="作用范围" value={scope} onChange={e => setScope(e.target.value)}><option value="">全部范围</option>{Object.entries(scopeNames).map(([k,v]) => <option key={k} value={k}>{v}</option>)}</select>
              <select aria-label="记忆状态" value={status} onChange={e => setStatus(e.target.value)}><option value="">全部状态</option>{Object.entries(statusNames).map(([k,v]) => <option key={k} value={k}>{v}</option>)}<option value="disabled">已停用</option></select>
              {subject && <button onClick={() => setSubject('')}><X size={14}/>{subject}</button>}
            </div>
            <div className="em-state-layout">
              <section className="em-list" aria-label="条件记忆列表"><div className="em-list-heading">{visible.length} 条记忆</div>
                {visible.length === 0 && <p className="em-muted">没有匹配的记忆</p>}
                {visible.map(row => <button key={row.id} className={`em-state-row ${row.id === selected ? 'selected' : ''}`} onClick={() => { setSelected(row.id); setEditing(false); }}>
                  <div><span className="em-type">{kindNames[row.state.kind]}</span><strong>{row.state.condition.subject}</strong><span className={`em-status ${row.state.status}`}>{row.enabled ? statusNames[row.state.status] : '已停用'}</span></div>
                  <h3>{row.state.condition.attribute}</h3><p>{row.state.value}</p>
                  <footer><span>{scopeNames[row.state.condition.scope]}</span><span>{row.state.condition.context || '上下文未指定'}</span>{row.state.manualCorrection && <Pencil size={12}/>}</footer>
                </button>)}
              </section>
              <aside className="em-detail">{current ? <>
                <div className="em-detail-heading"><h2>记忆详情</h2><button title="修改记忆" aria-label="修改记忆" onClick={() => setEditing(true)}><Pencil size={16}/></button></div>
                <dl><dt>主体</dt><dd>{current.state.condition.subject}</dd><dt>属性</dt><dd>{current.state.condition.attribute}</dd><dt>适用条件</dt><dd>{current.state.condition.context || '未指定'}</dd><dt>作用范围</dt><dd>{scopeNames[current.state.condition.scope]}</dd><dt>当前值</dt><dd className="em-current-value">{current.state.value}</dd><dt>管理版本</dt><dd>r{current.revision}</dd></dl>
                {current.state.manualCorrection && <div className="em-manual"><Pencil size={14}/>人工纠正{bundle.collection.dataset === 'Live' ? '（已锁定）' : ''} · {current.state.manualCorrection.reason}</div>}
                <div className="em-tabs em-detail-tabs">{[['evidence', '证据'], ['timeline', '演化链'], ['history', '状态历史'], ['audit', '操作记录']].map(([key, label]) => <button key={key} className={detailTab === key ? 'selected' : ''} onClick={() => setDetailTab(key)}>{label}</button>)}</div>
                {detailTab === 'evidence' && <JsonEntries items={current.state.linkedFacts?.length ? current.state.linkedFacts : current.state.history || []}/>}
                {detailTab === 'timeline' && <StateTimeline state={current.state} audit={audit}/>}
                {detailTab === 'history' && <JsonEntries items={[...(current.state.transitions || []), ...(current.state.previousValues || []), ...(current.state.exceptions || [])]}/>}
                {detailTab === 'audit' && <div>{audit.length === 0 && <p className="em-muted">暂无人工操作</p>}{audit.map(a => <article className="em-audit" key={a.id}><small>{new Date(a.created).toLocaleString()}</small><p>{a.reason}</p><del>{a.before.state.value}</del><strong>{a.after.state.value}</strong><details><summary>完整修改记录</summary><JsonEntries items={[{ before: a.before, after: a.after }]}/></details></article>)}</div>}
              </> : <p>选择一条记忆</p>}</aside>
            </div>
          </> : tab === 'graph' ? <EntityGraph key={collectionId} rows={bundle.states} onSelect={id => {
            setSelected(id); setTab('states'); setDetailTab('timeline'); setQuery(''); setSubject(''); setKind(''); setScope(''); setStatus('');
          }}/> : <section className="em-profile-view">
            <div className="em-distribution"><h2>有效记忆构成</h2>{Object.entries(kindNames).map(([key,label]) => { const n = active.filter(r => r.state.kind === key).length; return <div className="em-meter" key={key}><span>{label}</span><div><i style={{ width: `${active.length ? n/active.length*100 : 0}%` }} className={`kind-${key}`}/></div><b>{n}</b></div>; })}</div>
            <div className="em-profile-grid">{bundle.profiles.map(p => <article className="em-profile" key={p.entityId}><header><UserRound size={24}/><div><h2>{p.displayName}</h2><small>{p.stateKeys.length} 条有效状态 · {p.evidenceCount} 次证据</small></div></header>
              <dl>{Object.entries(p.fields).map(([key, fields]) => <div key={key}><dt>{key}</dt><dd>{fields.map((f,i) => {
                const row = bundle.states.find(r => r.state.stateKey === f.stateKey);
                return <button key={`${f.stateKey}-${i}`} onClick={() => { setSelected(row?.id || ''); setSubject(row?.state.condition.subject || ''); setTab('states'); setKind('');setScope('');setStatus('');setQuery(''); }}>
                  {f.value}<small className="em-profile-condition">{scopeNames[row?.state.condition.scope || '']} · {row?.state.condition.context || '上下文未指定'}</small>
                </button>;
              })}</dd></div>)}</dl>
            </article>)}</div>
            {!bundle.profiles.length && <p className="em-muted">暂无有效状态可构建画像</p>}
          </section>}
        </>}
      </main>
    </div>
    {editing && current && <div className="em-modal-backdrop" onClick={() => !busy && setEditing(false)}><form ref={dialog} className="em-modal" role="dialog" aria-modal="true" aria-label="修改条件记忆" onSubmit={save} onClick={e => e.stopPropagation()} key={current.id}>
      <header><h2>修改条件记忆</h2><button type="button" aria-label="关闭修改" disabled={busy} onClick={() => setEditing(false)}><X size={18}/></button></header>
      <div className="em-form-grid"><label>主体<input name="subject" required maxLength={200} defaultValue={current.state.condition.subject}/></label><label>属性<input name="attribute" required maxLength={200} defaultValue={current.state.condition.attribute}/></label></div>
      <label>适用条件<input name="context" maxLength={2000} defaultValue={current.state.condition.context || ''}/></label>
      <div className="em-form-grid"><label>作用范围<select name="scope" defaultValue={current.state.condition.scope}>{Object.entries(scopeNames).map(([k,v]) => <option key={k} value={k}>{v}</option>)}</select></label><label>状态<select name="status" defaultValue={current.state.status}>{Object.entries(statusNames).map(([k,v]) => <option key={k} value={k}>{v}</option>)}</select></label></div>
      <label>取值<textarea name="value" required maxLength={20000} rows={3} defaultValue={current.state.value}/></label>
      <label>修改理由<textarea name="reason" required maxLength={2000} rows={2}/></label>
      <label className="em-checkbox"><input type="checkbox" name="enabled" defaultChecked={current.enabled}/>启用此记忆</label>
      {error && <p role="alert" className="em-error">{error}</p>}
      <footer><button type="button" disabled={busy} onClick={() => setEditing(false)}>取消</button><button disabled={busy} className="primary" type="submit"><Check size={16}/>{busy ? '保存中…' : '保存修改'}</button></footer>
    </form></div>}
  </div>;
}
function JsonEntries({ items }: { items: unknown[] }) {
  return <div className="em-evidence">{items.length ? items.map((item, index) => {
    const record = item && typeof item === 'object' ? item as Record<string, unknown> : {};
    const evidence = typeof record.evidence === 'string' ? record.evidence : '';
    return <article className="em-source-record" key={index}>
      <small>{String(record.sourceTurnId || record.factId || `记录 ${index + 1}`)}</small>
      {typeof record.operation === 'string' && <strong>{record.operation}</strong>}
      <p>{evidence || String(record.value || record.toValue || '')}</p>
      <details><summary>结构化记录</summary><pre>{JSON.stringify(item, null, 2)}</pre></details>
    </article>;
  }) : <p className="em-muted">无来源记录</p>}</div>;
}
