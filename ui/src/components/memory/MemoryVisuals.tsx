import { useState } from 'react';
import { ArrowRight, GitBranch, UserRound } from 'lucide-react';
import './visuals.css';

export type VisualState = {
  stateKey: string; value: string; status: string;
  condition: { subject: string; attribute: string; scope: string; context?: string };
  transitions?: unknown[]; exceptions?: unknown[];
};
type Row = { id: string; enabled: boolean; state: VisualState };
type Audit = {
  id: number; created: string; reason: string;
  before: { state: VisualState; enabled?: boolean };
  after: { state: VisualState; enabled?: boolean };
};
const scopes: Record<string, string> = { long_term: '长期', session: '会话', task_local: '任务局部' };
const statuses: Record<string, string> = { active: '有效', conflicted: '冲突', pending: '待定' };
const operations: Record<string, string> = {
  create: '创建', reinforce: '强化', update: '更新', conflict: '冲突',
  exception: '局部例外', pending: '待定', weaken: '弱化', ignore: '忽略',
};
const object = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' ? value as Record<string, unknown> : {};
const string = (value: unknown) => typeof value === 'string' ? value : '';
function time(value: string) {
  return value && Number.isFinite(Date.parse(value)) ? new Date(value).toLocaleString() : value || '时间未记录';
}

export function EntityGraph({ rows, onSelect }: { rows: Row[]; onSelect: (id: string) => void }) {
  const subjects = [...new Set(rows.map(r => r.state.condition.subject))].sort();
  const [chosen, setChosen] = useState('');
  const [attribute, setAttribute] = useState('');
  const [status, setStatus] = useState('');
  const subject = subjects.includes(chosen) ? chosen : subjects[0] || '';
  const subjectRows = rows.filter(r => r.state.condition.subject === subject);
  const attributes = [...new Set(subjectRows.map(r => r.state.condition.attribute))].sort();
  const visible = subjectRows.filter(r => (!attribute || r.state.condition.attribute === attribute) &&
    (!status || (status === 'disabled' ? !r.enabled : r.enabled && r.state.status === status)));
  return <section className="em-graph-view">
    <div className="em-graph-toolbar">
      <label>主体<select aria-label="图谱主体" value={subject} onChange={e => { setChosen(e.target.value); setAttribute(''); }}>
        {subjects.map(s => <option key={s}>{s}</option>)}
      </select></label>
      <label>属性<select aria-label="图谱属性" value={attribute} onChange={e => setAttribute(e.target.value)}>
        <option value="">全部属性</option>{attributes.map(a => <option key={a}>{a}</option>)}
      </select></label>
      <label>状态<select aria-label="图谱状态" value={status} onChange={e => setStatus(e.target.value)}>
        <option value="">全部状态</option>{Object.entries(statuses).map(([k,v]) => <option key={k} value={k}>{v}</option>)}<option value="disabled">已停用</option>
      </select></label>
      <span>{visible.length} 条条件状态</span>
    </div>
    <div className="em-graph-scroll">
      <div className="em-graph" aria-label="实体条件关系图">
        <div className="em-graph-root"><UserRound size={22}/><strong>{subject || '无主体'}</strong></div>
        <div className="em-graph-branches">
          {attributes.filter(a => visible.some(r => r.state.condition.attribute === a)).map(a => {
            const group = visible.filter(r => r.state.condition.attribute === a);
            return <div className="em-graph-branch" key={a}>
              <div className="em-graph-attribute"><GitBranch size={16}/><strong>{a}</strong><small>{group.length}</small></div>
              <div className="em-graph-leaves">{group.map(row => <div className="em-graph-path" key={row.id}>
                <button className="em-graph-condition" onClick={() => onSelect(row.id)} title="打开对应记忆">
                  <small>{scopes[row.state.condition.scope] || row.state.condition.scope}</small>
                  <span>{row.state.condition.context || '上下文未指定'}</span>
                </button>
                <ArrowRight size={16} className="em-graph-arrow" aria-hidden="true"/>
                <button className={`em-graph-value ${row.enabled ? row.state.status : 'disabled'}`} onClick={() => onSelect(row.id)}>
                  <small>{row.enabled ? statuses[row.state.status] || row.state.status : '已停用'}</small>
                  <span>{row.state.value}</span>
                </button>
              </div>)}</div>
            </div>;
          })}
          {!visible.length && <p className="em-muted">没有匹配的状态</p>}
        </div>
      </div>
    </div>
  </section>;
}

export function StateTimeline({ state, audit }: { state: VisualState; audit: Audit[] }) {
  const transitions = (state.transitions || []).map(object);
  return <div className="em-evolution">
    <h3>系统维护记录 <span>{transitions.length}</span></h3>
    {!transitions.length && <p className="em-muted">此快照未保存状态转移日志</p>}
    <ol className="em-timeline">{transitions.map((entry, index) => {
      const op = string(entry.operation);
      return <li key={index} className={op === 'exception' ? 'em-timeline-exception' : ''}>
        <i className={`em-event-dot op-${op}`} aria-hidden="true"/>
        <details open={transitions.length <= 3}>
          <summary><strong>{operations[op] || op || '未标注操作'}</strong><time>{time(string(entry.createdAt))}</time></summary>
          {string(entry.fromValue) && <div className="em-before">{string(entry.fromValue)}</div>}
          <div className="em-after">{string(entry.toValue) || '未记录目标值'}</div>
          {op === 'exception' && <span className="em-exception-label">例外分支</span>}
          {string(entry.reason) && <p>{string(entry.reason)}</p>}
          {string(entry.evidence) && <blockquote>{string(entry.evidence)}</blockquote>}
          {string(entry.sourceTurnId) && <small>来源：{string(entry.sourceTurnId)}</small>}
        </details>
      </li>;
    })}</ol>
    {(state.exceptions || []).length > 0 && <details className="em-exception-records"><summary>已存例外 · {state.exceptions!.length}</summary>
      {state.exceptions!.map((entry, i) => <pre key={i}>{JSON.stringify(entry, null, 2)}</pre>)}
    </details>}
    <h3>人工管理记录 <span>{audit.length}</span></h3>
    {!audit.length && <p className="em-muted">暂无人工修改</p>}
    <ol className="em-timeline em-human-timeline">{[...audit].sort((a,b) => a.id - b.id).map(entry => <li key={entry.id}>
      <i className="em-event-dot op-manual" aria-hidden="true"/>
      <details><summary><strong>人工修改</strong><time>{time(entry.created)}</time></summary>
        <div className="em-before">{entry.before.state.value}</div><div className="em-after">{entry.after.state.value}</div>
        <p>{statuses[entry.before.state.status] || entry.before.state.status} → {statuses[entry.after.state.status] || entry.after.state.status}</p>
        <p>{entry.reason}</p>
        <pre>{JSON.stringify({ before: { condition: entry.before.state.condition, enabled: entry.before.enabled },
          after: { condition: entry.after.state.condition, enabled: entry.after.enabled } }, null, 2)}</pre>
      </details>
    </li>)}</ol>
    <div className="em-timeline-current"><small>当前存储值 · {statuses[state.status] || state.status}</small><strong>{state.value}</strong></div>
  </div>;
}
