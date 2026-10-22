import { useEffect, useRef, useState } from 'react';
import { Send, RefreshCw, Bot, UserRound } from 'lucide-react';
import './chat.css';

type Turn = { request: string; user_text: string; answer?: string; status: string; trace: {
  error?: string; factsWritten?: number; protectedStates?: number; plan?: { operation: string };
  context?: string; retrieved?: { key: string; value: string; origins?: { collection: string; name?: string; shared: boolean }[] }[];
  sharedConflicts?: { key: string; candidates: { value: string; origin: { name?: string; collection: string } }[] }[];
  answerMs?: number; extractMs?: number;
} };
type Config = { ready: boolean; error?: string; answerModel?: string; extractorModel?: string; endpoint?: string; extractorEndpoint?: string };
export default function MemoryChat({ id, api, onChanged }: {
  id: string; api: (url: string, options?: RequestInit) => Promise<any>; onChanged: () => void;
}) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [config, setConfig] = useState<Config>();
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [sharing, setSharing] = useState(false);
  const [savingSharing, setSavingSharing] = useState(false);
  const request = useRef<{ request: string; text: string }>();
  const running = busy || turns.some(t => t.status === 'running');
  useEffect(() => {
    let cancelled = false;
    Promise.all([api('/chat/config'), api(`/chat/${id}/turns`), api(`/chat/${id}/sharing`)]).then(([c,t,s]) => {
      if (!cancelled) { setConfig(c); setTurns(t); setSharing(s.enabled); }
    }).catch(e => { if (!cancelled) setError(String(e.message)); }).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [id]);
  useEffect(() => {
    if (!running) return;
    let cancelled = false;
    const timer = setInterval(() => {
      api(`/chat/${id}/turns`).then(t => { if (!cancelled) { setTurns(t); if (!busy && !t.some((row: Turn) => row.status === 'running')) onChanged(); } }).catch(() => {});
    }, 3000);
    return () => { cancelled = true; clearInterval(timer); };
  }, [running, busy, id]);
  async function send(retry?: string) {
    setBusy(true); setError('');
    try {
      if (!retry && (!request.current || request.current.text !== text)) request.current = { request: crypto.randomUUID(), text };
      await api(`/chat/${id}/${retry ? 'retry' : 'turns'}`, { method: 'POST', body: JSON.stringify(retry ? { request: retry } : request.current) });
      request.current = undefined;
      if (!retry) setText('');
      setTurns(await api(`/chat/${id}/turns`));
      onChanged();
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  async function changeSharing(enabled: boolean) {
    setSavingSharing(true); setError('');
    try { const result = await api(`/chat/${id}/sharing`, { method: 'PATCH', body: JSON.stringify({ enabled }) }); setSharing(result.enabled); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setSavingSharing(false); }
  }
  return <section className="em-chat">
    <div className="em-chat-model"><Bot size={16}/><span>回答：{config?.answerModel || '未配置'}<br/>抽取：{config?.extractorModel || '未配置'}</span><small>{config?.endpoint}<br/>{config?.extractorEndpoint !== config?.endpoint ? config?.extractorEndpoint : ''}</small></div>
    <label className="em-chat-sharing"><input type="checkbox" checked={sharing} disabled={running || loading || savingSharing} onChange={e => void changeSharing(e.target.checked)}/>跨对话共享长期记忆（同用户、同项目）</label>
    {!config?.ready && !loading && <p role="alert" className="em-error">{config?.error || '模型不可用'}</p>}
    {error && <p role="alert" className="em-error">{error}</p>}
    <div className="em-chat-messages" aria-live="polite">
      {!turns.length && <p className="em-muted">{loading ? '正在读取对话…' : '暂无消息'}</p>}
      {turns.map(t => <article className="em-chat-turn" key={t.request}>
        <div className="em-chat-message user"><UserRound size={17}/><p>{t.user_text}</p></div>
        {t.answer && <div className="em-chat-message assistant"><Bot size={17}/><p>{t.answer}</p></div>}
        <div className="em-chat-turn-meta">
          {t.status === 'running' ? (t.answer ? '正在抽取并写入记忆…' : '正在检索并生成回答…') : t.status === 'complete' ? `已写入 ${t.trace.factsWritten ?? 0} 条事实` : t.trace.error || '上次处理未完成'}
          {!!t.trace.protectedStates && <span> · {t.trace.protectedStates} 条人工状态受保护</span>}
          {t.status === 'extraction_failed' && <button disabled={running} onClick={() => void send(t.request)}><RefreshCw size={13}/>重试记忆写入</button>}
        </div>
        {t.trace.plan && <details className="em-chat-trace"><summary>读取记录 · {t.trace.plan.operation} · {t.trace.retrieved?.length || 0} 条记忆</summary>
          {(t.trace.retrieved || []).filter(r => r.origins?.some(o => o.shared)).map(r => <p key={r.key}>共享来源：{r.origins?.filter(o => o.shared).map(o => o.name || o.collection).join('、')} · {r.value}</p>)}
          {!!t.trace.sharedConflicts?.length && <details><summary>跨对话分歧 · {t.trace.sharedConflicts.length} 项（未作为确定值注入）</summary><pre>{JSON.stringify(t.trace.sharedConflicts, null, 2)}</pre></details>}
          <small>回答 {((t.trace.answerMs || 0)/1000).toFixed(1)}s · 抽取 {((t.trace.extractMs || 0)/1000).toFixed(1)}s</small>
          <pre>{t.trace.context || '本轮未注入记忆'}</pre>
        </details>}
      </article>)}
    </div>
    <form className="em-chat-compose" onSubmit={e => { e.preventDefault(); if (text.trim() && !running) void send(); }}>
      <textarea aria-label="对话消息" placeholder="输入消息" value={text} onChange={e => setText(e.target.value)} maxLength={6000} rows={3} disabled={running || loading}/>
      <button title="发送消息" aria-label="发送消息" disabled={!text.trim() || running || !config?.ready || loading || savingSharing}><Send size={18}/></button>
    </form>
  </section>;
}
