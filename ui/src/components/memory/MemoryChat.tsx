import { useEffect, useRef, useState } from 'react';
import { Send, RefreshCw, Bot, UserRound } from 'lucide-react';
import './chat.css';

type Turn = { request: string; user_text: string; answer?: string; status: string; trace: {
  error?: string; factsWritten?: number; protectedStates?: number; plan?: { operation: string };
  context?: string; retrieved?: { key: string; value: string }[]; answerMs?: number; extractMs?: number;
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
  const request = useRef<{ request: string; text: string }>();
  const running = busy || turns.some(t => t.status === 'running');
  useEffect(() => {
    let cancelled = false;
    Promise.all([api('/chat/config'), api(`/chat/${id}/turns`)]).then(([c,t]) => {
      if (!cancelled) { setConfig(c); setTurns(t); }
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
  return <section className="em-chat">
    <div className="em-chat-model"><Bot size={16}/><span>回答：{config?.answerModel || '未配置'}<br/>抽取：{config?.extractorModel || '未配置'}</span><small>{config?.endpoint}<br/>{config?.extractorEndpoint !== config?.endpoint ? config?.extractorEndpoint : ''}</small></div>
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
          <small>回答 {((t.trace.answerMs || 0)/1000).toFixed(1)}s · 抽取 {((t.trace.extractMs || 0)/1000).toFixed(1)}s</small>
          <pre>{t.trace.context || '本轮未注入记忆'}</pre>
        </details>}
      </article>)}
    </div>
    <form className="em-chat-compose" onSubmit={e => { e.preventDefault(); if (text.trim() && !running) void send(); }}>
      <textarea aria-label="对话消息" placeholder="输入消息" value={text} onChange={e => setText(e.target.value)} maxLength={6000} rows={3} disabled={running || loading}/>
      <button title="发送消息" aria-label="发送消息" disabled={!text.trim() || running || !config?.ready || loading}><Send size={18}/></button>
    </form>
  </section>;
}
