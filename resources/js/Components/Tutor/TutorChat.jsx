import Markdown from '@/Components/Content/Markdown';
import { send } from '@/Components/Content/api';
import { useEffect, useRef, useState } from 'react';

// Conversation with the AI tutor. `actions` are one-tap prompts; `extra()` adds page context
// (the learner's code, the last run result or the selected text) to each request.
export default function TutorChat({ endpoint, actions, extra = () => ({}), intro, placeholder = 'Ask anything about this…', compact = false }) {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState(null);
    const [remaining, setRemaining] = useState(null);
    const scroller = useRef(null);

    useEffect(() => {
        scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: 'smooth' });
    }, [messages, busy]);

    const ask = async (mode, label, message = null) => {
        if (busy) return;
        const ctx = extra(mode);
        const history = messages.map(({ role, content }) => ({ role, content }));
        setMessages((m) => [...m, { role: 'user', content: label }]);
        setBusy(true);
        setError(null);
        try {
            const res = await send(endpoint, 'POST', { mode, message, history, ...ctx });
            setMessages((m) => [...m, { role: 'assistant', content: res.reply, offline: res.offline }]);
            setRemaining(res.remaining ?? null);
        } catch (e) {
            setError(e.status === 429 ? e.message || 'Too many questions in a short time. Wait a minute and try again.' : e.message);
            setMessages((m) => m.slice(0, -1));
        } finally {
            setBusy(false);
        }
    };

    const submit = (e) => {
        e.preventDefault();
        const text = input.trim();
        if (!text) return;
        setInput('');
        ask('ask', text, text);
    };

    return (
        <div className="flex h-full min-h-0 flex-col">
            <div ref={scroller} className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
                {messages.length === 0 && (
                    <div className="rounded-xl bg-gradient-to-br from-indigo-50 to-violet-50 p-4 text-sm text-gray-700 dark:from-indigo-500/10 dark:to-violet-500/10">
                        <div className="flex items-center gap-2 font-semibold text-gray-900">
                            <span className="flex h-7 w-7 items-center justify-center rounded-full bg-indigo-600 text-xs text-white">AI</span>
                            Your tutor
                        </div>
                        <p className="mt-2">{intro}</p>
                    </div>
                )}
                {messages.map((m, i) => (
                    <div key={i} className={m.role === 'user' ? 'flex justify-end' : ''}>
                        {m.role === 'user' ? (
                            <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-indigo-600 px-3.5 py-2 text-sm text-white">{m.content}</div>
                        ) : (
                            <div className="flex gap-2">
                                <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-[10px] font-bold text-white">AI</span>
                                <div className="min-w-0 flex-1">
                                    <Markdown className="prose-sm">{m.content}</Markdown>
                                    {m.offline && <div className="mt-1 text-[11px] text-gray-400">Offline answer from the content</div>}
                                </div>
                            </div>
                        )}
                    </div>
                ))}
                {busy && (
                    <div className="flex items-center gap-2 text-sm text-gray-500">
                        <span className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-600 text-[10px] font-bold text-white">AI</span>
                        <span className="flex gap-1">
                            {[0, 1, 2].map((d) => <span key={d} className="h-1.5 w-1.5 animate-bounce rounded-full bg-indigo-400" style={{ animationDelay: `${d * 120}ms` }} />)}
                        </span>
                    </div>
                )}
                {error && <div className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</div>}
            </div>

            <div className="shrink-0 border-t border-gray-100 p-3">
                <div className={`mb-2 flex gap-1.5 ${compact ? 'flex-wrap' : 'overflow-x-auto pb-1'}`}>
                    {actions.map((a) => (
                        <button
                            key={a.mode}
                            type="button"
                            disabled={busy || (a.enabled && !a.enabled())}
                            onClick={() => ask(a.mode, a.label)}
                            className="shrink-0 rounded-full border border-indigo-200 px-3 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-50 disabled:opacity-40"
                        >
                            {a.label}
                        </button>
                    ))}
                </div>
                <form onSubmit={submit} className="flex items-end gap-2">
                    <textarea
                        rows={1}
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) submit(e); }}
                        placeholder={placeholder}
                        className="max-h-32 min-h-[38px] flex-1 resize-none rounded-lg border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                    />
                    <button disabled={busy || !input.trim()} className="rounded-lg bg-indigo-600 px-3 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Ask</button>
                </form>
                {remaining !== null && <div className="mt-1 text-right text-[11px] text-gray-400">{remaining} questions left today</div>}
            </div>
        </div>
    );
}
