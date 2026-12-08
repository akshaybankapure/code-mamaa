import { useEffect, useRef, useState } from 'react';
import { send } from './api';
import { BLOCK_TYPES, CALLOUTS, videoEmbed } from './blocks';

const input = 'w-full rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500';
const label = 'mb-1 block text-xs font-medium text-gray-500';

// Textarea that grows with its content.
function AutoText({ value, onChange, minRows = 3, className = '', textRef, ...rest }) {
    const own = useRef(null);
    const ref = textRef ?? own;
    useEffect(() => {
        const el = ref.current;
        if (!el) return;
        el.style.height = 'auto';
        el.style.height = `${el.scrollHeight + 2}px`;
    }, [value, ref]);
    return (
        <textarea
            ref={ref}
            rows={minRows}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            className={`${input} resize-none ${className}`}
            {...rest}
        />
    );
}

// Markdown field with a small formatting toolbar.
function MarkdownField({ value, onChange, minRows = 4, placeholder }) {
    const ref = useRef(null);
    const apply = (before, after = '', fallback = '') => {
        const el = ref.current;
        const start = el.selectionStart;
        const end = el.selectionEnd;
        const picked = value.slice(start, end) || fallback;
        const next = value.slice(0, start) + before + picked + after + value.slice(end);
        onChange(next);
        requestAnimationFrame(() => {
            el.focus();
            el.setSelectionRange(start + before.length, start + before.length + picked.length);
        });
    };
    const linePrefix = (prefix) => {
        const el = ref.current;
        const start = value.lastIndexOf('\n', el.selectionStart - 1) + 1;
        const end = el.selectionEnd;
        const lines = value.slice(start, end).split('\n').map((l, i) => (prefix === '1. ' ? `${i + 1}. ` : prefix) + l);
        onChange(value.slice(0, start) + lines.join('\n') + value.slice(end));
    };
    const tools = [
        { t: 'B', title: 'Bold', cls: 'font-bold', run: () => apply('**', '**', 'bold') },
        { t: 'I', title: 'Italic', cls: 'italic', run: () => apply('_', '_', 'italic') },
        { t: '`c`', title: 'Inline code', cls: 'font-mono', run: () => apply('`', '`', 'code') },
        { t: '∑', title: 'Inline maths', run: () => apply('$', '$', 'x^2') },
        { t: 'Link', title: 'Link', run: () => apply('[', '](https://)', 'text') },
        { t: '• List', title: 'Bulleted list', run: () => linePrefix('- ') },
        { t: '1. List', title: 'Numbered list', run: () => linePrefix('1. ') },
        { t: 'Table', title: 'Table', run: () => apply('\n| Column | Column |\n| --- | --- |\n| ', ' | |\n', 'cell') },
    ];
    return (
        <div>
            <div className="mb-1 flex flex-wrap gap-1">
                {tools.map((x) => (
                    <button
                        key={x.title}
                        type="button"
                        title={x.title}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={x.run}
                        className={`rounded border border-gray-200 px-2 py-0.5 text-xs text-gray-600 hover:bg-gray-100 hover:text-gray-900 ${x.cls ?? ''}`}
                    >
                        {x.t}
                    </button>
                ))}
            </div>
            <AutoText textRef={ref} value={value} onChange={onChange} minRows={minRows} placeholder={placeholder} className="font-mono text-[13px] leading-6" />
        </div>
    );
}

function CodeField({ value, onChange }) {
    const onKeyDown = (e) => {
        if (e.key !== 'Tab') return;
        e.preventDefault();
        const el = e.target;
        const s = el.selectionStart;
        onChange(value.slice(0, s) + '    ' + value.slice(el.selectionEnd));
        requestAnimationFrame(() => el.setSelectionRange(s + 4, s + 4));
    };
    return (
        <AutoText
            value={value}
            onChange={onChange}
            onKeyDown={onKeyDown}
            minRows={6}
            spellCheck={false}
            placeholder="# code"
            className="!border-gray-700 !bg-[#0d1117] font-mono text-[13px] leading-6 !text-slate-100"
        />
    );
}

function ImageField({ block, update }) {
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState(null);
    const upload = async (file) => {
        if (!file) return;
        setBusy(true);
        setError(null);
        try {
            const form = new FormData();
            form.append('image', file);
            const res = await send(route('admin.content.uploads'), 'POST', form);
            update({ url: res.url, alt: block.alt || file.name.replace(/\.[^.]+$/, '').replace(/[-_]+/g, ' ') });
        } catch (e) {
            setError(e.message);
        } finally {
            setBusy(false);
        }
    };
    return (
        <div className="space-y-3">
            <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => { e.preventDefault(); upload(e.dataTransfer.files?.[0]); }}
                className="flex items-center gap-4 rounded-lg border-2 border-dashed border-gray-200 p-3"
            >
                {block.url ? <img src={block.url} alt="" className="h-16 w-24 rounded object-cover" /> : <div className="flex h-16 w-24 items-center justify-center rounded bg-gray-50 text-2xl text-gray-300">▣</div>}
                <div className="text-sm text-gray-600">
                    <label className="cursor-pointer font-medium text-indigo-600 hover:underline">
                        {busy ? 'Uploading…' : block.url ? 'Replace image' : 'Upload an image'}
                        <input type="file" accept="image/png,image/jpeg,image/gif,image/webp" className="hidden" onChange={(e) => upload(e.target.files?.[0])} />
                    </label>
                    <span className="text-gray-400"> or drop it here · PNG, JPG, GIF, WebP up to 4 MB</span>
                    {error && <div className="mt-1 text-xs text-rose-600">{error}</div>}
                </div>
            </div>
            <div>
                <span className={label}>…or an https:// link</span>
                <input value={block.url} onChange={(e) => update({ url: e.target.value })} className={input} placeholder="https://" />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
                <div>
                    <span className={label}>Alt text (for screen readers)</span>
                    <input value={block.alt} onChange={(e) => update({ alt: e.target.value })} className={input} />
                </div>
                <div>
                    <span className={label}>Caption</span>
                    <input value={block.caption} onChange={(e) => update({ caption: e.target.value })} className={input} />
                </div>
            </div>
        </div>
    );
}

function QuizField({ block, update }) {
    const options = block.options ?? [];
    const setOption = (i, v) => update({ options: options.map((o, j) => (j === i ? v : o)) });
    const remove = (i) => update({ options: options.filter((_, j) => j !== i), answer: block.answer === i ? 0 : block.answer > i ? block.answer - 1 : block.answer });
    return (
        <div className="space-y-3">
            <div>
                <span className={label}>Question</span>
                <AutoText value={block.prompt} onChange={(v) => update({ prompt: v })} minRows={2} placeholder="Which of these…" />
            </div>
            <div>
                <span className={label}>Options · select the correct one</span>
                <div className="space-y-2">
                    {options.map((o, i) => (
                        <div key={i} className="flex items-center gap-2">
                            <input type="radio" checked={block.answer === i} onChange={() => update({ answer: i })} className="text-emerald-600 focus:ring-emerald-500" title="Correct answer" />
                            <span className="w-5 text-center text-xs font-semibold text-gray-400">{String.fromCharCode(65 + i)}</span>
                            <input value={o} onChange={(e) => setOption(i, e.target.value)} className={`${input} ${block.answer === i ? '!border-emerald-400' : ''}`} />
                            {options.length > 2 && (
                                <button type="button" onClick={() => remove(i)} className="text-gray-400 hover:text-rose-600" title="Remove option">✕</button>
                            )}
                        </div>
                    ))}
                </div>
                {options.length < 6 && (
                    <button type="button" onClick={() => update({ options: [...options, ''] })} className="mt-2 text-xs font-medium text-indigo-600 hover:underline">+ Add option</button>
                )}
            </div>
            <div>
                <span className={label}>Explanation (shown after answering)</span>
                <AutoText value={block.explanation} onChange={(v) => update({ explanation: v })} minRows={2} />
            </div>
        </div>
    );
}

function Fields({ block, update, languages }) {
    switch (block.type) {
        case 'heading':
            return (
                <div className="flex gap-2">
                    <select value={block.level} onChange={(e) => update({ level: Number(e.target.value) })} className={`${input} !w-28`}>
                        <option value={2}>Section</option>
                        <option value={3}>Subsection</option>
                    </select>
                    <input value={block.text} onChange={(e) => update({ text: e.target.value })} placeholder="Section title" className={`${input} text-base font-semibold`} />
                </div>
            );
        case 'markdown':
            return <MarkdownField value={block.text} onChange={(v) => update({ text: v })} placeholder="Write with Markdown: **bold**, - lists, `code`, $\\sigma(x)$, tables…" />;
        case 'callout':
            return (
                <div className="space-y-3">
                    <div className="flex flex-wrap gap-1">
                        {Object.entries(CALLOUTS).map(([k, c]) => (
                            <button
                                key={k}
                                type="button"
                                onClick={() => update({ variant: k })}
                                className={`rounded-full border px-3 py-1 text-xs font-medium ${block.variant === k ? c.cls : 'border-gray-200 text-gray-600 hover:bg-gray-50'}`}
                            >
                                {c.icon} {c.label}
                            </button>
                        ))}
                    </div>
                    <input value={block.title} onChange={(e) => update({ title: e.target.value })} placeholder={`Title (default: ${CALLOUTS[block.variant]?.label})`} className={input} />
                    <MarkdownField value={block.text} onChange={(v) => update({ text: v })} minRows={2} />
                </div>
            );
        case 'code':
            return (
                <div className="space-y-2">
                    <div className="flex gap-2">
                        <select value={block.language} onChange={(e) => update({ language: e.target.value })} className={`${input} !w-40`}>
                            {languages.map((l) => <option key={l} value={l}>{l}</option>)}
                        </select>
                        <input value={block.caption} onChange={(e) => update({ caption: e.target.value })} placeholder="File name or caption (optional)" className={input} />
                    </div>
                    <CodeField value={block.code} onChange={(v) => update({ code: v })} />
                </div>
            );
        case 'math':
            return (
                <div className="space-y-2">
                    <AutoText value={block.tex} onChange={(v) => update({ tex: v })} minRows={2} spellCheck={false} placeholder="\\mathcal{L} = -\\sum_i y_i \\log \\hat{y}_i" className="font-mono text-[13px]" />
                    <input value={block.caption} onChange={(e) => update({ caption: e.target.value })} placeholder="Caption (optional)" className={input} />
                </div>
            );
        case 'image':
            return <ImageField block={block} update={update} />;
        case 'video':
            return (
                <div className="space-y-2">
                    <input value={block.url} onChange={(e) => update({ url: e.target.value })} placeholder="https://www.youtube.com/watch?v=…" className={input} />
                    {block.url && !videoEmbed(block.url) && <div className="text-xs text-rose-600">Use a YouTube, Vimeo or Loom https:// link.</div>}
                    <input value={block.caption} onChange={(e) => update({ caption: e.target.value })} placeholder="Caption (optional)" className={input} />
                </div>
            );
        case 'example':
            return (
                <div className="space-y-3">
                    <input value={block.title} onChange={(e) => update({ title: e.target.value })} placeholder="Title (optional)" className={input} />
                    <div>
                        <span className={label}>Problem</span>
                        <MarkdownField value={block.problem} onChange={(v) => update({ problem: v })} minRows={3} />
                    </div>
                    <div>
                        <span className={label}>Solution (hidden until the learner reveals it)</span>
                        <MarkdownField value={block.solution} onChange={(v) => update({ solution: v })} minRows={4} />
                    </div>
                </div>
            );
        case 'quiz':
            return <QuizField block={block} update={update} />;
        case 'divider':
            return <hr className="my-2 border-gray-200" />;
        default:
            return null;
    }
}

export function BlockPalette({ onPick, compact = false }) {
    return (
        <div className={`grid gap-2 ${compact ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-3 xl:grid-cols-5'}`}>
            {BLOCK_TYPES.map((t) => (
                <button
                    key={t.type}
                    type="button"
                    onClick={() => onPick(t.type)}
                    title={t.hint}
                    className="group flex items-center gap-2 rounded-lg border border-gray-200 bg-white px-3 py-2 text-left text-sm text-gray-700 hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
                >
                    <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-gray-100 font-mono text-xs font-semibold text-gray-500 group-hover:bg-white group-hover:text-indigo-600">{t.icon}</span>
                    <span className="font-medium">{t.label}</span>
                </button>
            ))}
        </div>
    );
}

export function Inserter({ onPick }) {
    const [open, setOpen] = useState(false);
    return (
        <div className="group relative flex h-6 items-center justify-center">
            <div className="absolute inset-x-0 top-1/2 h-px bg-transparent group-hover:bg-indigo-200" />
            <button
                type="button"
                onClick={() => setOpen(!open)}
                className={`relative z-10 flex h-6 w-6 items-center justify-center rounded-full border text-sm leading-none transition ${open ? 'border-indigo-400 bg-indigo-600 text-white' : 'border-gray-200 bg-white text-gray-400 opacity-0 hover:text-indigo-600 group-hover:opacity-100 focus:opacity-100'}`}
                title="Insert a block here"
            >
                +
            </button>
            {open && (
                <div className="absolute top-7 z-20 w-[22rem] rounded-xl border border-gray-200 bg-white p-3 shadow-lg">
                    <BlockPalette compact onPick={(t) => { setOpen(false); onPick(t); }} />
                </div>
            )}
        </div>
    );
}

export default function BlockEditor({ block, index, count, languages, onChange, onMove, onDuplicate, onRemove, onFocus, active, dragProps }) {
    const meta = BLOCK_TYPES.find((t) => t.type === block.type);
    const update = (patch) => onChange({ ...block, ...patch });
    const iconBtn = 'rounded p-1 text-gray-400 hover:bg-gray-100 hover:text-gray-700 disabled:opacity-30 disabled:hover:bg-transparent';
    return (
        <div
            onFocusCapture={onFocus}
            onClick={onFocus}
            className={`rounded-xl border bg-white shadow-sm transition ${active ? 'border-indigo-300 ring-2 ring-indigo-100' : 'border-gray-200'}`}
        >
            <div className="flex items-center gap-2 border-b border-gray-100 px-3 py-1.5">
                <span {...dragProps} className="cursor-grab select-none px-1 text-gray-300 hover:text-gray-500 active:cursor-grabbing" title="Drag to reorder">⠿</span>
                <span className="flex h-5 min-w-[1.25rem] items-center justify-center rounded bg-gray-100 px-1 font-mono text-[10px] font-semibold text-gray-500">{meta?.icon}</span>
                <span className="text-xs font-semibold uppercase tracking-wide text-gray-500">{meta?.label}</span>
                <span className="ml-auto flex items-center gap-0.5 text-sm">
                    <button type="button" className={iconBtn} disabled={index === 0} onClick={() => onMove(-1)} title="Move up">↑</button>
                    <button type="button" className={iconBtn} disabled={index === count - 1} onClick={() => onMove(1)} title="Move down">↓</button>
                    <button type="button" className={iconBtn} onClick={onDuplicate} title="Duplicate">⧉</button>
                    <button type="button" className={`${iconBtn} hover:!text-rose-600`} onClick={onRemove} title="Delete block">✕</button>
                </span>
            </div>
            <div className="p-3">
                <Fields block={block} update={update} languages={languages} />
            </div>
        </div>
    );
}
