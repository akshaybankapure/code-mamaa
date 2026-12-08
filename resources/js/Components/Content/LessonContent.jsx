import 'highlight.js/styles/github-dark.css';
import { McqOptions } from '@/Components/Learning/ui';
import katex from 'katex';
import { useMemo, useState } from 'react';
import { CALLOUTS, slugify, videoEmbed } from './blocks';
import Markdown from './Markdown';
import { highlight } from './highlight';

// Titles are plain text; drop Markdown emphasis a writer (or a model) wrapped them in.
function plainTitle(title) {
    return (title ?? '').replace(/(\*\*|__|`)/g, '').replace(/^\s*[*_]+|[*_]+\s*$/g, '').trim();
}

// Renders a lesson's blocks. Used by the learner lesson page and the studio's live preview,
// so what admins see is exactly what learners get.
export default function LessonContent({ blocks, onQuizAnswered }) {
    const anchors = useMemo(() => {
        const used = new Set();
        const map = {};
        blocks.forEach((b) => {
            if (b.type === 'heading' && (b.text || '').trim()) map[b.id] = slugify(b.text, used);
        });
        return map;
    }, [blocks]);

    return (
        <div className="space-y-6">
            {blocks.map((b) => (
                <div key={b.id} data-block={b.id}>
                    <Block block={b} anchor={anchors[b.id]} onQuizAnswered={onQuizAnswered} />
                </div>
            ))}
        </div>
    );
}

function Block({ block: b, anchor, onQuizAnswered }) {
    switch (b.type) {
        case 'heading':
            if (!(b.text || '').trim()) return null;
            return b.level === 3 ? (
                <h3 id={anchor} className="scroll-mt-24 pt-2 text-lg font-semibold text-gray-900">{b.text}</h3>
            ) : (
                <h2 id={anchor} className="scroll-mt-24 border-t border-gray-100 pt-6 text-2xl font-bold tracking-tight text-gray-900 first:border-0 first:pt-0">{b.text}</h2>
            );
        case 'markdown':
            return <Markdown>{b.text}</Markdown>;
        case 'callout': {
            const c = CALLOUTS[b.variant] ?? CALLOUTS.note;
            return (
                <aside className={`rounded-xl border-l-4 px-5 py-4 ${c.cls}`}>
                    <div className="flex items-center gap-2 text-sm font-semibold">
                        <span aria-hidden className="text-base">{c.icon}</span>
                        {plainTitle(b.title) || c.label}
                    </div>
                    {b.text && <Markdown className="prose-sm mt-1.5 text-current prose-p:my-1.5 prose-strong:text-current prose-li:my-0.5 [&_*]:text-inherit">{b.text}</Markdown>}
                </aside>
            );
        }
        case 'code':
            return <CodeBlock code={b.code} language={b.language} caption={b.caption} />;
        case 'math':
            return <MathBlock tex={b.tex} caption={b.caption} />;
        case 'image':
            if (!b.url) return <Placeholder>Image: add an upload or a link</Placeholder>;
            return (
                <figure>
                    <img src={b.url} alt={b.alt || ''} loading="lazy" className="mx-auto max-h-[520px] rounded-lg border border-gray-200 bg-white object-contain" />
                    {b.caption && <figcaption className="mt-2 text-center text-sm text-gray-500">{b.caption}</figcaption>}
                </figure>
            );
        case 'video': {
            const src = videoEmbed(b.url);
            if (!src) return <Placeholder>Video: paste a YouTube, Vimeo or Loom link</Placeholder>;
            return (
                <figure>
                    <div className="aspect-video overflow-hidden rounded-xl border border-gray-200 bg-black shadow-sm">
                        <iframe
                            src={src}
                            title={b.caption || 'Lesson video'}
                            className="h-full w-full"
                            loading="lazy"
                            allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen"
                            allowFullScreen
                            referrerPolicy="strict-origin-when-cross-origin"
                        />
                    </div>
                    {b.caption && <figcaption className="mt-2 text-center text-sm text-gray-500">{b.caption}</figcaption>}
                </figure>
            );
        }
        case 'example':
            return <Example block={b} />;
        case 'quiz':
            return <Quiz block={b} onAnswered={onQuizAnswered} />;
        case 'divider':
            return <hr className="border-gray-200" />;
        default:
            return null;
    }
}

function Placeholder({ children }) {
    return <div className="rounded-lg border-2 border-dashed border-gray-200 px-4 py-8 text-center text-sm text-gray-400">{children}</div>;
}

export function CodeBlock({ code, language, caption }) {
    const [copied, setCopied] = useState(false);
    const html = useMemo(() => highlight(code || '', language), [code, language]);
    return (
        <figure className="overflow-hidden rounded-xl border border-gray-800 bg-[#0d1117] shadow-sm">
            <div className="flex items-center justify-between border-b border-white/10 px-4 py-2 text-xs text-slate-400">
                <span className="font-mono">{caption || language}</span>
                <button
                    type="button"
                    onClick={() => navigator.clipboard?.writeText(code || '').then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}
                    className="rounded px-2 py-0.5 font-medium text-slate-300 hover:bg-white/10 hover:text-white"
                >
                    {copied ? 'Copied' : 'Copy'}
                </button>
            </div>
            {/* highlight() escapes the source; the only markup it adds is its own span tags. */}
            <pre className="overflow-x-auto p-4 text-[13px] leading-6 text-slate-100"><code className="hljs !bg-transparent !p-0" dangerouslySetInnerHTML={{ __html: html }} /></pre>
        </figure>
    );
}

function MathBlock({ tex, caption }) {
    const html = useMemo(() => {
        try {
            return katex.renderToString(tex || '', { displayMode: true, throwOnError: false, strict: 'ignore', trust: false });
        } catch {
            return null;
        }
    }, [tex]);
    if (!(tex || '').trim()) return <Placeholder>Formula: write some LaTeX</Placeholder>;
    return (
        <figure className="overflow-x-auto rounded-xl border border-gray-100 bg-gray-50 px-4 py-3 text-gray-900">
            {/* KaTeX output with trust disabled: no links, classes or raw HTML from the source. */}
            <div dangerouslySetInnerHTML={{ __html: html ?? '' }} />
            {caption && <figcaption className="text-center text-sm text-gray-500">{caption}</figcaption>}
        </figure>
    );
}

function Example({ block: b }) {
    const [open, setOpen] = useState(false);
    return (
        <section className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
            <div className="border-b border-gray-100 bg-gray-50 px-5 py-2.5 text-xs font-semibold uppercase tracking-wide text-gray-500">
                Worked example{b.title ? ` · ${plainTitle(b.title)}` : ''}
            </div>
            <div className="px-5 py-4">
                <Markdown>{b.problem}</Markdown>
                {b.solution && (
                    <div className="mt-4">
                        <button
                            type="button"
                            onClick={() => setOpen(!open)}
                            className="rounded-md border border-indigo-200 px-3 py-1.5 text-sm font-medium text-indigo-700 hover:bg-indigo-50"
                        >
                            {open ? 'Hide solution' : 'Try it first, then show the solution'}
                        </button>
                        {open && (
                            <div className="mt-4 border-l-2 border-indigo-300 pl-4">
                                <Markdown>{b.solution}</Markdown>
                            </div>
                        )}
                    </div>
                )}
            </div>
        </section>
    );
}

function Quiz({ block: b, onAnswered }) {
    const [selected, setSelected] = useState(null);
    const done = selected !== null;
    const correct = done && selected === b.answer;
    return (
        <section className="rounded-xl border border-indigo-100 bg-white p-5 shadow-sm">
            <div className="text-xs font-semibold uppercase tracking-wide text-indigo-600">Quick check</div>
            <Markdown className="mt-2 font-medium">{b.prompt}</Markdown>
            <div className="mt-3">
                <McqOptions
                    options={b.options || []}
                    selected={selected}
                    correctIndex={done ? b.answer : null}
                    disabled={done}
                    onSelect={(i) => {
                        setSelected(i);
                        onAnswered?.(b.id, i === b.answer);
                    }}
                />
            </div>
            {done && (
                <div className={`mt-3 rounded-lg px-4 py-3 text-sm ${correct ? 'bg-emerald-50 text-emerald-900 dark:text-emerald-100' : 'bg-rose-50 text-rose-900 dark:text-rose-100'}`}>
                    <div className="font-semibold">{correct ? 'Correct.' : 'Not quite.'}</div>
                    {b.explanation && <Markdown className="prose-sm mt-1 [&_*]:text-inherit">{b.explanation}</Markdown>}
                    {!correct && (
                        <button type="button" onClick={() => setSelected(null)} className="mt-2 text-xs font-semibold underline">Try again</button>
                    )}
                </div>
            )}
        </section>
    );
}
