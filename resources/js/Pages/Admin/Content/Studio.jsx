import BlockEditor, { BlockPalette, Inserter } from '@/Components/Content/BlockEditor';
import LessonContent from '@/Components/Content/LessonContent';
import { send } from '@/Components/Content/api';
import { estimateMinutes, newBlock, newId, outline } from '@/Components/Content/blocks';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, router, usePage } from '@inertiajs/react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

const STATUS = {
    published: { label: 'Published', cls: 'bg-emerald-100 text-emerald-700' },
    changes: { label: 'Published · unpublished changes', cls: 'bg-amber-100 text-amber-800' },
    draft: { label: 'Draft · not live', cls: 'bg-gray-100 text-gray-700' },
    empty: { label: 'Not started', cls: 'bg-gray-100 text-gray-700' },
};

function timeAgo(iso) {
    if (!iso) return '';
    const s = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
    if (s < 10) return 'just now';
    if (s < 60) return `${s}s ago`;
    if (s < 3600) return `${Math.round(s / 60)} min ago`;
    return new Date(iso).toLocaleString();
}

export default function Studio(props) {
    // Remount when the server hands back a different working copy (restore, discard, publish).
    return <StudioBody key={`${props.lesson.status}-${props.lesson.draft_updated_at}-${props.lesson.published_at}`} {...props} />;
}

function StudioBody({ lesson, working, revisions, languages }) {
    const { errors, flash } = usePage().props;
    const [title, setTitle] = useState(working.title);
    const [minutes, setMinutes] = useState(working.minutes);
    const [blocks, setBlocks] = useState(working.blocks);
    const [status, setStatus] = useState(lesson.status);
    const [save, setSave] = useState({ state: 'saved', at: lesson.draft_updated_at, error: null });
    const [view, setView] = useState('split');
    const [active, setActive] = useState(null);
    const [history, setHistory] = useState(false);
    const [drag, setDrag] = useState(null);
    const [publishing, setPublishing] = useState(false);
    const dirty = useRef(false);
    const previewRef = useRef(null);

    const payload = useMemo(() => ({ title, minutes: Number(minutes) || 1, blocks }), [title, minutes, blocks]);

    const touch = () => {
        dirty.current = true;
        setSave((s) => ({ ...s, state: 'unsaved' }));
    };

    const saveNow = useCallback(async () => {
        if (!dirty.current) return;
        dirty.current = false;
        setSave((s) => ({ ...s, state: 'saving' }));
        try {
            const res = await send(route('admin.content.lessons.draft', lesson.id), 'PUT', payload);
            setStatus(res.status);
            setSave({ state: dirty.current ? 'unsaved' : 'saved', at: res.saved_at, error: null });
        } catch (e) {
            dirty.current = true;
            setSave((s) => ({ ...s, state: 'error', error: e.message }));
        }
    }, [lesson.id, payload]);

    // Autosave 1.2 s after the last change.
    useEffect(() => {
        if (!dirty.current) return undefined;
        const t = setTimeout(saveNow, 1200);
        return () => clearTimeout(t);
    }, [payload, saveNow]);

    useEffect(() => {
        const onKey = (e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === 's') {
                e.preventDefault();
                saveNow();
            }
        };
        const onLeave = (e) => {
            if (dirty.current) {
                e.preventDefault();
                e.returnValue = '';
            }
        };
        window.addEventListener('keydown', onKey);
        window.addEventListener('beforeunload', onLeave);
        return () => {
            window.removeEventListener('keydown', onKey);
            window.removeEventListener('beforeunload', onLeave);
        };
    }, [saveNow]);

    // Keep the preview on the block being edited.
    useEffect(() => {
        if (!active || view !== 'split') return;
        const el = previewRef.current?.querySelector(`[data-block="${active}"]`);
        el?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }, [active, view]);

    const change = (next) => {
        setBlocks(next);
        touch();
    };
    const insertAt = (i, type) => {
        const b = newBlock(type);
        change([...blocks.slice(0, i), b, ...blocks.slice(i)]);
        setActive(b.id);
    };
    const move = (i, d) => {
        const j = i + d;
        if (j < 0 || j >= blocks.length) return;
        const next = [...blocks];
        [next[i], next[j]] = [next[j], next[i]];
        change(next);
    };
    const dropOn = (i) => {
        if (drag === null || drag === i) return;
        const next = [...blocks];
        const [b] = next.splice(drag, 1);
        next.splice(i, 0, b);
        change(next);
        setDrag(null);
    };

    const publish = () => {
        setPublishing(true);
        dirty.current = false;
        router.post(route('admin.content.lessons.publish', lesson.id), payload, {
            preserveScroll: true,
            onFinish: () => setPublishing(false),
            onError: () => { dirty.current = true; },
        });
    };
    const discard = () => {
        if (!window.confirm('Discard all unpublished changes and go back to the published lesson?')) return;
        dirty.current = false;
        router.delete(route('admin.content.lessons.discard', lesson.id), { preserveScroll: true });
    };

    const toc = outline(blocks);
    const estimate = estimateMinutes(blocks);
    const st = STATUS[status] ?? STATUS.empty;
    const publishErrors = errors?.publish ? [].concat(errors.publish) : [];
    const saveLabel = { saved: save.at ? `Draft saved ${timeAgo(save.at)}` : 'No unpublished changes', saving: 'Saving…', unsaved: 'Unsaved changes', error: `Not saved: ${save.error}` }[save.state];

    return (
        <AuthenticatedLayout>
            <Head title={`Studio · ${title || lesson.skill.name}`} />

            {/* Toolbar */}
            <div className="sticky top-0 z-30 border-b border-gray-200 bg-white/95 backdrop-blur dark:bg-[#151b25]/95">
                <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
                    <Link href={route('admin.content.index')} className="text-sm text-gray-500 hover:text-gray-900">← Content</Link>
                    <span className="text-gray-300">/</span>
                    <Link href={route('admin.content.skills.show', lesson.skill.id)} className="text-sm text-gray-500 hover:text-gray-900">{lesson.skill.track} · {lesson.skill.name}</Link>
                    <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${st.cls}`}>{st.label}</span>
                    <span className={`text-xs ${save.state === 'error' ? 'text-rose-600' : 'text-gray-500'}`}>{saveLabel}</span>

                    <div className="ml-auto flex flex-wrap items-center gap-2">
                        <div className="flex rounded-lg border border-gray-200 p-0.5 text-xs font-medium">
                            {[['edit', 'Write'], ['split', 'Split'], ['preview', 'Preview']].map(([k, l]) => (
                                <button key={k} type="button" onClick={() => setView(k)} className={`rounded-md px-3 py-1 ${view === k ? 'bg-gray-900 text-white' : 'text-gray-600 hover:text-gray-900'}`}>{l}</button>
                            ))}
                        </div>
                        <button type="button" onClick={() => setHistory(!history)} className="rounded-md border border-gray-200 px-3 py-1.5 text-sm text-gray-700 hover:bg-gray-50">History ({revisions.length})</button>
                        {(status === 'changes' || status === 'draft') && (
                            <button type="button" onClick={discard} className="rounded-md border border-gray-200 px-3 py-1.5 text-sm text-gray-700 hover:bg-gray-50">Discard draft</button>
                        )}
                        {lesson.published_at && (
                            <a href={route('lessons.show', lesson.skill.slug)} target="_blank" rel="noreferrer" className="rounded-md border border-gray-200 px-3 py-1.5 text-sm text-gray-700 hover:bg-gray-50">View live ↗</a>
                        )}
                        <button
                            type="button"
                            onClick={publish}
                            disabled={publishing || (status === 'published' && save.state === 'saved')}
                            className="rounded-md bg-indigo-600 px-4 py-1.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
                        >
                            {publishing ? 'Publishing…' : status === 'published' && save.state === 'saved' ? 'Up to date' : 'Publish'}
                        </button>
                    </div>
                </div>
            </div>

            <div className="mx-auto max-w-[1600px] px-4 py-6 sm:px-6">
                {flash?.status && <div className="mb-4 rounded-md bg-indigo-50 px-4 py-3 text-sm text-indigo-800">{flash.status}</div>}
                {publishErrors.length > 0 && (
                    <div className="mb-4 rounded-md bg-rose-50 px-4 py-3 text-sm text-rose-800">
                        <div className="font-semibold">Fix these before publishing:</div>
                        <ul className="ml-5 mt-1 list-disc">{publishErrors.map((e) => <li key={e}>{e}</li>)}</ul>
                    </div>
                )}

                {history && (
                    <div className="mb-4 rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
                        <div className="mb-2 text-sm font-semibold text-gray-900">Published versions</div>
                        {revisions.length === 0 ? (
                            <p className="text-sm text-gray-500">Every publish from the studio is kept here, so you can roll back.</p>
                        ) : (
                            <ul className="divide-y divide-gray-100 text-sm">
                                {revisions.map((r, i) => (
                                    <li key={r.id} className="flex items-center gap-3 py-2">
                                        <span className="font-medium text-gray-900">{r.title}</span>
                                        {i === 0 && <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-xs text-emerald-700">live</span>}
                                        <span className="text-gray-500">{r.blocks} blocks · {r.by ?? 'unknown'} · {new Date(r.at).toLocaleString()}</span>
                                        <button
                                            type="button"
                                            onClick={() => router.post(route('admin.content.lessons.restore', [lesson.id, r.id]), {}, { preserveScroll: true })}
                                            className="ml-auto text-indigo-600 hover:underline"
                                        >
                                            Load as draft
                                        </button>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </div>
                )}

                <div className={`grid gap-6 ${view === 'split' ? 'lg:grid-cols-2' : ''}`}>
                    {view !== 'preview' && (
                        <div className="min-w-0">
                            <div className="mb-4 rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
                                <input
                                    value={title}
                                    onChange={(e) => { setTitle(e.target.value); touch(); }}
                                    placeholder="Lesson title"
                                    className="w-full border-0 bg-transparent p-0 text-2xl font-bold text-gray-900 placeholder:text-gray-300 focus:ring-0"
                                />
                                <div className="mt-3 flex flex-wrap items-center gap-3 text-sm text-gray-500">
                                    <label className="flex items-center gap-2">
                                        Reading time
                                        <input type="number" min="1" max="180" value={minutes} onChange={(e) => { setMinutes(e.target.value); touch(); }} className="w-20 rounded-md border-gray-300 py-1 text-sm" />
                                        min
                                    </label>
                                    {estimate !== Number(minutes) && (
                                        <button type="button" onClick={() => { setMinutes(estimate); touch(); }} className="text-xs text-indigo-600 hover:underline">Use estimate ({estimate} min)</button>
                                    )}
                                    <span className="ml-auto text-xs">{blocks.length} blocks · {toc.length} sections · Ctrl/⌘+S saves</span>
                                </div>
                            </div>

                            {blocks.length === 0 && (
                                <div className="mb-4 rounded-xl border-2 border-dashed border-gray-200 p-6 text-center">
                                    <div className="font-semibold text-gray-900">Start with a section heading and some text</div>
                                    <p className="mt-1 text-sm text-gray-500">Mix in code, formulas, diagrams, videos, worked examples and quick checks.</p>
                                </div>
                            )}

                            {blocks.map((b, i) => (
                                <div
                                    key={b.id}
                                    onDragOver={(e) => drag !== null && e.preventDefault()}
                                    onDrop={() => dropOn(i)}
                                    className={drag === i ? 'opacity-40' : ''}
                                >
                                    <Inserter onPick={(t) => insertAt(i, t)} />
                                    <BlockEditor
                                        block={b}
                                        index={i}
                                        count={blocks.length}
                                        languages={languages}
                                        active={active === b.id}
                                        onFocus={() => setActive(b.id)}
                                        onChange={(nb) => change(blocks.map((x) => (x.id === b.id ? nb : x)))}
                                        onMove={(d) => move(i, d)}
                                        onDuplicate={() => change([...blocks.slice(0, i + 1), { ...structuredClone(b), id: newId() }, ...blocks.slice(i + 1)])}
                                        onRemove={() => change(blocks.filter((x) => x.id !== b.id))}
                                        dragProps={{ draggable: true, onDragStart: () => setDrag(i), onDragEnd: () => setDrag(null) }}
                                    />
                                </div>
                            ))}

                            <div className="mt-6 rounded-xl border border-gray-200 bg-gray-50 p-4">
                                <div className="mb-3 text-xs font-semibold uppercase tracking-wide text-gray-500">Add a block</div>
                                <BlockPalette onPick={(t) => insertAt(blocks.length, t)} />
                            </div>
                        </div>
                    )}

                    {view !== 'edit' && (
                        <div className={`min-w-0 ${view === 'split' ? 'lg:sticky lg:top-20 lg:max-h-[calc(100vh-6rem)] lg:self-start lg:overflow-y-auto' : 'mx-auto w-full max-w-3xl'}`} ref={previewRef}>
                            <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm sm:p-8">
                                <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-indigo-600">Preview · {lesson.skill.track}</div>
                                <h1 className="text-3xl font-bold tracking-tight text-gray-900">{title || 'Untitled lesson'}</h1>
                                <div className="mb-6 mt-2 text-sm text-gray-500">{minutes} min read · {lesson.skill.name}</div>
                                {toc.length > 1 && (
                                    <nav className="mb-6 rounded-lg bg-gray-50 p-4 text-sm">
                                        <div className="mb-1 font-semibold text-gray-700">In this lesson</div>
                                        <ol className="ml-5 list-decimal space-y-0.5 text-gray-600">
                                            {toc.filter((t) => t.level === 2).map((t) => <li key={t.id}>{t.text}</li>)}
                                        </ol>
                                    </nav>
                                )}
                                {blocks.length ? <LessonContent blocks={blocks} /> : <p className="text-gray-400">Nothing to preview yet.</p>}
                            </div>
                        </div>
                    )}
                </div>
            </div>
        </AuthenticatedLayout>
    );
}
