import AdminShell, { Stat } from '@/Components/Admin/AdminShell';
import Modal from '@/Components/Modal';
import { router, useForm, Link } from '@inertiajs/react';
import { useMemo, useState } from 'react';

const STATUS = {
    published: { label: 'Published', cls: 'bg-emerald-100 text-emerald-700' },
    changes: { label: 'Unpublished changes', cls: 'bg-amber-100 text-amber-800' },
    draft: { label: 'Draft', cls: 'bg-gray-100 text-gray-700' },
    empty: { label: 'Not started', cls: 'bg-rose-100 text-rose-700' },
};

const input = 'mt-1 w-full rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500';

function ago(iso) {
    if (!iso) return '—';
    const d = Math.round((Date.now() - new Date(iso).getTime()) / 86400000);
    return d <= 0 ? 'today' : d === 1 ? 'yesterday' : `${d} days ago`;
}

function TrackForm({ track, onDone }) {
    const form = useForm({ name: track?.name ?? '', slug: track?.slug ?? '', description: track?.description ?? '' });
    const submit = (e) => {
        e.preventDefault();
        const opts = { preserveScroll: true, onSuccess: onDone };
        track ? form.patch(route('admin.content.tracks.update', track.id), opts) : form.post(route('admin.content.tracks.store'), opts);
    };
    return (
        <form onSubmit={submit} className="space-y-4 p-6">
            <h2 className="text-lg font-semibold text-gray-900">{track ? 'Edit track' : 'New track'}</h2>
            <label className="block text-sm font-medium text-gray-700">Name
                <input value={form.data.name} onChange={(e) => form.setData('name', e.target.value)} className={input} autoFocus />
                {form.errors.name && <span className="text-xs text-rose-600">{form.errors.name}</span>}
            </label>
            <label className="block text-sm font-medium text-gray-700">URL slug <span className="font-normal text-gray-400">(blank = from name)</span>
                <input value={form.data.slug} onChange={(e) => form.setData('slug', e.target.value)} className={input} />
                {form.errors.slug && <span className="text-xs text-rose-600">{form.errors.slug}</span>}
            </label>
            <label className="block text-sm font-medium text-gray-700">Description
                <textarea rows={3} value={form.data.description} onChange={(e) => form.setData('description', e.target.value)} className={input} />
                {form.errors.description && <span className="text-xs text-rose-600">{form.errors.description}</span>}
            </label>
            <div className="flex justify-between">
                {track && track.skills.length === 0 ? (
                    <button type="button" onClick={() => router.delete(route('admin.content.tracks.destroy', track.id), { onSuccess: onDone })} className="text-sm text-rose-600 hover:underline">Delete track</button>
                ) : <span />}
                <div className="flex gap-2">
                    <button type="button" onClick={onDone} className="rounded-md border border-gray-200 px-4 py-2 text-sm text-gray-700">Cancel</button>
                    <button disabled={form.processing} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Save</button>
                </div>
            </div>
        </form>
    );
}

function SkillForm({ tracks, trackId, roles, onDone }) {
    const form = useForm({ track_id: trackId ?? tracks[0]?.id, name: '', slug: '', summary: '', weights: Object.fromEntries(Object.keys(roles).map((r) => [r, 0])) });
    return (
        <form onSubmit={(e) => { e.preventDefault(); form.post(route('admin.content.skills.store'), { onSuccess: onDone }); }} className="space-y-4 p-6">
            <h2 className="text-lg font-semibold text-gray-900">New skill</h2>
            <label className="block text-sm font-medium text-gray-700">Track
                <select value={form.data.track_id} onChange={(e) => form.setData('track_id', Number(e.target.value))} className={input}>
                    {tracks.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
                </select>
            </label>
            <label className="block text-sm font-medium text-gray-700">Name
                <input value={form.data.name} onChange={(e) => form.setData('name', e.target.value)} className={input} autoFocus placeholder="e.g. Mixture of experts" />
                {form.errors.name && <span className="text-xs text-rose-600">{form.errors.name}</span>}
                {form.errors.slug && <span className="text-xs text-rose-600">{form.errors.slug}</span>}
            </label>
            <label className="block text-sm font-medium text-gray-700">One-line summary
                <input value={form.data.summary} onChange={(e) => form.setData('summary', e.target.value)} className={input} />
                {form.errors.summary && <span className="text-xs text-rose-600">{form.errors.summary}</span>}
            </label>
            <div>
                <div className="text-sm font-medium text-gray-700">Interview weight per role <span className="font-normal text-gray-400">(0 keeps it out of plans until the lesson is ready)</span></div>
                <div className="mt-2 grid grid-cols-3 gap-3">
                    {Object.entries(roles).map(([r, l]) => (
                        <label key={r} className="text-xs text-gray-500">{l}
                            <select value={form.data.weights[r]} onChange={(e) => form.setData('weights', { ...form.data.weights, [r]: Number(e.target.value) })} className={input}>
                                {[0, 1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n}</option>)}
                            </select>
                        </label>
                    ))}
                </div>
            </div>
            <div className="flex justify-end gap-2">
                <button type="button" onClick={onDone} className="rounded-md border border-gray-200 px-4 py-2 text-sm text-gray-700">Cancel</button>
                <button disabled={form.processing} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Create and write lesson</button>
            </div>
        </form>
    );
}

export default function Index({ tracks, stats, roles, minMcq, minWords }) {
    const [q, setQ] = useState('');
    const [filter, setFilter] = useState('all');
    const [modal, setModal] = useState(null);

    const visible = useMemo(() => {
        const needle = q.trim().toLowerCase();
        return tracks.map((t) => ({
            ...t,
            shown: t.skills.filter((s) => {
                if (needle && !`${s.name} ${s.lesson?.title ?? ''} ${t.name}`.toLowerCase().includes(needle)) return false;
                if (filter === 'drafts') return ['draft', 'changes'].includes(s.lesson?.status);
                if (filter === 'thin') return s.mcq < minMcq;
                if (filter === 'short') return (s.lesson?.words ?? 0) < minWords;
                if (filter === 'ai') return s.lesson?.ai_draft;
                if (filter === 'missing') return !s.lesson || s.lesson.status === 'empty' || s.lesson.status === 'draft';
                return true;
            }),
        })).filter((t) => t.shown.length || (!needle && filter === 'all'));
    }, [tracks, q, filter, minMcq, minWords]);

    const move = (url, direction) => router.post(url, { direction }, { preserveScroll: true });

    return (
        <AdminShell
            title="Content studio"
            subtitle="Tracks, skills, lessons and question banks. Learners only see what you publish."
            actions={
                <div className="flex gap-2">
                    <button onClick={() => setModal({ kind: 'track' })} className="rounded-md border border-gray-200 bg-white px-3 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50">New track</button>
                    <button onClick={() => setModal({ kind: 'skill' })} className="rounded-md bg-indigo-600 px-3 py-2 text-sm font-semibold text-white hover:bg-indigo-500">New skill</button>
                </div>
            }
        >
            <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
                <Stat label="Tracks" value={stats.tracks} />
                <Stat label="Skills" value={stats.skills} hint={`${stats.published} with a live lesson`} />
                <Stat label="Unpublished drafts" value={stats.drafts} />
                <Stat label="Questions" value={stats.questions} hint={`${stats.skills ? Math.round(stats.questions / stats.skills) : 0} per skill`} />
                <Stat label="Thin question banks" value={stats.thin} hint={`Under ${minMcq} multiple choice`} />
                <Stat label="Short lessons" value={stats.short} hint={`Under ${minWords} words${stats.ai_drafts ? ` · ${stats.ai_drafts} AI drafts to review` : ''}`} />
            </div>

            <div className="flex flex-wrap items-center gap-3">
                <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search skills and lessons" className="w-72 rounded-md border-gray-300 text-sm shadow-sm" />
                <div className="flex rounded-lg border border-gray-200 bg-white p-0.5 text-xs font-medium">
                    {[['all', 'All'], ['drafts', 'Has draft'], ['ai', 'AI drafts'], ['missing', 'Not live'], ['short', 'Short lesson'], ['thin', 'Thin question bank']].map(([k, l]) => (
                        <button key={k} onClick={() => setFilter(k)} className={`rounded-md px-3 py-1.5 ${filter === k ? 'bg-gray-900 text-white' : 'text-gray-600 hover:text-gray-900'}`}>{l}</button>
                    ))}
                </div>
            </div>

            {visible.map((t, ti) => (
                <section key={t.id} className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
                    <header className="flex flex-wrap items-center gap-3 border-b border-gray-100 px-5 py-3">
                        <div className="min-w-0">
                            <h3 className="font-semibold text-gray-900">{t.name}</h3>
                            <p className="truncate text-xs text-gray-500">{t.description}</p>
                        </div>
                        <div className="ml-auto flex items-center gap-1 text-sm">
                            <button disabled={ti === 0} onClick={() => move(route('admin.content.tracks.move', t.id), 'up')} className="rounded px-1.5 text-gray-400 hover:bg-gray-100 disabled:opacity-30" title="Move track up">↑</button>
                            <button disabled={ti === visible.length - 1} onClick={() => move(route('admin.content.tracks.move', t.id), 'down')} className="rounded px-1.5 text-gray-400 hover:bg-gray-100 disabled:opacity-30" title="Move track down">↓</button>
                            <button onClick={() => setModal({ kind: 'track', track: t })} className="rounded px-2 py-1 text-gray-600 hover:bg-gray-100">Edit</button>
                            <button onClick={() => setModal({ kind: 'skill', trackId: t.id })} className="rounded px-2 py-1 font-medium text-indigo-600 hover:bg-indigo-50">+ Skill</button>
                        </div>
                    </header>
                    {t.shown.length === 0 ? (
                        <div className="px-5 py-6 text-sm text-gray-500">No skills yet.</div>
                    ) : (
                        <ul className="divide-y divide-gray-100">
                            {t.shown.map((s, si) => {
                                const st = STATUS[s.lesson?.status ?? 'empty'];
                                return (
                                    <li key={s.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 px-5 py-3 hover:bg-gray-50">
                                        <div className="flex flex-col text-xs text-gray-300">
                                            <button disabled={si === 0} onClick={() => move(route('admin.content.skills.move', s.id), 'up')} className="hover:text-gray-600 disabled:opacity-30">▲</button>
                                            <button disabled={si === t.shown.length - 1} onClick={() => move(route('admin.content.skills.move', s.id), 'down')} className="hover:text-gray-600 disabled:opacity-30">▼</button>
                                        </div>
                                        <div className="min-w-[16rem] flex-1">
                                            <Link href={route('admin.content.skills.show', s.id)} className="font-medium text-gray-900 hover:text-indigo-600">{s.name}</Link>
                                            <div className="text-xs text-gray-500">
                                                {s.lesson?.title ?? 'No lesson'} · <span className={(s.lesson?.words ?? 0) < minWords ? 'text-rose-600' : ''}>{s.lesson?.words ?? 0} words</span> · {s.lesson?.minutes ?? 0} min
                                            </div>
                                        </div>
                                        <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${st.cls}`}>{st.label}</span>
                                        {s.lesson?.ai_draft && <span className="rounded-full bg-violet-100 px-2.5 py-0.5 text-xs font-medium text-violet-700" title="Drafted by AI. Review before publishing.">✦ AI draft</span>}
                                        {!s.in_plans && <span className="rounded-full bg-gray-100 px-2.5 py-0.5 text-xs text-gray-500" title="All role weights are 0">Hidden from plans</span>}
                                        <span className={`w-28 text-xs tabular-nums ${s.mcq < minMcq ? 'text-rose-600' : 'text-gray-500'}`}>{s.mcq} MCQ · {s.explain} explain</span>
                                        <span className="w-24 text-xs text-gray-400">{ago(s.lesson?.edited)}</span>
                                        <div className="flex gap-2 text-sm">
                                            <Link href={route('admin.content.skills.show', s.id)} className="rounded-md border border-gray-200 px-3 py-1 text-gray-700 hover:bg-white">Questions</Link>
                                            {s.lesson && <Link href={route('admin.content.lessons.edit', s.lesson.id)} className="rounded-md bg-indigo-600 px-3 py-1 font-medium text-white hover:bg-indigo-500">Open studio</Link>}
                                        </div>
                                    </li>
                                );
                            })}
                        </ul>
                    )}
                </section>
            ))}

            <Modal show={modal !== null} onClose={() => setModal(null)} maxWidth="lg">
                {modal?.kind === 'track' && <TrackForm track={modal.track} onDone={() => setModal(null)} />}
                {modal?.kind === 'skill' && <SkillForm tracks={tracks} trackId={modal.trackId} roles={roles} onDone={() => setModal(null)} />}
            </Modal>
        </AdminShell>
    );
}
