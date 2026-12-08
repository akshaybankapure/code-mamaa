import AdminShell from '@/Components/Admin/AdminShell';
import { send } from '@/Components/Content/api';
import Markdown from '@/Components/Content/Markdown';
import { Badge, Card, DIFFICULTY } from '@/Components/Learning/ui';
import Modal from '@/Components/Modal';
import { Link, router, useForm } from '@inertiajs/react';
import { useState } from 'react';

const input = 'mt-1 w-full rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500';
const DIFF_TONE = { 1: 'green', 2: 'amber', 3: 'rose' };

function SkillSettings({ skill, tracks, roles }) {
    const form = useForm({ track_id: skill.track_id, name: skill.name, slug: skill.slug, summary: skill.summary, weights: skill.weights });
    return (
        <Card>
            <form onSubmit={(e) => { e.preventDefault(); form.patch(route('admin.content.skills.update', skill.id), { preserveScroll: true }); }} className="space-y-4">
                <h3 className="font-semibold text-gray-900">Skill settings</h3>
                <div className="grid gap-4 md:grid-cols-3">
                    <label className="block text-sm font-medium text-gray-700">Name
                        <input value={form.data.name} onChange={(e) => form.setData('name', e.target.value)} className={input} />
                        {form.errors.name && <span className="text-xs text-rose-600">{form.errors.name}</span>}
                    </label>
                    <label className="block text-sm font-medium text-gray-700">URL slug
                        <input value={form.data.slug} onChange={(e) => form.setData('slug', e.target.value)} className={input} />
                        {form.errors.slug && <span className="text-xs text-rose-600">{form.errors.slug}</span>}
                    </label>
                    <label className="block text-sm font-medium text-gray-700">Track
                        <select value={form.data.track_id} onChange={(e) => form.setData('track_id', Number(e.target.value))} className={input}>
                            {tracks.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
                        </select>
                    </label>
                </div>
                <label className="block text-sm font-medium text-gray-700">Summary
                    <input value={form.data.summary} onChange={(e) => form.setData('summary', e.target.value)} className={input} />
                    {form.errors.summary && <span className="text-xs text-rose-600">{form.errors.summary}</span>}
                </label>
                <div>
                    <div className="text-sm font-medium text-gray-700">Interview weight per role (0 to 5)</div>
                    <p className="text-xs text-gray-500">Drives how early the skill appears in each learner's plan. 0 for every role hides it.</p>
                    <div className="mt-2 grid grid-cols-3 gap-3">
                        {Object.entries(roles).map(([r, l]) => (
                            <label key={r} className="text-xs text-gray-500">{l}
                                <input type="range" min="0" max="5" value={form.data.weights[r]} onChange={(e) => form.setData('weights', { ...form.data.weights, [r]: Number(e.target.value) })} className="mt-2 w-full accent-indigo-600" />
                                <span className="font-semibold tabular-nums text-gray-900">{form.data.weights[r]}</span>
                            </label>
                        ))}
                    </div>
                </div>
                <div className="flex items-center justify-between">
                    <button
                        type="button"
                        onClick={() => window.confirm(`Delete "${skill.name}", its lesson and its questions? This cannot be undone.`) && router.delete(route('admin.content.skills.destroy', skill.id))}
                        className="text-sm text-rose-600 hover:underline"
                    >
                        Delete skill
                    </button>
                    <button disabled={form.processing || !form.isDirty} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Save settings</button>
                </div>
            </form>
        </Card>
    );
}

function QuestionForm({ skill, question, type, onDone }) {
    const editing = Boolean(question);
    const form = useForm({
        type: question?.type ?? type,
        difficulty: question?.difficulty ?? 2,
        prompt: question?.prompt ?? '',
        options: question?.options?.length ? question.options : ['', '', '', ''],
        answer_index: question?.answer_index ?? 0,
        explanation: question?.explanation ?? '',
        rubric: question?.rubric?.length ? question.rubric : ['', '', ''],
    });
    const d = form.data;
    const submit = (e) => {
        e.preventDefault();
        const opts = { preserveScroll: true, onSuccess: onDone };
        editing ? form.patch(route('admin.content.questions.update', question.id), opts) : form.post(route('admin.content.questions.store', skill.id), opts);
    };
    const list = (key, max, placeholder) => (
        <div className="space-y-2">
            {d[key].map((v, i) => (
                <div key={i} className="flex items-center gap-2">
                    {key === 'options' ? (
                        <input type="radio" checked={d.answer_index === i} onChange={() => form.setData('answer_index', i)} className="text-emerald-600" title="Correct answer" />
                    ) : (
                        <span className="text-gray-400">•</span>
                    )}
                    <input value={v} onChange={(e) => form.setData(key, d[key].map((x, j) => (j === i ? e.target.value : x)))} placeholder={placeholder} className={`w-full rounded-md border-gray-300 text-sm ${key === 'options' && d.answer_index === i ? '!border-emerald-400' : ''}`} />
                    {d[key].length > 2 && (
                        <button type="button" onClick={() => form.setData({ ...d, [key]: d[key].filter((_, j) => j !== i), answer_index: key === 'options' && d.answer_index >= i && d.answer_index > 0 ? d.answer_index - 1 : d.answer_index })} className="text-gray-400 hover:text-rose-600">✕</button>
                    )}
                </div>
            ))}
            {d[key].length < max && <button type="button" onClick={() => form.setData(key, [...d[key], ''])} className="text-xs font-medium text-indigo-600 hover:underline">+ Add</button>}
        </div>
    );
    return (
        <form onSubmit={submit} className="space-y-4 p-6">
            <div className="flex items-center justify-between">
                <h2 className="text-lg font-semibold text-gray-900">{editing ? 'Edit question' : d.type === 'mcq' ? 'New multiple-choice question' : 'New explain-it-back question'}</h2>
                <div className="flex rounded-lg border border-gray-200 p-0.5 text-xs font-medium">
                    {[1, 2, 3].map((n) => (
                        <button key={n} type="button" onClick={() => form.setData('difficulty', n)} className={`rounded-md px-3 py-1 ${d.difficulty === n ? 'bg-gray-900 text-white' : 'text-gray-600'}`}>{DIFFICULTY[n]}</button>
                    ))}
                </div>
            </div>
            <label className="block text-sm font-medium text-gray-700">Question <span className="font-normal text-gray-400">(Markdown and $maths$ work)</span>
                <textarea rows={3} value={d.prompt} onChange={(e) => form.setData('prompt', e.target.value)} className={input} autoFocus />
                {form.errors.prompt && <span className="text-xs text-rose-600">{form.errors.prompt}</span>}
            </label>
            {d.type === 'mcq' ? (
                <div>
                    <div className="mb-1 text-sm font-medium text-gray-700">Options · select the correct one</div>
                    {list('options', 6, 'Option')}
                    {(form.errors.options || form.errors.answer_index) && <span className="text-xs text-rose-600">{form.errors.options || form.errors.answer_index}</span>}
                </div>
            ) : (
                <div>
                    <div className="mb-1 text-sm font-medium text-gray-700">Rubric · points a strong answer covers</div>
                    <p className="mb-2 text-xs text-gray-500">The AI grader and the offline keyword grader both score against these.</p>
                    {list('rubric', 10, 'e.g. Mentions the bias-variance trade-off')}
                    {form.errors.rubric && <span className="text-xs text-rose-600">{form.errors.rubric}</span>}
                </div>
            )}
            <label className="block text-sm font-medium text-gray-700">{d.type === 'mcq' ? 'Explanation shown after answering' : 'Model answer (optional, shown after grading)'}
                <textarea rows={3} value={d.explanation} onChange={(e) => form.setData('explanation', e.target.value)} className={input} />
            </label>
            {editing && question.answers > 0 && <p className="text-xs text-amber-700">Learners have answered this {question.answers} times. Keep edits to wording so their history still makes sense.</p>}
            <div className="flex justify-end gap-2">
                <button type="button" onClick={onDone} className="rounded-md border border-gray-200 px-4 py-2 text-sm text-gray-700">Cancel</button>
                <button disabled={form.processing} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Save question</button>
            </div>
        </form>
    );
}

function Suggestions({ skill }) {
    const [state, setState] = useState({ busy: false, error: null, items: [], count: 5, guidance: '' });
    const [adding, setAdding] = useState(null);

    const suggest = async () => {
        setState((s) => ({ ...s, busy: true, error: null }));
        try {
            const res = await send(route('admin.content.skills.ai-questions', skill.id), 'POST', { count: state.count, guidance: state.guidance || null });
            setState((s) => ({ ...s, busy: false, items: res.questions.map((q, i) => ({ ...q, key: `${Date.now()}-${i}` })) }));
        } catch (e) {
            setState((s) => ({ ...s, busy: false, error: e.message }));
        }
    };
    const drop = (key) => setState((s) => ({ ...s, items: s.items.filter((q) => q.key !== key) }));
    const add = (q) => {
        setAdding(q.key);
        router.post(route('admin.content.questions.store', skill.id), {
            type: 'mcq', difficulty: q.difficulty, prompt: q.prompt, options: q.options, answer_index: q.answer_index, explanation: q.explanation, rubric: [],
        }, { preserveScroll: true, preserveState: true, onSuccess: () => drop(q.key), onFinish: () => setAdding(null) });
    };

    return (
        <Card className="border-violet-200 dark:border-violet-400/30">
            <div className="flex flex-wrap items-center gap-3">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-100 text-violet-700 dark:bg-violet-500/15 dark:text-violet-200">✦</span>
                <div className="min-w-0 flex-1">
                    <div className="font-semibold text-gray-900">Suggest questions with AI</div>
                    <p className="text-sm text-gray-500">Drafts multiple-choice questions from this skill's lesson, avoiding ones already in the bank. Nothing is added until you click Add.</p>
                </div>
                <select value={state.count} onChange={(e) => setState({ ...state, count: Number(e.target.value) })} className="rounded-md border-gray-300 text-sm">
                    {[3, 5, 8, 10].map((n) => <option key={n} value={n}>{n} questions</option>)}
                </select>
                <button onClick={suggest} disabled={state.busy} className="rounded-md bg-violet-600 px-3 py-1.5 text-sm font-semibold text-white hover:bg-violet-500 disabled:opacity-60">
                    {state.busy ? 'Thinking… (about 20 s)' : state.items.length ? 'Suggest more' : 'Suggest'}
                </button>
            </div>
            <input value={state.guidance} onChange={(e) => setState({ ...state, guidance: e.target.value })} placeholder="Optional focus, e.g. 'trade-offs at serving time, hard questions only'" className={`${input} mt-3`} />
            {state.error && <p className="mt-3 rounded-md bg-rose-50 px-3 py-2 text-sm text-rose-800">{state.error}</p>}
            {state.items.length > 0 && (
                <ul className="mt-4 space-y-3">
                    {state.items.map((q) => (
                        <li key={q.key} className="rounded-lg border border-gray-200 p-4">
                            <div className="flex items-start gap-3">
                                <Badge tone={DIFF_TONE[q.difficulty]}>{DIFFICULTY[q.difficulty]}</Badge>
                                <div className="min-w-0 flex-1">
                                    <Markdown className="prose-sm">{q.prompt}</Markdown>
                                    <ol className="mt-1 space-y-0.5 text-sm">
                                        {q.options.map((o, j) => (
                                            <li key={j} className={j === q.answer_index ? 'font-medium text-emerald-700' : 'text-gray-600'}>
                                                {String.fromCharCode(65 + j)}. {o} {j === q.answer_index && '✓'}
                                            </li>
                                        ))}
                                    </ol>
                                    {q.explanation && <p className="mt-2 text-xs text-gray-500">{q.explanation}</p>}
                                </div>
                                <div className="flex shrink-0 gap-2 text-sm">
                                    <button onClick={() => drop(q.key)} className="rounded-md px-2 py-1 text-gray-500 hover:bg-gray-100">Dismiss</button>
                                    <button onClick={() => add(q)} disabled={adding === q.key} className="rounded-md bg-indigo-600 px-3 py-1 font-medium text-white hover:bg-indigo-500 disabled:opacity-60">Add</button>
                                </div>
                            </div>
                        </li>
                    ))}
                </ul>
            )}
        </Card>
    );
}

export default function Skill({ skill, questions, tracks, roles }) {
    const [modal, setModal] = useState(null);
    const [tab, setTab] = useState('mcq');
    const shown = questions.filter((q) => q.type === tab);
    const counts = { mcq: questions.filter((q) => q.type === 'mcq').length, explain: questions.filter((q) => q.type === 'explain').length };
    const byDiff = [1, 2, 3].map((n) => shown.filter((q) => q.difficulty === n).length);

    return (
        <AdminShell
            title={skill.name}
            subtitle={`${skill.track} · ${skill.learners} learners have progress on this skill`}
            actions={
                <div className="flex gap-2">
                    <Link href={route('admin.content.index')} className="rounded-md border border-gray-200 bg-white px-3 py-2 text-sm text-gray-700 hover:bg-gray-50">← All content</Link>
                    {skill.lesson && <Link href={route('admin.content.lessons.edit', skill.lesson.id)} className="rounded-md bg-indigo-600 px-3 py-2 text-sm font-semibold text-white hover:bg-indigo-500">Open lesson studio</Link>}
                </div>
            }
        >
            <Card>
                <div className="flex flex-wrap items-center gap-3">
                    <div className="flex rounded-lg border border-gray-200 p-0.5 text-sm font-medium">
                        <button onClick={() => setTab('mcq')} className={`rounded-md px-3 py-1.5 ${tab === 'mcq' ? 'bg-gray-900 text-white' : 'text-gray-600'}`}>Multiple choice ({counts.mcq})</button>
                        <button onClick={() => setTab('explain')} className={`rounded-md px-3 py-1.5 ${tab === 'explain' ? 'bg-gray-900 text-white' : 'text-gray-600'}`}>Explain it back ({counts.explain})</button>
                    </div>
                    <span className="text-xs text-gray-500">Easy {byDiff[0]} · Medium {byDiff[1]} · Hard {byDiff[2]}</span>
                    <button onClick={() => setModal({ type: tab })} className="ml-auto rounded-md bg-indigo-600 px-3 py-1.5 text-sm font-semibold text-white hover:bg-indigo-500">+ Add question</button>
                </div>
                {tab === 'mcq' && counts.mcq < 5 && (
                    <p className="mt-3 rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-800">The adaptive assessment needs questions at every difficulty. Aim for 5 or more, spread across easy, medium and hard.</p>
                )}
                <ul className="mt-4 divide-y divide-gray-100">
                    {shown.length === 0 && <li className="py-6 text-center text-sm text-gray-500">No questions yet.</li>}
                    {shown.map((q, i) => (
                        <li key={q.id} className="flex gap-4 py-4">
                            <span className="w-6 pt-0.5 text-sm tabular-nums text-gray-400">{i + 1}.</span>
                            <div className="min-w-0 flex-1">
                                <div className="flex items-center gap-2">
                                    <Badge tone={DIFF_TONE[q.difficulty]}>{DIFFICULTY[q.difficulty]}</Badge>
                                    {q.answers > 0 && <span className="text-xs text-gray-400">answered {q.answers}×</span>}
                                </div>
                                <Markdown className="prose-sm mt-1.5">{q.prompt}</Markdown>
                                {q.type === 'mcq' ? (
                                    <ol className="mt-1 space-y-0.5 text-sm">
                                        {q.options.map((o, j) => (
                                            <li key={j} className={j === q.answer_index ? 'font-medium text-emerald-700' : 'text-gray-600'}>
                                                {String.fromCharCode(65 + j)}. {o} {j === q.answer_index && '✓'}
                                            </li>
                                        ))}
                                    </ol>
                                ) : (
                                    <ul className="ml-5 mt-1 list-disc text-sm text-gray-600">{q.rubric.map((r) => <li key={r}>{r}</li>)}</ul>
                                )}
                            </div>
                            <div className="flex shrink-0 items-start gap-2 text-sm">
                                <button onClick={() => setModal({ question: q })} className="rounded-md border border-gray-200 px-3 py-1 text-gray-700 hover:bg-gray-50">Edit</button>
                                {q.answers === 0 && (
                                    <button onClick={() => window.confirm('Delete this question?') && router.delete(route('admin.content.questions.destroy', q.id), { preserveScroll: true })} className="rounded-md px-2 py-1 text-rose-600 hover:bg-rose-50">Delete</button>
                                )}
                            </div>
                        </li>
                    ))}
                </ul>
            </Card>

            <Suggestions skill={skill} />

            <SkillSettings skill={skill} tracks={tracks} roles={roles} />

            <Modal show={modal !== null} onClose={() => setModal(null)} maxWidth="2xl">
                {modal && <QuestionForm skill={skill} question={modal.question} type={modal.type} onDone={() => setModal(null)} />}
            </Modal>
        </AdminShell>
    );
}
