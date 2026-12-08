import AdminShell from '@/Components/Admin/AdminShell';
import { Card } from '@/Components/Learning/ui';
import { Link, useForm } from '@inertiajs/react';
import { useState } from 'react';

const TYPES_HELP = 'Types: int, long, double, bool, string, char, ListNode, TreeNode, and arrays like int[], int[][], string[], char[][]. Return type can also be void.';

export default function Edit({ problem, topics, patterns, languages, languageLabels }) {
    const isNew = !problem;
    const { data, setData, post, put, processing, errors, transform } = useForm({
        title: problem?.title ?? '',
        slug: problem?.slug ?? '',
        difficulty: problem?.difficulty ?? 1,
        topics: problem?.topics ?? [],
        pattern: problem?.pattern ?? '',
        companies: problem?.companies ?? '',
        statement: problem?.statement ?? '',
        constraints: problem?.constraints ?? '',
        hints: problem?.hints ?? '',
        approach: problem?.approach ?? '',
        mode: problem?.mode ?? 'function',
        entry: problem?.entry ?? '',
        compare: problem?.compare ?? 'json',
        params: problem?.params ?? '',
        returns: problem?.returns ?? '',
        starters: problem?.starters ?? {},
        regenerate_starters: isNew,
        is_published: problem?.is_published ?? false,
        position: problem?.position ?? 0,
        tests: problem?.tests ?? [{ input: '', expected: '', is_sample: true }],
    });
    const [starterLang, setStarterLang] = useState(languages[0]);

    const submit = (e) => {
        e.preventDefault();
        transform((d) => ({ ...d, position: Number(d.position) || 0 }));
        if (isNew) post(route('admin.dsa.store'), { preserveScroll: true });
        else put(route('admin.dsa.update', problem.slug), { preserveScroll: true });
    };

    const setTest = (i, key, value) => setData('tests', data.tests.map((t, j) => (j === i ? { ...t, [key]: value } : t)));
    const moveTest = (i, d) => {
        const tests = [...data.tests];
        [tests[i], tests[i + d]] = [tests[i + d], tests[i]];
        setData('tests', tests);
    };
    const testErrors = Object.entries(errors).filter(([k]) => k.startsWith('tests'));

    const field = (name, label, el, hint) => (
        <label className="block text-sm">
            <span className="font-medium text-gray-700">{label}</span>
            {hint && <span className="ml-2 text-xs text-gray-500">{hint}</span>}
            {el}
            {errors[name] && <span className="mt-1 block text-xs text-rose-600">{errors[name]}</span>}
        </label>
    );
    const text = (name, label, props = {}, hint) =>
        field(name, label, <input value={data[name]} onChange={(e) => setData(name, e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" {...props} />, hint);
    const area = (name, label, rows, hint, mono = false) =>
        field(name, label, <textarea rows={rows} value={data[name]} onChange={(e) => setData(name, e.target.value)} className={`mt-1 w-full rounded-md border-gray-300 text-sm ${mono ? 'font-mono' : ''}`} />, hint);

    return (
        <AdminShell
            title={isNew ? 'New DSA problem' : `Edit: ${problem.title}`}
            actions={
                <div className="flex gap-4 text-sm">
                    {!isNew && <Link href={route('dsa.show', problem.slug)} className="text-indigo-600 hover:underline">Try it as a learner</Link>}
                    <Link href={route('admin.dsa.index')} className="text-indigo-600 hover:underline">Back to problems</Link>
                </div>
            }
        >
            <form onSubmit={submit} className="space-y-6">
                <Card className="space-y-5">
                    <div className="grid gap-4 md:grid-cols-6">
                        <div className="md:col-span-3">{text('title', 'Title')}</div>
                        <div className="md:col-span-2">{text('slug', 'URL slug', { placeholder: 'from the title' })}</div>
                        <div>{text('position', 'Order', { type: 'number', min: 0 })}</div>
                    </div>
                    <div className="grid gap-4 md:grid-cols-3">
                        {field('difficulty', 'Difficulty',
                            <select value={data.difficulty} onChange={(e) => setData('difficulty', Number(e.target.value))} className="mt-1 w-full rounded-md border-gray-300 text-sm">
                                <option value={1}>Easy</option><option value={2}>Medium</option><option value={3}>Hard</option>
                            </select>)}
                        <div className="md:col-span-2">
                            <span className="text-sm font-medium text-gray-700">Topics</span>
                            <div className="mt-1 flex flex-wrap gap-2">
                                {Object.entries(topics).map(([key, label]) => (
                                    <label key={key} className={`cursor-pointer rounded-full border px-2.5 py-1 text-xs ${data.topics.includes(key) ? 'border-indigo-500 bg-indigo-50 text-indigo-700' : 'border-gray-200 text-gray-600'}`}>
                                        <input
                                            type="checkbox"
                                            className="sr-only"
                                            checked={data.topics.includes(key)}
                                            onChange={(e) => setData('topics', e.target.checked ? [...data.topics, key] : data.topics.filter((t) => t !== key))}
                                        />
                                        {label}
                                    </label>
                                ))}
                            </div>
                            {errors.topics && <span className="mt-1 block text-xs text-rose-600">{errors.topics}</span>}
                        </div>
                    </div>
                    <div className="grid gap-4 md:grid-cols-3">
                        {field('pattern', 'Pattern',
                            <select value={data.pattern} onChange={(e) => setData('pattern', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm">
                                <option value="">None (listed under "Other")</option>
                                {['dsa', 'ml'].map((track) => (
                                    <optgroup key={track} label={track === 'ml' ? 'ML coding' : 'DSA patterns'}>
                                        {Object.entries(patterns).filter(([, p]) => p.track === track).map(([key, p]) => <option key={key} value={key}>{p.label}</option>)}
                                    </optgroup>
                                ))}
                            </select>, 'Groups the problem on the practice page')}
                        <div className="md:col-span-2">{text('companies', 'Company tags', { placeholder: 'Google, Amazon, Meta' }, 'Comma-separated. Learners can filter by these.')}</div>
                    </div>
                    {area('statement', 'Statement', 8, 'Markdown: `code`, **bold**, "- " bullets, tables and $maths$.')}
                    <div className="grid gap-4 md:grid-cols-2">
                        {area('constraints', 'Constraints', 4, 'One per line')}
                        {area('hints', 'Hints', 4, 'One per line, revealed one at a time')}
                    </div>
                    {area('approach', 'Approach / editorial', 6, 'Shown once the learner solves it')}
                </Card>

                <Card className="space-y-5">
                    <h3 className="text-sm font-semibold text-gray-900">How code is called</h3>
                    <div className="grid gap-4 md:grid-cols-3">
                        {field('mode', 'Mode',
                            <select value={data.mode} onChange={(e) => setData('mode', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm">
                                <option value="function">Function (LeetCode style)</option>
                                <option value="stdio">Standard input / output</option>
                            </select>)}
                        {field('compare', 'Compare output',
                            <select value={data.compare} onChange={(e) => setData('compare', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm">
                                <option value="json">JSON, exact order</option>
                                <option value="json-unordered">JSON, any order (top-level array)</option>
                                <option value="trimmed">Text, ignore trailing spaces</option>
                                <option value="exact">Text, exact</option>
                            </select>)}
                        {data.mode === 'function' && text('entry', 'Function name', { placeholder: 'twoSum', className: 'mt-1 w-full rounded-md border-gray-300 font-mono text-sm' })}
                    </div>
                    {data.mode === 'function' && (
                        <div className="grid gap-4 md:grid-cols-3">
                            <div className="md:col-span-2">{area('params', 'Parameters', 3, 'One per line, e.g. nums: int[]', true)}</div>
                            <div>{text('returns', 'Returns', { placeholder: 'int[]', className: 'mt-1 w-full rounded-md border-gray-300 font-mono text-sm' })}</div>
                            <p className="text-xs text-gray-500 md:col-span-3">{TYPES_HELP}</p>
                        </div>
                    )}

                    <div>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="text-sm font-medium text-gray-700">Starter code</span>
                            {data.mode === 'function' && (
                                <label className="flex items-center gap-2 text-sm text-gray-600">
                                    <input type="checkbox" checked={data.regenerate_starters} onChange={(e) => setData('regenerate_starters', e.target.checked)} className="rounded border-gray-300" />
                                    Regenerate all languages from the signature on save
                                </label>
                            )}
                        </div>
                        <div className="mt-2 flex gap-1">
                            {languages.map((l) => (
                                <button key={l} type="button" onClick={() => setStarterLang(l)} className={`rounded-md px-3 py-1 text-xs font-medium ${starterLang === l ? 'bg-gray-900 text-white' : 'bg-gray-100 text-gray-700'}`}>
                                    {languageLabels[l] ?? l}
                                </button>
                            ))}
                        </div>
                        <textarea
                            rows={8}
                            value={data.starters[starterLang] ?? ''}
                            onChange={(e) => setData('starters', { ...data.starters, [starterLang]: e.target.value })}
                            disabled={data.regenerate_starters && data.mode === 'function'}
                            spellCheck={false}
                            className="mt-2 w-full rounded-md border-gray-300 font-mono text-xs disabled:bg-gray-50 disabled:text-gray-400"
                        />
                    </div>
                </Card>

                <Card className="space-y-4">
                    <div className="flex items-center justify-between">
                        <div>
                            <h3 className="text-sm font-semibold text-gray-900">Test cases</h3>
                            <p className="text-xs text-gray-500">
                                {data.mode === 'function'
                                    ? 'Input is a JSON array of arguments, e.g. [[2,7,11,15], 9]. Expected is the JSON return value. Lists and trees are arrays in level order; an empty list or tree is returned as null.'
                                    : 'Input is fed to stdin; expected is the program’s stdout.'}{' '}
                                Samples are shown on the problem page and used by Run; the rest are hidden and only run on Submit.
                            </p>
                        </div>
                        <button type="button" onClick={() => setData('tests', [...data.tests, { input: '', expected: '', is_sample: false }])} className="shrink-0 rounded-md border border-gray-300 px-3 py-1.5 text-sm text-gray-700 hover:bg-gray-50">
                            Add test
                        </button>
                    </div>
                    {testErrors.length > 0 && (
                        <ul className="list-disc rounded-md bg-rose-50 p-3 pl-8 text-xs text-rose-700">
                            {testErrors.map(([k, v]) => <li key={k}>{v}</li>)}
                        </ul>
                    )}
                    <div className="space-y-3">
                        {data.tests.map((t, i) => (
                            <div key={i} className="grid gap-2 rounded-lg border border-gray-200 p-3 md:grid-cols-[3rem_1fr_1fr_auto]">
                                <div className="text-xs font-medium text-gray-500">#{i + 1}</div>
                                <textarea rows={2} value={t.input} onChange={(e) => setTest(i, 'input', e.target.value)} placeholder="Input" spellCheck={false} className="rounded-md border-gray-300 font-mono text-xs" />
                                <textarea rows={2} value={t.expected} onChange={(e) => setTest(i, 'expected', e.target.value)} placeholder="Expected" spellCheck={false} className="rounded-md border-gray-300 font-mono text-xs" />
                                <div className="flex flex-col items-start gap-1 text-xs">
                                    <label className="flex items-center gap-1.5 text-gray-700">
                                        <input type="checkbox" checked={!!t.is_sample} onChange={(e) => setTest(i, 'is_sample', e.target.checked)} className="rounded border-gray-300" />
                                        Sample
                                    </label>
                                    <div className="flex gap-2 text-gray-500">
                                        {i > 0 && <button type="button" onClick={() => moveTest(i, -1)} className="hover:text-gray-900">Up</button>}
                                        {i < data.tests.length - 1 && <button type="button" onClick={() => moveTest(i, 1)} className="hover:text-gray-900">Down</button>}
                                        {data.tests.length > 1 && (
                                            <button type="button" onClick={() => setData('tests', data.tests.filter((_, j) => j !== i))} className="text-rose-600 hover:text-rose-800">Remove</button>
                                        )}
                                    </div>
                                </div>
                            </div>
                        ))}
                    </div>
                </Card>

                <div className="flex items-center justify-end gap-4">
                    <label className="flex items-center gap-2 text-sm text-gray-700">
                        <input type="checkbox" checked={data.is_published} onChange={(e) => setData('is_published', e.target.checked)} className="rounded border-gray-300" />
                        Published (visible to learners)
                    </label>
                    <button disabled={processing} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">
                        {isNew ? 'Create problem' : 'Save problem'}
                    </button>
                </div>
            </form>
        </AdminShell>
    );
}
