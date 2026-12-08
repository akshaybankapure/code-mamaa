import CodeEditor from '@/Components/Dsa/CodeEditor';
import RichText from '@/Components/Dsa/RichText';
import { comparatorFor, explainLoadFailure, getRunner, onRunnerProgress, VERDICTS } from '@/Components/Dsa/runner';
import { Badge, DIFFICULTY } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, router } from '@inertiajs/react';
import { useCallback, useEffect, useRef, useState } from 'react';

const DIFF_TONE = { 1: 'green', 2: 'amber', 3: 'rose' };
const draftKey = (slug, lang) => `dsa:${slug}:${lang}`;
const LANG_KEY = 'dsa:language';

export default function Show(props) {
    // Remount per problem so editor state never leaks between problems.
    return <Workspace key={props.problem.slug} {...props} />;
}

function Workspace({ problem, languages, runnerAssets, solved, lastCode, submissions, prev, next }) {
    const langIds = languages.map((l) => l.id);
    const [language, setLanguage] = useState(() => {
        const saved = typeof window !== 'undefined' && window.localStorage.getItem(LANG_KEY);
        return langIds.includes(saved) ? saved : langIds[0];
    });
    const initialCode = (lang) =>
        window.localStorage.getItem(draftKey(problem.slug, lang)) ?? lastCode[lang] ?? problem.starters[lang] ?? '';
    const [code, setCode] = useState(() => initialCode(language));
    const [tab, setTab] = useState('description');
    const [busy, setBusy] = useState(null); // 'run' | 'submit'
    const [progress, setProgress] = useState(null);
    const [result, setResult] = useState(null); // { kind, ...RunResult }
    const [activeCase, setActiveCase] = useState(0);
    const [showHints, setShowHints] = useState(0);
    const abort = useRef(null);

    useEffect(() => onRunnerProgress((e) => e.phase !== 'run' && setProgress(e.message)), []);

    // Warm the language runtime once the learner starts typing, so the first run is quicker
    // without making people who only read the problem download it.
    const warmed = useRef(new Set());
    const edit = (value) => {
        setCode(value);
        if (!warmed.current.has(language)) {
            warmed.current.add(language);
            getRunner(runnerAssets).then((r) => r.preload(language)).catch(() => {});
        }
    };

    useEffect(() => {
        const t = setTimeout(() => window.localStorage.setItem(draftKey(problem.slug, language), code), 400);
        return () => clearTimeout(t);
    }, [code, language, problem.slug]);

    const switchLanguage = (lang) => {
        window.localStorage.setItem(draftKey(problem.slug, language), code);
        window.localStorage.setItem(LANG_KEY, lang);
        setLanguage(lang);
        setCode(initialCode(lang));
        setResult(null);
    };

    const reset = () => {
        if (!window.confirm('Replace your code with the starter template?')) return;
        window.localStorage.removeItem(draftKey(problem.slug, language));
        setCode(problem.starters[language] ?? '');
    };

    const execute = useCallback(
        async (kind) => {
            if (busy) return;
            setBusy(kind);
            setResult(null);
            setProgress(null);
            setActiveCase(0);
            abort.current = new AbortController();
            try {
                let tests = problem.samples;
                if (kind === 'submit') {
                    const res = await fetch(route('dsa.tests', problem.slug), {
                        headers: { Accept: 'application/json' },
                        credentials: 'same-origin',
                    });
                    if (!res.ok) throw new Error(`Could not load the test cases (${res.status}).`);
                    tests = (await res.json()).tests;
                }
                const runner = await getRunner(runnerAssets);
                const started = performance.now();
                const out = await runner.run({
                    language,
                    code,
                    testCases: tests,
                    mode: problem.runner.mode,
                    entry: problem.runner.entry ?? undefined,
                    compare: await comparatorFor(problem.runner.compare),
                    timeoutMs: problem.runner.timeoutMs,
                    memoryLimitMb: problem.runner.memoryLimitMb,
                    signal: abort.current.signal,
                });
                if (out.status === 'internal_error') {
                    out.stderr = await explainLoadFailure(out.stderr || out.compile_output, runnerAssets);
                    out.compile_output = '';
                }
                const runtime = Math.round(out.timings?.runMs ?? performance.now() - started);
                setResult({ kind, ...out, runtime });
                const firstFail = out.testResults.findIndex((t) => !t.passed);
                setActiveCase(firstFail > 0 ? firstFail : 0);

                if (kind === 'submit' && out.status !== 'cancelled' && out.status !== 'internal_error') {
                    router.post(
                        route('dsa.submit', problem.slug),
                        { language, code, status: out.status, passed: out.passed, total: out.total, runtime_ms: runtime },
                        { preserveScroll: true, preserveState: true, only: ['submissions', 'solved', 'problem'] },
                    );
                }
            } catch (err) {
                setResult({ kind, status: 'internal_error', testResults: [], passed: 0, total: 0, stderr: String(err?.message ?? err) });
            } finally {
                setBusy(null);
                setProgress(null);
                abort.current = null;
            }
        },
        [busy, code, language, problem, runnerAssets],
    );

    const verdict = result ? VERDICTS[result.status] ?? { label: result.status, tone: 'gray' } : null;

    return (
        <AuthenticatedLayout>
            <Head title={problem.title} />
            <div className="mx-auto max-w-[1600px] px-4 py-6 sm:px-6 lg:px-8">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3 text-sm">
                        <Link href={route('dsa.index')} className="text-indigo-600 hover:underline">All problems</Link>
                        {!problem.is_published && <Badge tone="amber">Draft (only staff can see this)</Badge>}
                    </div>
                    <div className="flex gap-2 text-sm">
                        {prev && <Link href={route('dsa.show', prev)} className="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-gray-700 hover:bg-gray-50">Previous</Link>}
                        {next && <Link href={route('dsa.show', next)} className="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-gray-700 hover:bg-gray-50">Next</Link>}
                    </div>
                </div>

                <div className="grid gap-4 lg:grid-cols-2">
                    {/* Problem */}
                    <section className="rounded-xl border border-gray-200 bg-white shadow-sm">
                        <div className="flex gap-1 border-b border-gray-100 px-3 pt-3 text-sm">
                            {[
                                ['description', 'Description'],
                                ['submissions', `Submissions${submissions.length ? ` (${submissions.length})` : ''}`],
                                ['approach', 'Approach'],
                            ].map(([id, label]) => (
                                <button
                                    key={id}
                                    type="button"
                                    onClick={() => setTab(id)}
                                    className={`rounded-t-md px-3 py-2 font-medium ${tab === id ? 'border-b-2 border-indigo-600 text-indigo-700' : 'text-gray-500 hover:text-gray-800'}`}
                                >
                                    {label}
                                </button>
                            ))}
                        </div>
                        <div className="max-h-[calc(100vh-12rem)] overflow-y-auto p-6">
                            {tab === 'description' && (
                                <div className="space-y-5">
                                    <div>
                                        <h1 className="text-xl font-semibold text-gray-900">{problem.title}</h1>
                                        <div className="mt-2 flex flex-wrap items-center gap-2">
                                            <Badge tone={DIFF_TONE[problem.difficulty]}>{DIFFICULTY[problem.difficulty]}</Badge>
                                            {solved && <Badge tone="green">Solved</Badge>}
                                        </div>
                                    </div>
                                    <RichText text={problem.statement} />
                                    {problem.samples.map((s, i) => (
                                        <div key={s.id}>
                                            <div className="text-sm font-semibold text-gray-900">Example {i + 1}</div>
                                            <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all rounded-md bg-gray-50 p-3 font-mono text-xs text-gray-800">
                                                <span className="text-gray-500">Input: </span>{s.input}{'\n'}
                                                <span className="text-gray-500">Output: </span>{s.expected}
                                            </pre>
                                        </div>
                                    ))}
                                    {problem.constraints.length > 0 && (
                                        <div>
                                            <div className="text-sm font-semibold text-gray-900">Constraints</div>
                                            <ul className="mt-1 list-disc space-y-0.5 pl-5 font-mono text-xs text-gray-700">
                                                {problem.constraints.map((c, i) => <li key={i}>{c}</li>)}
                                            </ul>
                                        </div>
                                    )}
                                    {problem.hints.length > 0 && (
                                        <div className="space-y-2">
                                            {problem.hints.slice(0, showHints).map((h, i) => (
                                                <div key={i} className="rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
                                                    <span className="font-semibold">Hint {i + 1}. </span>{h}
                                                </div>
                                            ))}
                                            {showHints < problem.hints.length && (
                                                <button type="button" onClick={() => setShowHints(showHints + 1)} className="text-sm font-medium text-amber-700 hover:underline">
                                                    Show hint {showHints + 1} of {problem.hints.length}
                                                </button>
                                            )}
                                        </div>
                                    )}
                                    <div className="flex flex-wrap gap-1">
                                        {problem.topics.map((t) => <Badge key={t}>{t.replace('-', ' ')}</Badge>)}
                                    </div>
                                </div>
                            )}

                            {tab === 'submissions' && (
                                submissions.length === 0 ? (
                                    <p className="text-sm text-gray-500">No submissions yet. Submit runs every test, including hidden ones.</p>
                                ) : (
                                    <table className="w-full text-sm">
                                        <thead className="text-left text-xs uppercase tracking-wide text-gray-500">
                                            <tr><th className="py-2">Verdict</th><th>Language</th><th>Tests</th><th>Time</th><th>When</th></tr>
                                        </thead>
                                        <tbody className="divide-y divide-gray-100">
                                            {submissions.map((s) => (
                                                <tr key={s.id}>
                                                    <td className="py-2"><Badge tone={VERDICTS[s.status]?.tone ?? 'gray'}>{VERDICTS[s.status]?.label ?? s.status}</Badge></td>
                                                    <td>{languages.find((l) => l.id === s.language)?.label ?? s.language}</td>
                                                    <td className="tabular-nums">{s.passed}/{s.total}</td>
                                                    <td className="tabular-nums">{s.runtime_ms != null ? `${s.runtime_ms} ms` : ''}</td>
                                                    <td className="text-gray-500">{s.date}</td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                )
                            )}

                            {tab === 'approach' && (
                                problem.approach ? (
                                    <RichText text={problem.approach} />
                                ) : (
                                    <p className="text-sm text-gray-500">The walkthrough unlocks once you have an accepted submission. Try the hints on the Description tab first.</p>
                                )
                            )}
                        </div>
                    </section>

                    {/* Editor */}
                    <section className="flex flex-col gap-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                                <select
                                    value={language}
                                    onChange={(e) => switchLanguage(e.target.value)}
                                    className="rounded-md border-gray-300 py-1.5 text-sm"
                                    aria-label="Language"
                                >
                                    {languages.map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
                                </select>
                                <button type="button" onClick={reset} className="rounded-md px-2 py-1.5 text-sm text-gray-500 hover:bg-gray-100 hover:text-gray-800">
                                    Reset
                                </button>
                            </div>
                            <div className="flex items-center gap-2">
                                {busy && (
                                    <button type="button" onClick={() => abort.current?.abort()} className="rounded-md px-3 py-1.5 text-sm text-gray-600 hover:bg-gray-100">
                                        Stop
                                    </button>
                                )}
                                <button
                                    type="button"
                                    onClick={() => execute('run')}
                                    disabled={!!busy}
                                    title="Ctrl/Cmd + Enter"
                                    className="rounded-md border border-gray-300 bg-white px-4 py-1.5 text-sm font-semibold text-gray-800 hover:bg-gray-50 disabled:opacity-50"
                                >
                                    {busy === 'run' ? 'Running...' : 'Run'}
                                </button>
                                <button
                                    type="button"
                                    onClick={() => execute('submit')}
                                    disabled={!!busy}
                                    title="Ctrl/Cmd + Shift + Enter"
                                    className="rounded-md bg-emerald-600 px-4 py-1.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                                >
                                    {busy === 'submit' ? 'Submitting...' : 'Submit'}
                                </button>
                            </div>
                        </div>

                        <CodeEditor value={code} onChange={edit} onRun={() => execute('run')} onSubmit={() => execute('submit')} />

                        <div className="min-h-[10rem] rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
                            {busy && (
                                <p className="text-sm text-gray-600">{progress ?? (busy === 'submit' ? 'Running all tests...' : 'Running sample tests...')}</p>
                            )}
                            {!busy && !result && (
                                <p className="text-sm text-gray-500">
                                    <strong className="font-medium text-gray-700">Run</strong> checks the {problem.samples.length} example{problem.samples.length === 1 ? '' : 's'}.{' '}
                                    <strong className="font-medium text-gray-700">Submit</strong> runs all {problem.samples.length + problem.hidden_count} tests and records your result.
                                    The first run of a language downloads its runtime once{language === 'cpp' ? ' (C++ is the largest, about 20 MB)' : ''}.
                                </p>
                            )}
                            {!busy && result && (
                                <Results result={result} verdict={verdict} activeCase={activeCase} setActiveCase={setActiveCase} />
                            )}
                        </div>
                    </section>
                </div>
            </div>
        </AuthenticatedLayout>
    );
}

function Results({ result, verdict, activeCase, setActiveCase }) {
    const tests = result.testResults ?? [];
    const current = tests[activeCase];
    const errorText = result.compile_output || (tests.length === 0 ? result.stderr : '');
    const toneText = { green: 'text-emerald-700', rose: 'text-rose-700', amber: 'text-amber-700', gray: 'text-gray-700' };

    return (
        <div className="space-y-3">
            <div className="flex flex-wrap items-baseline gap-3">
                <span className={`text-lg font-semibold ${toneText[verdict.tone]}`}>{verdict.label}</span>
                {result.total > 0 && (
                    <span className="text-sm tabular-nums text-gray-500">
                        {result.passed} / {result.total} tests passed{result.runtime != null ? ` · ${result.runtime} ms` : ''}
                    </span>
                )}
                {result.kind === 'submit' && result.status === 'accepted' && <span className="text-sm text-gray-500">Saved. The Approach tab is unlocked.</span>}
            </div>

            {errorText && (
                <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded-md bg-rose-50 p-3 font-mono text-xs text-rose-800">{errorText}</pre>
            )}

            {tests.length > 0 && (
                <>
                    <div className="flex flex-wrap gap-1">
                        {tests.map((t, i) => (
                            <button
                                key={t.id ?? i}
                                type="button"
                                onClick={() => setActiveCase(i)}
                                className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium ${i === activeCase ? 'bg-gray-900 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
                            >
                                <span className={`h-1.5 w-1.5 rounded-full ${t.passed ? 'bg-emerald-500' : t.status === 'skipped' ? 'bg-gray-400' : 'bg-rose-500'}`} />
                                Case {i + 1}
                            </button>
                        ))}
                    </div>
                    {current && <CaseDetail test={current} />}
                </>
            )}
        </div>
    );
}

function CaseDetail({ test }) {
    const hidden = test.input === '(hidden)';
    const row = (label, value, tone = 'text-gray-800') =>
        value ? (
            <div>
                <div className="text-xs font-medium text-gray-500">{label}</div>
                <pre className={`mt-0.5 max-h-40 overflow-auto whitespace-pre-wrap break-all rounded-md bg-gray-50 p-2 font-mono text-xs ${tone}`}>{value}</pre>
            </div>
        ) : null;

    return (
        <div className="space-y-2">
            {hidden && <p className="text-xs text-gray-500">This is a hidden test, so its values aren't shown.</p>}
            {!hidden && row('Input', test.input)}
            {!hidden && ['passed', 'wrong_answer'].includes(test.status) && row('Your output', test.actual || '(nothing)', test.passed ? 'text-gray-800' : 'text-rose-700')}
            {!hidden && row('Expected', test.expected)}
            {row('Printed output', test.stdout)}
            {row('Error', test.stderr, 'text-rose-700')}
            <div className="text-xs text-gray-500">
                {test.status.replaceAll('_', ' ')}{test.timeMs != null ? ` · ${Math.round(test.timeMs)} ms` : ''}
            </div>
        </div>
    );
}
