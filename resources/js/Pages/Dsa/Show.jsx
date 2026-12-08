import CodeEditor from '@/Components/Dsa/CodeEditor';
import RichText from '@/Components/Dsa/RichText';
import Splitter from '@/Components/Dsa/Split';
import { comparatorFor, explainLoadFailure, getRunner, onRunnerProgress, VERDICTS } from '@/Components/Dsa/runner';
import { Badge, DIFFICULTY } from '@/Components/Learning/ui';
import ThemeToggle from '@/Components/ThemeToggle';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { useTheme } from '@/theme';
import { Head, Link, router } from '@inertiajs/react';
import TutorChat from '@/Components/Tutor/TutorChat';
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

const DIFF_TONE = { 1: 'green', 2: 'amber', 3: 'rose' };
const draftKey = (slug, lang) => `dsa:${slug}:${lang}`;
const LANG_KEY = 'dsa:language';
const LAYOUT_KEY = 'dsa:layout';
const FINISHED = { label: 'Finished', tone: 'gray' };

const SHORTCUTS = [
    ['Ctrl/Cmd + Enter', 'Run the test cases'],
    ['Ctrl/Cmd + Shift + Enter', 'Submit'],
    ['Ctrl/Cmd + Space', 'Show suggestions'],
    ['Ctrl/Cmd + D', 'Select next occurrence (multi-cursor)'],
    ['Alt/Option + click', 'Add a cursor'],
    ['Ctrl/Cmd + F', 'Find and replace'],
    ['Ctrl/Cmd + /', 'Toggle comment'],
    ['Tab / Shift + Tab', 'Indent / outdent'],
    ['Ctrl/Cmd + Z, Shift + Z', 'Undo / redo'],
];

function useStored(key, fallback) {
    const [value, setValue] = useState(() => {
        try {
            return { ...fallback, ...JSON.parse(window.localStorage.getItem(key) || '{}') };
        } catch {
            return fallback;
        }
    });
    useEffect(() => window.localStorage.setItem(key, JSON.stringify(value)), [key, value]);
    return [value, setValue];
}

export default function Show(props) {
    // Remount per problem so editor state never leaks between problems.
    return <Workspace key={props.problem.slug} {...props} />;
}

function Workspace({ problem, languages, runnerAssets, solved, lastCode, submissions, prev, next }) {
    const [, dark] = useTheme();
    const langIds = languages.map((l) => l.id);
    const [language, setLanguage] = useState(() => {
        const saved = window.localStorage.getItem(LANG_KEY);
        return langIds.includes(saved) ? saved : langIds[0];
    });
    const initialCode = (lang) =>
        window.localStorage.getItem(draftKey(problem.slug, lang)) ?? lastCode[lang] ?? problem.starters[lang] ?? '';
    const [code, setCode] = useState(() => initialCode(language));
    const [layout, setLayout] = useStored(LAYOUT_KEY, { split: 42, consoleHeight: 260, fontSize: 14, zen: false });
    const [tab, setTab] = useState('description');
    const [consoleTab, setConsoleTab] = useState('testcase');
    const [consoleOpen, setConsoleOpen] = useState(true);
    const [cases, setCases] = useState(() => problem.samples.map((s) => ({ ...s, custom: false })));
    const [activeInput, setActiveInput] = useState(0);
    const [busy, setBusy] = useState(null); // 'run' | 'submit'
    const [progress, setProgress] = useState(null);
    const [result, setResult] = useState(null);
    const [activeCase, setActiveCase] = useState(0);
    const [showHints, setShowHints] = useState(0);
    const [showKeys, setShowKeys] = useState(false);
    const abort = useRef(null);
    const warmed = useRef(new Set());
    const body = useRef(null);
    const column = useRef(null);
    const [top, setTop] = useState(140);

    // Fill the viewport below the nav on large screens.
    useLayoutEffect(() => {
        const measure = () => body.current && setTop(body.current.getBoundingClientRect().top + window.scrollY);
        measure();
        window.addEventListener('resize', measure);
        return () => window.removeEventListener('resize', measure);
    }, []);

    useEffect(() => onRunnerProgress((e) => e.phase !== 'run' && setProgress(e.message)), []);

    useEffect(() => {
        const t = setTimeout(() => window.localStorage.setItem(draftKey(problem.slug, language), code), 400);
        return () => clearTimeout(t);
    }, [code, language, problem.slug]);

    // Warm a runtime once the learner starts typing in it, so the first run is quicker without
    // making people who only read the problem download it.
    const edit = useCallback(
        (value) => {
            setCode(value);
            if (!warmed.current.has(language)) {
                warmed.current.add(language);
                getRunner(runnerAssets).then((r) => r.preload(language)).catch(() => {});
            }
        },
        [language, runnerAssets],
    );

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
            setConsoleOpen(true);
            setConsoleTab('result');
            abort.current = new AbortController();
            try {
                let tests = cases.map((c, i) => (c.custom ? { id: `custom-${i}`, input: c.input } : { id: c.id, input: c.input, expected: c.expected }));
                if (kind === 'submit') {
                    const res = await fetch(route('dsa.tests', problem.slug), { headers: { Accept: 'application/json' }, credentials: 'same-origin' });
                    if (!res.ok) throw new Error(`Could not load the test cases (${res.status}).`);
                    tests = (await res.json()).tests;
                }
                const runner = await getRunner(runnerAssets);
                const baseCompare = await comparatorFor(problem.runner.compare);
                // Custom inputs have no expected answer: they only show what the code returns.
                const compare = (actual, expected, test) => String(test.id).startsWith('custom-') || baseCompare(actual, expected, test);
                const started = performance.now();
                const out = await runner.run({
                    language,
                    code,
                    testCases: tests,
                    mode: problem.runner.mode,
                    entry: problem.runner.entry ?? undefined,
                    argTypes: problem.runner.argTypes?.some(Boolean) ? problem.runner.argTypes : undefined,
                    compare,
                    timeoutMs: problem.runner.timeoutMs,
                    memoryLimitMb: problem.runner.memoryLimitMb,
                    signal: abort.current.signal,
                });
                if (out.status === 'internal_error') {
                    out.stderr = await explainLoadFailure(out.stderr || out.compile_output, runnerAssets);
                    out.compile_output = '';
                }
                out.testResults = out.testResults.map((t) => ({ ...t, custom: String(t.id).startsWith('custom-') }));
                const graded = out.testResults.filter((t) => !t.custom);
                if (kind === 'run' && graded.length === 0 && out.testResults.every((t) => t.passed)) out.status = 'finished';
                const runtime = Math.round(out.timings?.runMs ?? performance.now() - started);
                setResult({ kind, ...out, runtime, graded: graded.length, gradedPassed: graded.filter((t) => t.passed).length });
                const firstFail = out.testResults.findIndex((t) => !t.passed && !t.custom);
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
        [busy, cases, code, language, problem, runnerAssets],
    );

    const verdict = result ? (result.status === 'finished' ? FINISHED : VERDICTS[result.status] ?? { label: result.status, tone: 'gray' }) : null;
    const setFont = (d) => setLayout((l) => ({ ...l, fontSize: Math.min(22, Math.max(11, l.fontSize + d)) }));

    return (
        <AuthenticatedLayout>
            <Head title={problem.title} />
            <div className="mx-auto max-w-[1800px] px-3 py-3 sm:px-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3 text-sm">
                        <Link href={route('dsa.index')} className="shrink-0 text-indigo-600 hover:underline">All problems</Link>
                        <span className="truncate font-semibold text-gray-900">{problem.title}</span>
                        {!problem.is_published && <Badge tone="amber">Draft (staff only)</Badge>}
                    </div>
                    <div className="flex items-center gap-2 text-sm">
                        <button
                            type="button"
                            onClick={() => setLayout((l) => ({ ...l, zen: !l.zen }))}
                            className="hidden rounded-md border border-gray-300 bg-white px-3 py-1.5 text-gray-700 hover:bg-gray-50 lg:inline-block"
                            title="Hide or show the problem to give the editor the full width"
                        >
                            {layout.zen ? 'Show problem' : 'Focus editor'}
                        </button>
                        {prev && <Link href={route('dsa.show', prev)} className="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-gray-700 hover:bg-gray-50">Previous</Link>}
                        {next && <Link href={route('dsa.show', next)} className="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-gray-700 hover:bg-gray-50">Next</Link>}
                    </div>
                </div>

                <div
                    ref={body}
                    className="flex flex-col gap-3 lg:flex-row lg:gap-0"
                    style={{ '--ws-h': `calc(100dvh - ${Math.round(top)}px - 12px)` }}
                >
                    {/* Problem */}
                    {!layout.zen && (
                        <section
                            className="flex min-w-0 flex-col overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm lg:h-[var(--ws-h)] lg:min-h-[480px] lg:w-[var(--split)]"
                            style={{ '--split': `${layout.split}%` }}
                        >
                            <div className="flex shrink-0 gap-1 border-b border-gray-100 px-3 pt-2 text-sm">
                                {[
                                    ['description', 'Description'],
                                    ['submissions', `Submissions${submissions.length ? ` (${submissions.length})` : ''}`],
                                    ['approach', 'Approach'],
                                    ['tutor', '✦ AI tutor'],
                                ].map(([id, label]) => (
                                    <button
                                        key={id}
                                        type="button"
                                        onClick={() => setTab(id)}
                                        className={`px-3 py-2 font-medium ${tab === id ? 'border-b-2 border-indigo-600 text-indigo-700' : 'text-gray-500 hover:text-gray-800'}`}
                                    >
                                        {label}
                                    </button>
                                ))}
                            </div>
                            <div className={`min-h-0 flex-1 ${tab === 'tutor' ? 'hidden' : ''} overflow-y-auto p-5`}>
                                {tab === 'description' && <Description problem={problem} solved={solved} showHints={showHints} setShowHints={setShowHints} />}
                                {tab === 'submissions' && <Submissions submissions={submissions} languages={languages} />}
                                {tab === 'approach' && (problem.approach ? (
                                    <RichText text={problem.approach} />
                                ) : (
                                    <p className="text-sm text-gray-500">The walkthrough unlocks once you have an accepted submission. Try the hints on the Description tab first.</p>
                                ))}
                            </div>
                            <div className={`min-h-0 flex-1 ${tab === 'tutor' ? 'flex' : 'hidden'} flex-col`}>
                                <TutorChat
                                    endpoint={route('tutor.dsa', problem.slug)}
                                    intro={solved
                                        ? 'You have solved this one, so I can discuss full solutions, trade-offs and follow-up questions.'
                                        : 'I will guide you without giving the answer away: ask for a hint, a code review, help with a failing test, or the complexity of your approach.'}
                                    extra={() => ({ code, language, result: resultSummary(result) })}
                                    actions={[
                                        { mode: 'hint', label: 'Give me a hint' },
                                        { mode: 'review', label: 'Review my code' },
                                        { mode: 'debug', label: 'Why is it failing?', enabled: () => Boolean(result) && result.status !== 'accepted' },
                                        { mode: 'complexity', label: 'Complexity?' },
                                    ]}
                                    placeholder="Ask about this problem or your code…"
                                />
                            </div>
                        </section>
                    )}

                    {!layout.zen && (
                        <div className="hidden lg:flex">
                            <Splitter
                                direction="vertical"
                                containerRef={body}
                                min={25}
                                max={70}
                                label="Resize problem and editor"
                                onResize={(v) => setLayout((l) => ({ ...l, split: typeof v === 'function' ? v(l.split) : v }))}
                            />
                        </div>
                    )}

                    {/* Editor + console */}
                    <section ref={column} className="flex min-w-0 flex-1 flex-col lg:h-[var(--ws-h)] lg:min-h-[480px]">
                        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 rounded-t-xl border border-b-0 border-gray-200 bg-white px-2 py-1.5">
                            <div className="flex items-center gap-1">
                                <select
                                    value={language}
                                    onChange={(e) => switchLanguage(e.target.value)}
                                    className="rounded-md border-gray-300 py-1 pl-2 pr-8 text-sm"
                                    aria-label="Language"
                                >
                                    {languages.map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
                                </select>
                                <ToolButton onClick={() => setFont(-1)} title="Smaller text">A-</ToolButton>
                                <ToolButton onClick={() => setFont(1)} title="Larger text">A+</ToolButton>
                                <ThemeToggle className="h-8 w-8" />
                                <ToolButton onClick={reset} title="Replace your code with the starter template">Reset</ToolButton>
                                <div className="relative">
                                    <ToolButton onClick={() => setShowKeys((v) => !v)} title="Keyboard shortcuts">Shortcuts</ToolButton>
                                    {showKeys && (
                                        <div className="absolute left-0 top-9 z-30 w-80 rounded-lg border border-gray-200 bg-white p-3 text-xs shadow-lg">
                                            <table className="w-full">
                                                <tbody>
                                                    {SHORTCUTS.map(([k, d]) => (
                                                        <tr key={k}>
                                                            <td className="whitespace-nowrap py-1 pr-3 font-mono text-gray-800">{k}</td>
                                                            <td className="py-1 text-gray-600">{d}</td>
                                                        </tr>
                                                    ))}
                                                </tbody>
                                            </table>
                                        </div>
                                    )}
                                </div>
                            </div>
                            <div className="flex items-center gap-2">
                                {busy && (
                                    <button type="button" onClick={() => abort.current?.abort()} className="rounded-md px-3 py-1 text-sm text-gray-600 hover:bg-gray-100">Stop</button>
                                )}
                                <button
                                    type="button"
                                    onClick={() => execute('run')}
                                    disabled={!!busy}
                                    title="Ctrl/Cmd + Enter"
                                    className="rounded-md border border-gray-300 bg-white px-4 py-1 text-sm font-semibold text-gray-800 hover:bg-gray-50 disabled:opacity-50"
                                >
                                    {busy === 'run' ? 'Running...' : 'Run'}
                                </button>
                                <button
                                    type="button"
                                    onClick={() => execute('submit')}
                                    disabled={!!busy}
                                    title="Ctrl/Cmd + Shift + Enter"
                                    className="rounded-md bg-emerald-600 px-4 py-1 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                                >
                                    {busy === 'submit' ? 'Submitting...' : 'Submit'}
                                </button>
                            </div>
                        </div>

                        <div className="h-[55vh] min-h-0 overflow-hidden rounded-b-xl border border-gray-200 lg:h-auto lg:flex-1 lg:rounded-b-none">
                            <CodeEditor
                                value={code}
                                onChange={edit}
                                language={language}
                                dark={dark}
                                fontSize={layout.fontSize}
                                onRun={() => execute('run')}
                                onSubmit={() => execute('submit')}
                            />
                        </div>

                        {consoleOpen && (
                            <div className="hidden lg:flex lg:justify-center">
                                <Splitter
                                    direction="horizontal"
                                    containerRef={column}
                                    min={120}
                                    max={600}
                                    label="Resize editor and console"
                                    onResize={(v) => setLayout((l) => ({ ...l, consoleHeight: typeof v === 'function' ? v(l.consoleHeight) : v }))}
                                />
                            </div>
                        )}

                        <div
                            className="mt-3 flex shrink-0 flex-col overflow-hidden rounded-xl border border-gray-200 bg-white lg:mt-0 lg:h-[var(--console-h)]"
                            style={{ '--console-h': consoleOpen ? `${layout.consoleHeight}px` : 'auto' }}
                        >
                            <div className="flex shrink-0 items-center justify-between border-b border-gray-100 px-2 text-sm">
                                <div className="flex">
                                    {[
                                        ['testcase', 'Testcase'],
                                        ['result', 'Test result'],
                                        ['console', 'Console'],
                                    ].map(([id, label]) => (
                                        <button
                                            key={id}
                                            type="button"
                                            onClick={() => { setConsoleTab(id); setConsoleOpen(true); }}
                                            className={`px-3 py-2 font-medium ${consoleOpen && consoleTab === id ? 'border-b-2 border-indigo-600 text-indigo-700' : 'text-gray-500 hover:text-gray-800'}`}
                                        >
                                            {label}
                                        </button>
                                    ))}
                                </div>
                                <button type="button" onClick={() => setConsoleOpen((v) => !v)} className="rounded px-2 py-1 text-xs text-gray-500 hover:bg-gray-100">
                                    {consoleOpen ? 'Hide' : 'Show'}
                                </button>
                            </div>
                            {consoleOpen && (
                                <div className="min-h-[8rem] flex-1 overflow-y-auto p-3">
                                    {consoleTab === 'testcase' && (
                                        <Testcases problem={problem} cases={cases} setCases={setCases} active={activeInput} setActive={setActiveInput} />
                                    )}
                                    {consoleTab === 'result' && (
                                        busy ? (
                                            <p className="text-sm text-gray-600">{progress ?? (busy === 'submit' ? 'Running all tests...' : 'Running your test cases...')}</p>
                                        ) : result ? (
                                            <Results result={result} verdict={verdict} activeCase={activeCase} setActiveCase={setActiveCase} />
                                        ) : (
                                            <p className="text-sm text-gray-500">
                                                <strong className="font-medium text-gray-700">Run</strong> checks the cases on the Testcase tab, including any you add.{' '}
                                                <strong className="font-medium text-gray-700">Submit</strong> runs all {problem.samples.length + problem.hidden_count} tests and records your result.
                                                The first run of a language downloads its runtime once{language === 'cpp' ? ' (C++ is the largest, about 20 MB)' : language === 'java' ? ' (Java is about 7 MB)' : ''}.
                                            </p>
                                        )
                                    )}
                                    {consoleTab === 'console' && <ConsoleOutput result={result} busy={busy} />}
                                </div>
                            )}
                        </div>
                    </section>
                </div>
            </div>
        </AuthenticatedLayout>
    );
}

function ToolButton({ children, ...props }) {
    return (
        <button type="button" className="rounded-md px-2 py-1 text-sm text-gray-500 hover:bg-gray-100 hover:text-gray-800" {...props}>
            {children}
        </button>
    );
}

function Description({ problem, solved, showHints, setShowHints }) {
    return (
        <div className="space-y-5">
            <div>
                <h1 className="text-xl font-semibold text-gray-900">{problem.title}</h1>
                <div className="mt-2 flex flex-wrap items-center gap-2">
                    <Badge tone={DIFF_TONE[problem.difficulty]}>{DIFFICULTY[problem.difficulty]}</Badge>
                    {solved && <Badge tone="green">Solved</Badge>}
                    {problem.pattern_label && (
                        <Link href={route('dsa.index', { pattern: problem.pattern })} className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 dark:bg-indigo-500/15 dark:text-indigo-300">
                            {problem.pattern_label}
                        </Link>
                    )}
                </div>
                {problem.companies.length > 0 && (
                    <div className="mt-2 text-xs text-gray-500">
                        Reported at <span className="text-gray-700">{problem.companies.join(' · ')}</span>
                    </div>
                )}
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
                {problem.topics.map((t) => <Badge key={t}>{t.replaceAll('-', ' ')}</Badge>)}
            </div>
        </div>
    );
}

function Submissions({ submissions, languages }) {
    if (submissions.length === 0) {
        return <p className="text-sm text-gray-500">No submissions yet. Submit runs every test, including hidden ones.</p>;
    }
    return (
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
    );
}

function Testcases({ problem, cases, setCases, active, setActive }) {
    const current = cases[active] ?? cases[0];
    const update = (input) => setCases(cases.map((c, i) => (i === active ? { ...c, input, custom: c.custom || input !== c.original } : c)));
    const add = () => {
        setCases([...cases, { id: `new-${Date.now()}`, input: current?.input ?? '', custom: true }]);
        setActive(cases.length);
    };
    const remove = (i) => {
        setCases(cases.filter((_, j) => j !== i));
        setActive(Math.max(0, Math.min(active, cases.length - 2)));
    };
    const restore = () => {
        setCases(problem.samples.map((s) => ({ ...s, custom: false })));
        setActive(0);
    };

    // Remember each sample's original input so editing one turns it into a custom case.
    useEffect(() => {
        setCases((cs) => cs.map((c) => (c.original === undefined && !c.custom ? { ...c, original: c.input } : c)));
    }, [setCases]);

    return (
        <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-1">
                {cases.map((c, i) => (
                    <span key={c.id} className="inline-flex items-center">
                        <button
                            type="button"
                            onClick={() => setActive(i)}
                            className={`rounded-md px-2.5 py-1 text-xs font-medium ${i === active ? 'bg-gray-900 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
                        >
                            Case {i + 1}{c.custom ? ' *' : ''}
                        </button>
                        {cases.length > 1 && i === active && (
                            <button type="button" onClick={() => remove(i)} className="ml-0.5 px-1 text-xs text-gray-400 hover:text-rose-600" title="Remove this case">x</button>
                        )}
                    </span>
                ))}
                <button type="button" onClick={add} className="rounded-md px-2 py-1 text-xs font-medium text-indigo-600 hover:bg-indigo-50" title="Add a test case of your own">+ Add</button>
                <button type="button" onClick={restore} className="ml-auto text-xs text-gray-500 hover:text-gray-800">Restore examples</button>
            </div>
            {current && (
                <>
                    <label className="block text-xs font-medium text-gray-500">
                        Input {problem.runner.mode === 'function' ? '(JSON array of arguments)' : '(stdin)'}
                        <textarea
                            value={current.input}
                            onChange={(e) => update(e.target.value)}
                            rows={3}
                            spellCheck={false}
                            className="mt-1 block w-full rounded-md border-gray-300 font-mono text-xs"
                        />
                    </label>
                    {current.custom ? (
                        <p className="text-xs text-gray-500">Your own case: Run shows what your code returns, with no expected answer to compare.</p>
                    ) : (
                        <div className="text-xs">
                            <div className="font-medium text-gray-500">Expected</div>
                            <pre className="mt-1 whitespace-pre-wrap break-all rounded-md bg-gray-50 p-2 font-mono text-gray-800">{current.expected}</pre>
                        </div>
                    )}
                </>
            )}
        </div>
    );
}

function Results({ result, verdict, activeCase, setActiveCase }) {
    const tests = result.testResults ?? [];
    const current = tests[activeCase];
    const errorText = result.compile_output || (tests.length === 0 ? result.stderr : '');
    const toneText = { green: 'text-emerald-700', rose: 'text-rose-700', amber: 'text-amber-700', gray: 'text-gray-700' };
    const graded = result.kind === 'submit' ? result.total : result.graded;
    const passed = result.kind === 'submit' ? result.passed : result.gradedPassed;

    return (
        <div className="space-y-3">
            <div className="flex flex-wrap items-baseline gap-3">
                <span className={`text-lg font-semibold ${toneText[verdict.tone]}`}>{verdict.label}</span>
                {graded > 0 && (
                    <span className="text-sm tabular-nums text-gray-500">
                        {passed} / {graded} tests passed{result.runtime != null ? ` · ${result.runtime} ms` : ''}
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
                                <span className={`h-1.5 w-1.5 rounded-full ${t.custom && t.passed ? 'bg-indigo-400' : t.passed ? 'bg-emerald-500' : t.status === 'skipped' ? 'bg-gray-400' : 'bg-rose-500'}`} />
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
    const showOutput = ['passed', 'wrong_answer'].includes(test.status);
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
            {!hidden && showOutput && row(test.custom ? 'Output' : 'Your output', test.actual || '(nothing)', test.passed ? 'text-gray-800' : 'text-rose-700')}
            {!hidden && !test.custom && row('Expected', test.expected)}
            {row('Printed output', test.stdout)}
            {row('Error', test.stderr, 'text-rose-700')}
            <div className="text-xs text-gray-500">
                {test.custom && test.passed ? 'your own case' : test.status.replaceAll('_', ' ')}
                {test.timeMs != null ? ` · ${Math.round(test.timeMs)} ms` : ''}
            </div>
        </div>
    );
}

function ConsoleOutput({ result, busy }) {
    if (busy) return <p className="text-sm text-gray-500">Running...</p>;
    if (!result) return <p className="text-sm text-gray-500">Anything your code prints (print, console.log, cout, System.out) shows here after a run.</p>;
    const lines = (result.testResults ?? []).filter((t) => t.stdout || t.stderr);
    const top = [result.compile_output, result.testResults?.length ? '' : result.stderr].filter(Boolean).join('\n');
    if (!lines.length && !top) return <p className="text-sm text-gray-500">Your code didn't print anything.</p>;
    return (
        <pre className="whitespace-pre-wrap break-all font-mono text-xs leading-5 text-gray-800">
            {top && <span className="text-rose-700">{top}{'\n'}</span>}
            {lines.map((t) => (
                <span key={t.id}>
                    <span className="text-gray-400">{`── case ${result.testResults.indexOf(t) + 1} ──\n`}</span>
                    {t.stdout}{t.stdout && !t.stdout.endsWith('\n') ? '\n' : ''}
                    {t.stderr && <span className="text-rose-700">{t.stderr}{'\n'}</span>}
                </span>
            ))}
        </pre>
    );
}

// A short text version of the last run for the tutor: the verdict and the first failing test.
function resultSummary(result) {
    if (!result) return null;
    const lines = [`Verdict: ${result.status} (${result.passed ?? 0}/${result.total ?? 0} tests passed)`];
    const failed = (result.testResults ?? []).find((t) => !t.passed);
    if (failed) {
        if (failed.input && failed.input !== '(hidden)') lines.push(`Input: ${String(failed.input).slice(0, 400)}`);
        if (failed.expected !== undefined) lines.push(`Expected: ${String(failed.expected).slice(0, 300)}`);
        if (failed.actual !== undefined) lines.push(`Got: ${String(failed.actual).slice(0, 300)}`);
        if (failed.stderr) lines.push(`Error: ${String(failed.stderr).slice(0, 600)}`);
    }
    const err = result.compile_output || result.stderr;
    if (err && !failed?.stderr) lines.push(`Error: ${String(err).slice(0, 600)}`);
    return lines.join('\n');
}
