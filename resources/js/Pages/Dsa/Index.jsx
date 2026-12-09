import { Badge, Card, DIFFICULTY, Header, PageShell } from '@/Components/Learning/ui';
import { VERDICTS } from '@/Components/Dsa/runner';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link } from '@inertiajs/react';
import { useEffect, useMemo, useState } from 'react';

const DIFF_TONE = { 1: 'green', 2: 'amber', 3: 'rose' };
const DIFF_BAR = { 1: 'bg-emerald-500', 2: 'bg-amber-500', 3: 'bg-rose-500' };
const OTHER = '_other';
const anchor = (key) => `pattern-${key}`;

export default function Index({ problems, patterns, guides = {}, tracks, focus, stats, recent }) {
    const trackOf = (p) => patterns[p.pattern]?.track ?? 'dsa';
    const [track, setTrack] = useState(() => focus.track ?? patterns[focus.pattern]?.track ?? 'dsa');
    const [query, setQuery] = useState('');
    const [difficulty, setDifficulty] = useState('');
    const [company, setCompany] = useState('');
    const [status, setStatus] = useState('');

    const companies = useMemo(() => {
        const counts = {};
        problems.forEach((p) => p.companies.forEach((c) => (counts[c] = (counts[c] ?? 0) + 1)));
        return Object.entries(counts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    }, [problems]);

    const filtering = Boolean(query || difficulty || company || status);
    const shown = useMemo(() => {
        const q = query.trim().toLowerCase();
        return problems.filter(
            (p) =>
                trackOf(p) === track &&
                (!q || p.title.toLowerCase().includes(q)) &&
                (!difficulty || String(p.difficulty) === difficulty) &&
                (!company || p.companies.includes(company)) &&
                (!status || p.status === status),
        );
    }, [problems, track, query, difficulty, company, status]);

    // Pattern sections in roadmap order, each with its progress over all its problems (not just the filtered ones).
    const sections = useMemo(() => {
        const keys = [...Object.keys(patterns).filter((k) => patterns[k].track === track), ...(track === 'dsa' ? [OTHER] : [])];
        return keys
            .map((key) => {
                const all = problems.filter((p) => (key === OTHER ? !patterns[p.pattern] : p.pattern === key) && trackOf(p) === track);
                return {
                    key,
                    label: key === OTHER ? 'Other problems' : patterns[key].label,
                    blurb: key === OTHER ? '' : patterns[key].blurb,
                    total: all.length,
                    solved: all.filter((p) => p.status === 'solved').length,
                    rows: shown.filter((p) => all.includes(p)),
                };
            })
            .filter((s) => s.total > 0);
    }, [patterns, problems, shown, track]);

    const trackCounts = Object.fromEntries(Object.keys(tracks).map((t) => [t, problems.filter((p) => trackOf(p) === t)]));
    const nextUp = problems.find((p) => trackOf(p) === track && p.status !== 'solved');

    useEffect(() => {
        if (focus.pattern) document.getElementById(anchor(focus.pattern))?.scrollIntoView({ block: 'start' });
    }, []);

    return (
        <AuthenticatedLayout
            header={<Header title="Coding practice" subtitle="Problems grouped by the pattern they teach, plus ML coding rounds. Code runs right in your browser." />}
        >
            <Head title="Coding practice" />
            <PageShell>
                <div className="grid gap-6 lg:grid-cols-3">
                    <Card className="lg:col-span-2">
                        <div className="flex flex-wrap items-end justify-between gap-4">
                            <div>
                                <div className="text-sm text-gray-500">Solved</div>
                                <div className="text-3xl font-semibold tabular-nums text-gray-900">
                                    {stats.solved}
                                    <span className="text-lg font-normal text-gray-400"> / {stats.total}</span>
                                </div>
                                <div className="mt-1 text-xs text-gray-500">Active on {stats.active_days} of the last 30 days</div>
                            </div>
                            {nextUp && (
                                <Link href={route('dsa.show', nextUp.slug)} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
                                    {trackCounts[track].some((p) => p.status === 'solved') ? 'Next problem' : 'Start with'}: {nextUp.title}
                                </Link>
                            )}
                        </div>
                        <div className="mt-5 grid gap-4 sm:grid-cols-3">
                            {[1, 2, 3].map((d) => {
                                const s = stats.by_difficulty[d];
                                const pct = s.total ? Math.round((100 * s.solved) / s.total) : 0;
                                return (
                                    <div key={d}>
                                        <div className="flex justify-between text-sm">
                                            <span className="font-medium text-gray-800">{DIFFICULTY[d]}</span>
                                            <span className="tabular-nums text-gray-500">{s.solved} / {s.total}</span>
                                        </div>
                                        <div className="mt-1 h-2 overflow-hidden rounded-full bg-gray-100">
                                            <div className={`h-full rounded-full ${DIFF_BAR[d]}`} style={{ width: `${pct}%` }} />
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </Card>

                    <Card>
                        <h3 className="text-sm font-semibold text-gray-900">Recent submissions</h3>
                        {recent.length === 0 ? (
                            <p className="mt-3 text-sm text-gray-500">Nothing yet. Your submissions will show here.</p>
                        ) : (
                            <ul className="mt-3 divide-y divide-gray-100 text-sm">
                                {recent.map((s) => (
                                    <li key={s.id} className="flex items-center justify-between gap-2 py-2">
                                        <Link href={route('dsa.show', s.problem.slug)} className="truncate text-gray-800 hover:text-indigo-600">
                                            {s.problem.title}
                                        </Link>
                                        <Badge tone={VERDICTS[s.status]?.tone ?? 'gray'}>{VERDICTS[s.status]?.label ?? s.status}</Badge>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </Card>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="inline-flex rounded-lg border border-gray-200 bg-white p-1 shadow-sm">
                        {Object.entries(tracks).map(([key, label]) => {
                            const list = trackCounts[key];
                            const active = key === track;
                            return (
                                <button
                                    key={key}
                                    type="button"
                                    onClick={() => setTrack(key)}
                                    className={`rounded-md px-4 py-1.5 text-sm font-medium transition ${active ? 'bg-indigo-600 text-white shadow-sm' : 'text-gray-600 hover:text-gray-900'}`}
                                >
                                    {label}
                                    <span className={`ml-2 text-xs tabular-nums ${active ? 'text-indigo-100' : 'text-gray-400'}`}>
                                        {list.filter((p) => p.status === 'solved').length}/{list.length}
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                    <div className="flex flex-wrap gap-2">
                        <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search problems" className="w-full rounded-md border-gray-300 text-sm sm:w-56" />
                        <select value={difficulty} onChange={(e) => setDifficulty(e.target.value)} className="rounded-md border-gray-300 text-sm">
                            <option value="">All difficulties</option>
                            {[1, 2, 3].map((d) => <option key={d} value={d}>{DIFFICULTY[d]}</option>)}
                        </select>
                        {companies.length > 0 && (
                            <select value={company} onChange={(e) => setCompany(e.target.value)} className="rounded-md border-gray-300 text-sm">
                                <option value="">All companies</option>
                                {companies.map(([c, n]) => <option key={c} value={c}>{c} ({n})</option>)}
                            </select>
                        )}
                        <select value={status} onChange={(e) => setStatus(e.target.value)} className="rounded-md border-gray-300 text-sm">
                            <option value="">Any status</option>
                            <option value="todo">Not started</option>
                            <option value="attempted">Attempted</option>
                            <option value="solved">Solved</option>
                        </select>
                    </div>
                </div>

                {track === 'ml' && (
                    <p className="-mt-2 text-sm text-gray-500">
                        ML coding rounds ask you to implement the maths yourself, with no NumPy or PyTorch. Float answers within 1e-6 are accepted.
                    </p>
                )}

                <div className="grid gap-6 lg:grid-cols-[16.5rem_1fr]">
                    <nav className="hidden lg:block">
                        <div className="sticky top-6 space-y-1 rounded-xl border border-gray-200 bg-white p-3 shadow-sm">
                            <div className="px-2 pb-1 text-xs font-semibold uppercase tracking-wide text-gray-400">Roadmap</div>
                            {sections.map((s, i) => {
                                const done = s.total > 0 && s.solved === s.total;
                                return (
                                    <a key={s.key} href={`#${anchor(s.key)}`} className="group flex items-center gap-2 rounded-md px-2 py-1.5 text-sm hover:bg-gray-50">
                                        <span className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-semibold ${done ? 'bg-emerald-500 text-white' : 'bg-gray-100 text-gray-500'}`}>
                                            {done ? '✓' : i + 1}
                                        </span>
                                        <span className="min-w-0 flex-1 truncate text-gray-700 group-hover:text-gray-900">{s.label}</span>
                                        <span className="text-xs tabular-nums text-gray-400">{s.solved}/{s.total}</span>
                                    </a>
                                );
                            })}
                        </div>
                    </nav>

                    <div className="space-y-4">
                        {sections.map((s) => (
                            <PatternSection key={s.key} section={s} guide={guides[s.key]} highlight={focus.pattern === s.key} filtering={filtering} />
                        ))}
                        {filtering && shown.length === 0 && (
                            <Card className="text-center text-sm text-gray-500">No problems match these filters.</Card>
                        )}
                    </div>
                </div>
            </PageShell>
        </AuthenticatedLayout>
    );
}

function PatternSection({ section, guide, highlight, filtering }) {
    const [open, setOpen] = useState(true);
    if (filtering && section.rows.length === 0) return null;
    const pct = section.total ? Math.round((100 * section.solved) / section.total) : 0;

    return (
        <section id={anchor(section.key)} className={`scroll-mt-6 overflow-hidden rounded-xl border bg-white shadow-sm ${highlight ? 'border-indigo-400 ring-2 ring-indigo-100 dark:ring-indigo-500/20' : 'border-gray-200'}`}>
            <button type="button" onClick={() => setOpen(!open)} className="flex w-full items-center gap-4 px-5 py-4 text-left hover:bg-gray-50">
                <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                        <h3 className="font-semibold text-gray-900">{section.label}</h3>
                        <span className="text-xs tabular-nums text-gray-500">{section.solved} / {section.total}</span>
                    </div>
                    {section.blurb && <p className="mt-0.5 truncate text-sm text-gray-500">{section.blurb}</p>}
                </div>
                <div className="hidden w-32 sm:block">
                    <div className="h-1.5 overflow-hidden rounded-full bg-gray-100">
                        <div className="h-full rounded-full bg-emerald-500" style={{ width: `${pct}%` }} />
                    </div>
                </div>
                <svg viewBox="0 0 20 20" fill="currentColor" className={`h-5 w-5 text-gray-400 transition ${open ? 'rotate-180' : ''}`}>
                    <path fillRule="evenodd" d="M5.23 7.21a.75.75 0 011.06.02L10 11.06l3.71-3.83a.75.75 0 111.08 1.04l-4.25 4.39a.75.75 0 01-1.08 0L5.21 8.27a.75.75 0 01.02-1.06z" clipRule="evenodd" />
                </svg>
            </button>
            {open && guide && (
                <a href={guide} className="flex items-center gap-2 border-t border-gray-100 bg-indigo-50/60 px-5 py-2.5 text-sm font-medium text-indigo-700 hover:bg-indigo-50 dark:bg-indigo-500/10 dark:text-indigo-300">
                    Read the free {section.label} pattern guide first →
                </a>
            )}
            {open && (
                <ul className="divide-y divide-gray-100 border-t border-gray-100">
                    {section.rows.map((p) => (
                        <li key={p.slug}>
                            <Link href={route('dsa.show', p.slug)} className="group flex items-center gap-4 px-5 py-3 text-sm hover:bg-gray-50">
                                <StatusIcon status={p.status} />
                                <span className="min-w-0 flex-1 truncate font-medium text-gray-900 group-hover:text-indigo-600">{p.title}</span>
                                <span className="hidden min-w-0 shrink truncate text-xs text-gray-400 md:block">
                                    {p.companies.slice(0, 3).join(' · ')}
                                    {p.companies.length > 3 && ` +${p.companies.length - 3}`}
                                </span>
                                <span className="w-16 shrink-0 text-right">
                                    <Badge tone={DIFF_TONE[p.difficulty]}>{DIFFICULTY[p.difficulty]}</Badge>
                                </span>
                            </Link>
                        </li>
                    ))}
                </ul>
            )}
        </section>
    );
}

function StatusIcon({ status }) {
    if (status === 'solved') {
        return (
            <span title="Solved" className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald-500 text-white">
                <svg viewBox="0 0 20 20" fill="currentColor" className="h-3.5 w-3.5"><path fillRule="evenodd" d="M16.7 5.3a1 1 0 010 1.4l-8 8a1 1 0 01-1.4 0l-4-4a1 1 0 111.4-1.4L8 12.6l7.3-7.3a1 1 0 011.4 0z" clipRule="evenodd" /></svg>
            </span>
        );
    }
    if (status === 'attempted') {
        return <span title="Attempted" className="block h-5 w-5 shrink-0 rounded-full border-2 border-amber-400" />;
    }
    return <span title="Not started" className="block h-5 w-5 shrink-0 rounded-full border-2 border-gray-200" />;
}
