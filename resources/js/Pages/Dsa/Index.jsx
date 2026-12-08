import { Badge, Card, DIFFICULTY, Header, PageShell } from '@/Components/Learning/ui';
import { VERDICTS } from '@/Components/Dsa/runner';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link } from '@inertiajs/react';
import { useMemo, useState } from 'react';

const DIFF_TONE = { 1: 'green', 2: 'amber', 3: 'rose' };
const DIFF_BAR = { 1: 'bg-emerald-500', 2: 'bg-amber-500', 3: 'bg-rose-500' };

export default function Index({ problems, topics, stats, recent }) {
    const [query, setQuery] = useState('');
    const [difficulty, setDifficulty] = useState('');
    const [topic, setTopic] = useState('');
    const [status, setStatus] = useState('');

    const shown = useMemo(() => {
        const q = query.trim().toLowerCase();
        return problems.filter(
            (p) =>
                (!q || p.title.toLowerCase().includes(q)) &&
                (!difficulty || String(p.difficulty) === difficulty) &&
                (!topic || p.topics.includes(topic)) &&
                (!status || p.status === status),
        );
    }, [problems, query, difficulty, topic, status]);

    const usedTopics = Object.entries(topics).filter(([key]) => problems.some((p) => p.topics.includes(key)));
    const nextUp = problems.find((p) => p.status !== 'solved');

    return (
        <AuthenticatedLayout
            header={<Header title="Coding practice" subtitle="Data structures and algorithms, run right in your browser. Pick a problem, write a solution, run the samples, then submit." />}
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
                                    {stats.solved ? 'Next problem' : 'Start with'}: {nextUp.title}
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

                <Card className="p-0">
                    <div className="flex flex-wrap gap-3 border-b border-gray-100 p-4">
                        <input
                            type="search"
                            value={query}
                            onChange={(e) => setQuery(e.target.value)}
                            placeholder="Search problems"
                            className="w-full rounded-md border-gray-300 text-sm sm:w-64"
                        />
                        <select value={difficulty} onChange={(e) => setDifficulty(e.target.value)} className="rounded-md border-gray-300 text-sm">
                            <option value="">All difficulties</option>
                            {[1, 2, 3].map((d) => <option key={d} value={d}>{DIFFICULTY[d]}</option>)}
                        </select>
                        <select value={topic} onChange={(e) => setTopic(e.target.value)} className="rounded-md border-gray-300 text-sm">
                            <option value="">All topics</option>
                            {usedTopics.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
                        </select>
                        <select value={status} onChange={(e) => setStatus(e.target.value)} className="rounded-md border-gray-300 text-sm">
                            <option value="">Any status</option>
                            <option value="todo">Not started</option>
                            <option value="attempted">Attempted</option>
                            <option value="solved">Solved</option>
                        </select>
                    </div>
                    <table className="w-full text-sm">
                        <thead className="bg-gray-50 text-left text-xs uppercase tracking-wide text-gray-500">
                            <tr>
                                <th className="w-10 px-4 py-2"><span className="sr-only">Status</span></th>
                                <th className="px-4 py-2">Problem</th>
                                <th className="hidden px-4 py-2 md:table-cell">Topics</th>
                                <th className="px-4 py-2">Difficulty</th>
                            </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-100">
                            {shown.map((p) => (
                                <tr key={p.slug} className="hover:bg-gray-50">
                                    <td className="px-4 py-3">
                                        <StatusIcon status={p.status} />
                                    </td>
                                    <td className="px-4 py-3">
                                        <Link href={route('dsa.show', p.slug)} className="font-medium text-gray-900 hover:text-indigo-600">
                                            {p.title}
                                        </Link>
                                    </td>
                                    <td className="hidden px-4 py-3 md:table-cell">
                                        <div className="flex flex-wrap gap-1">
                                            {p.topics.map((t) => <Badge key={t}>{topics[t] ?? t}</Badge>)}
                                        </div>
                                    </td>
                                    <td className="px-4 py-3">
                                        <Badge tone={DIFF_TONE[p.difficulty]}>{DIFFICULTY[p.difficulty]}</Badge>
                                    </td>
                                </tr>
                            ))}
                            {shown.length === 0 && (
                                <tr>
                                    <td colSpan={4} className="px-4 py-8 text-center text-gray-500">No problems match these filters.</td>
                                </tr>
                            )}
                        </tbody>
                    </table>
                </Card>
            </PageShell>
        </AuthenticatedLayout>
    );
}

function StatusIcon({ status }) {
    if (status === 'solved') {
        return (
            <span title="Solved" className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-500 text-white">
                <svg viewBox="0 0 20 20" fill="currentColor" className="h-3.5 w-3.5"><path fillRule="evenodd" d="M16.7 5.3a1 1 0 010 1.4l-8 8a1 1 0 01-1.4 0l-4-4a1 1 0 111.4-1.4L8 12.6l7.3-7.3a1 1 0 011.4 0z" clipRule="evenodd" /></svg>
            </span>
        );
    }
    if (status === 'attempted') {
        return <span title="Attempted" className="block h-5 w-5 rounded-full border-2 border-amber-400" />;
    }
    return <span title="Not started" className="block h-5 w-5 rounded-full border-2 border-gray-200" />;
}
