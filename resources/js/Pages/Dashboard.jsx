import { Badge, Card, Header, Meter, PageShell } from '@/Components/Learning/ui';
import StreakCard from '@/Components/Learning/StreakCard';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, router } from '@inertiajs/react';

function daysUntil(date) {
    if (!date) return null;
    const diff = Math.ceil((new Date(date) - new Date()) / 86400000);
    return diff;
}

export default function Dashboard({ role, interviewDate, hasAssessment, inProgressAssessment, readiness, recentMocks, activity, dailyProblem }) {
    const days = daysUntil(interviewDate);

    return (
        <AuthenticatedLayout
            header={
                <Header
                    title={`Readiness for ${role}`}
                    subtitle={days !== null ? `Interview in ${days} day${days === 1 ? '' : 's'}` : 'No interview date set'}
                />
            }
        >
            <Head title="Dashboard" />
            <PageShell>
                {!hasAssessment ? (
                    <Card className="border-indigo-200 bg-indigo-50">
                        <h3 className="text-lg font-semibold text-gray-900">Start with a skill assessment</h3>
                        <p className="mt-1 max-w-2xl text-sm text-gray-700">
                            About 25 minutes of adaptive questions across the tracks that matter for {role}. We use it
                            to skip what you already know and build your plan around your real gaps.
                        </p>
                        <button
                            onClick={() =>
                                inProgressAssessment
                                    ? router.visit(route('assessment.show', inProgressAssessment))
                                    : router.post(route('assessment.start'))
                            }
                            className="mt-4 rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500"
                        >
                            {inProgressAssessment ? 'Resume assessment' : 'Start assessment'}
                        </button>
                    </Card>
                ) : null}

                <StreakCard activity={activity} dailyProblem={dailyProblem} nextLesson={readiness.next_actions.find((a) => a.kind === 'lesson')} />

                <div className="grid gap-6 lg:grid-cols-3">
                    <Card className="lg:col-span-1">
                        <div className="text-sm font-medium text-gray-500">Overall readiness</div>
                        <div className="mt-2 flex items-end gap-2">
                            <span className="text-5xl font-semibold tabular-nums text-gray-900">{readiness.overall}</span>
                            <span className="pb-2 text-gray-500">/ 100</span>
                        </div>
                        <div className="mt-2">
                            {readiness.ready ? (
                                <Badge tone="green">Ready: start applying</Badge>
                            ) : (
                                <Badge tone="amber">Target {readiness.threshold}</Badge>
                            )}
                        </div>
                        <dl className="mt-6 space-y-2 text-sm">
                            <div className="flex justify-between">
                                <dt className="text-gray-500">Skill mastery (70%)</dt>
                                <dd className="tabular-nums text-gray-900">{readiness.mastery}%</dd>
                            </div>
                            <div className="flex justify-between">
                                <dt className="text-gray-500">Mock interviews (30%)</dt>
                                <dd className="tabular-nums text-gray-900">{readiness.mocks}%</dd>
                            </div>
                        </dl>
                        <p className="mt-4 text-xs text-gray-500">
                            You need mock interviews to reach the target: knowing the material and performing under
                            interview conditions are different skills.
                        </p>
                    </Card>

                    <Card className="lg:col-span-2">
                        <h3 className="font-semibold text-gray-900">Do these next</h3>
                        <ol className="mt-4 space-y-3">
                            {readiness.next_actions.map((a, i) => (
                                <li key={i}>
                                    {a.kind === 'assessment' ? (
                                        <button
                                            onClick={() => router.post(route('assessment.start'))}
                                            className="flex w-full items-center justify-between rounded-lg border border-gray-200 px-4 py-3 text-left hover:border-indigo-400"
                                        >
                                            <ActionText action={a} index={i} />
                                        </button>
                                    ) : (
                                        <Link
                                            href={a.href}
                                            className="flex items-center justify-between rounded-lg border border-gray-200 px-4 py-3 hover:border-indigo-400"
                                        >
                                            <ActionText action={a} index={i} />
                                        </Link>
                                    )}
                                </li>
                            ))}
                        </ol>
                        {hasAssessment && (
                            <Link href={route('plan')} className="mt-4 inline-block text-sm font-medium text-indigo-600 hover:text-indigo-500">
                                See the full weekly plan →
                            </Link>
                        )}
                    </Card>
                </div>

                <div className="grid gap-6 lg:grid-cols-2">
                    <Card>
                        <h3 className="font-semibold text-gray-900">Tracks</h3>
                        <div className="mt-4 space-y-4">
                            {readiness.tracks.map((t) => (
                                <Meter
                                    key={t.slug}
                                    label={t.name}
                                    value={hasAssessment ? t.score : null}
                                    sublabel={`Interview weight ${t.weight}/5`}
                                />
                            ))}
                        </div>
                    </Card>
                    <Card>
                        <h3 className="font-semibold text-gray-900">Mock interview rounds</h3>
                        <div className="mt-4 space-y-4">
                            {Object.entries(readiness.rounds).map(([key, r]) => (
                                <Meter
                                    key={key}
                                    label={r.label}
                                    value={r.score}
                                    emptyLabel="Not tried"
                                    sublabel={r.count ? `Average of last ${r.count}` : 'Not tried yet'}
                                />
                            ))}
                        </div>
                        {recentMocks.length > 0 && (
                            <div className="mt-6 border-t border-gray-100 pt-4">
                                <div className="text-sm font-medium text-gray-500">Recent</div>
                                <ul className="mt-2 divide-y divide-gray-100 text-sm">
                                    {recentMocks.map((m) => (
                                        <li key={m.id} className="flex justify-between py-2">
                                            <Link href={route('mocks.show', m.id)} className="text-indigo-600 hover:underline">
                                                {m.round}
                                            </Link>
                                            <span className="tabular-nums text-gray-600">
                                                {m.score}% · {m.date}
                                            </span>
                                        </li>
                                    ))}
                                </ul>
                            </div>
                        )}
                    </Card>
                </div>
            </PageShell>
        </AuthenticatedLayout>
    );
}

function ActionText({ action, index }) {
    return (
        <>
            <span className="flex items-center gap-3">
                <span className="inline-flex h-7 w-7 items-center justify-center rounded-full bg-indigo-100 text-sm font-semibold text-indigo-700">
                    {index + 1}
                </span>
                <span>
                    <span className="block text-sm font-medium text-gray-900">{action.label}</span>
                    <span className="block text-xs text-gray-500">{action.detail}</span>
                </span>
            </span>
            <span className="text-gray-400">→</span>
        </>
    );
}
