import { Badge, Card, Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, router } from '@inertiajs/react';

const ACTION = {
    learn: { label: 'Learn', tone: 'rose', route: 'lessons.show' },
    practice: { label: 'Practise', tone: 'amber', route: 'practice.show' },
    refresh: { label: 'Refresh', tone: 'green', route: 'practice.show' },
};

export default function Plan({ role, hasAssessment, plan }) {
    const { summary, weeks, overflow } = plan;

    return (
        <AuthenticatedLayout
            header={
                <Header
                    title="Your weekly plan"
                    subtitle={`${role} · ${summary.weeks_available} week${summary.weeks_available === 1 ? '' : 's'} at ${summary.hours_per_week} h/week · recalculated after every session`}
                />
            }
        >
            <Head title="Plan" />
            <PageShell>
                {!hasAssessment && (
                    <Card className="border-amber-200 bg-amber-50 text-sm text-amber-900">
                        This plan assumes you know nothing yet. Take the assessment so it can skip what you already know.{' '}
                        <button onClick={() => router.post(route('assessment.start'))} className="font-semibold underline">
                            Start assessment
                        </button>
                    </Card>
                )}
                {summary.over_capacity && (
                    <Card className="border-rose-200 bg-rose-50 text-sm text-rose-900">
                        Your gaps need about {summary.total_hours} hours but your schedule has{' '}
                        {summary.weeks_available * summary.hours_per_week}. The plan front-loads the highest-impact skills;
                        consider more hours per week or a later interview date.{' '}
                        <Link href={route('onboarding.show')} className="font-semibold underline">
                            Adjust schedule
                        </Link>
                    </Card>
                )}
                {weeks.map((week) => (
                    <Card key={week.number}>
                        <div className="flex items-baseline justify-between">
                            <h3 className="font-semibold text-gray-900">
                                Week {week.number}{' '}
                                <span className="font-normal text-gray-500">· from {week.starts_on}</span>
                            </h3>
                            <span className="text-sm tabular-nums text-gray-500">{week.hours} h</span>
                        </div>
                        <ul className="mt-4 divide-y divide-gray-100">
                            {week.items.map((item) => <PlanItem key={item.skill.id} item={item} />)}
                        </ul>
                    </Card>
                ))}
                {overflow.length > 0 && (
                    <Card className="border-dashed">
                        <h3 className="font-semibold text-gray-900">If time allows</h3>
                        <p className="mt-1 text-sm text-gray-500">
                            These lower-priority skills do not fit before your interview at your current pace.
                        </p>
                        <ul className="mt-4 divide-y divide-gray-100">
                            {overflow.map((item) => <PlanItem key={item.skill.id} item={item} />)}
                        </ul>
                    </Card>
                )}
            </PageShell>
        </AuthenticatedLayout>
    );
}

function PlanItem({ item }) {
    const action = ACTION[item.action];
    return (
        <li className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
                <div className="flex items-center gap-2">
                    <Badge tone={action.tone}>{action.label}</Badge>
                    <span className="text-sm font-medium text-gray-900">{item.skill.name}</span>
                </div>
                <div className="mt-1 text-xs text-gray-500">
                    {item.track} · {item.mastery === null ? 'not assessed' : `mastery ${item.mastery}%`} · weight {item.weight}/5 · about {item.hours} h
                </div>
            </div>
            <div className="flex gap-2">
                <Link
                    href={route('lessons.show', item.skill.slug)}
                    className="rounded-md border border-gray-300 px-3 py-1.5 text-xs font-medium text-gray-700 hover:bg-gray-50"
                >
                    Lesson
                </Link>
                <Link
                    href={route('practice.show', item.skill.slug)}
                    className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                >
                    Practise
                </Link>
            </div>
        </li>
    );
}
