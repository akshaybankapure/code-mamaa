import { Card, Header, Meter, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link } from '@inertiajs/react';

export default function Result({ role, correct, answered, tracks }) {
    return (
        <AuthenticatedLayout header={<Header title="Your skill map" subtitle={`${role} · ${correct} of ${answered} correct`} />}>
            <Head title="Skill map" />
            <PageShell>
                <Card className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
                    <p className="text-sm text-gray-700">
                        Skills at 80% or more get a quick refresher only. Everything else is in your plan, weakest and most
                        interview-relevant first.
                    </p>
                    <Link
                        href={route('plan')}
                        className="shrink-0 rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500"
                    >
                        See my plan
                    </Link>
                </Card>
                <div className="grid gap-6 md:grid-cols-2">
                    {tracks.map((t) => (
                        <Card key={t.name}>
                            <h3 className="font-semibold text-gray-900">{t.name}</h3>
                            <div className="mt-4 space-y-4">
                                {t.skills.map((s) => (
                                    <Meter key={s.slug} label={s.name} value={s.mastery} sublabel={`Interview weight ${s.weight}/5`} />
                                ))}
                            </div>
                        </Card>
                    ))}
                </div>
            </PageShell>
        </AuthenticatedLayout>
    );
}
