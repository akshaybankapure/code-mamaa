import { Badge, Card, Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, useForm } from '@inertiajs/react';

const ROUND_HINTS = {
    ml_concepts: 'Theory under pressure: bias-variance, optimisation, transformers.',
    ml_coding: 'Talk through how you would implement ML code and test it.',
    ml_system_design: 'Design an ML system end to end: framing, data, serving, monitoring.',
    llm_system_design: 'RAG, evaluation and fine-tuning decisions for LLM products.',
    stats_product_case: 'Probability, experiments and diagnosing product metrics.',
};

export default function Index({ rounds, selected, history }) {
    const { data, setData, post, processing } = useForm({ round_type: selected ?? Object.keys(rounds)[0] });

    return (
        <AuthenticatedLayout
            header={<Header title="Mock interviews" subtitle="Three questions, one follow-up each, then a rubric scorecard. The interviewer targets your weakest skills." />}
        >
            <Head title="Mock interviews" />
            <PageShell>
                <Card>
                    <form
                        onSubmit={(e) => {
                            e.preventDefault();
                            post(route('mocks.store'));
                        }}
                    >
                        <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
                            {Object.entries(rounds).map(([key, label]) => (
                                <button
                                    key={key}
                                    type="button"
                                    onClick={() => setData('round_type', key)}
                                    className={`rounded-lg border p-4 text-left transition ${
                                        data.round_type === key
                                            ? 'border-indigo-500 bg-indigo-50 ring-2 ring-indigo-200'
                                            : 'border-gray-200 hover:border-indigo-300'
                                    }`}
                                >
                                    <div className="font-medium text-gray-900">{label}</div>
                                    <div className="mt-1 text-xs text-gray-500">{ROUND_HINTS[key]}</div>
                                </button>
                            ))}
                        </div>
                        <div className="mt-5 flex items-center justify-between">
                            <p className="text-xs text-gray-500">Text only for now. Plan for about 20 minutes.</p>
                            <button
                                disabled={processing}
                                className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                            >
                                {processing ? 'Starting...' : 'Start interview'}
                            </button>
                        </div>
                    </form>
                </Card>

                <Card>
                    <h3 className="font-semibold text-gray-900">History</h3>
                    {history.length === 0 ? (
                        <p className="mt-2 text-sm text-gray-500">No mock interviews yet.</p>
                    ) : (
                        <ul className="mt-3 divide-y divide-gray-100 text-sm">
                            {history.map((m) => (
                                <li key={m.id} className="flex items-center justify-between py-2">
                                    <Link href={route('mocks.show', m.id)} className="text-indigo-600 hover:underline">
                                        {m.round}
                                    </Link>
                                    <span className="flex items-center gap-3 text-gray-600">
                                        {m.status === 'completed' ? (
                                            <span className="tabular-nums">{m.score}%</span>
                                        ) : (
                                            <Badge tone="amber">In progress</Badge>
                                        )}
                                        <span>{m.date}</span>
                                    </span>
                                </li>
                            ))}
                        </ul>
                    )}
                </Card>
            </PageShell>
        </AuthenticatedLayout>
    );
}
