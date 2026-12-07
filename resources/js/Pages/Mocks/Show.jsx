import { Badge, Card, Header, PageShell, scoreColor } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, router, useForm } from '@inertiajs/react';
import { useEffect, useRef } from 'react';

export default function Show({ mock, messages }) {
    const done = mock.status === 'completed';
    const { data, setData, post, processing, reset, errors } = useForm({ answer: '' });
    const bottom = useRef(null);

    useEffect(() => {
        bottom.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages.length]);

    const answeredCount = messages.filter((m) => m.role === 'candidate').length;
    const currentQuestion = Math.min(mock.total_questions, Math.floor(answeredCount / 2) + 1);

    const submit = (e) => {
        e.preventDefault();
        post(route('mocks.reply', mock.id), { preserveScroll: true, onSuccess: () => reset('answer') });
    };

    return (
        <AuthenticatedLayout
            header={
                <Header
                    title={`Mock interview: ${mock.round}`}
                    subtitle={done ? `Completed · score ${mock.score}%` : `Question ${currentQuestion} of ${mock.total_questions}`}
                />
            }
        >
            <Head title="Mock interview" />
            <PageShell narrow>
                {done && mock.scorecard && <Scorecard mock={mock} />}

                <Card className="space-y-4">
                    {messages.map((m) => (
                        <div key={m.id} className={`flex ${m.role === 'candidate' ? 'justify-end' : 'justify-start'}`}>
                            <div
                                className={`max-w-[85%] whitespace-pre-line rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                                    m.role === 'candidate' ? 'bg-indigo-600 text-white' : 'bg-gray-100 text-gray-900'
                                }`}
                            >
                                {m.content}
                            </div>
                        </div>
                    ))}
                    <div ref={bottom} />
                </Card>

                {!done && (
                    <Card>
                        <form onSubmit={submit}>
                            <textarea
                                value={data.answer}
                                onChange={(e) => setData('answer', e.target.value)}
                                rows={6}
                                className="block w-full rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                                placeholder="Answer as you would out loud. Structure helps: state your approach, then go deeper."
                            />
                            {errors.answer && <p className="mt-1 text-sm text-rose-600">{errors.answer}</p>}
                            <div className="mt-3 flex items-center justify-between">
                                <button
                                    type="button"
                                    onClick={() => router.post(route('mocks.finish', mock.id))}
                                    className="text-sm text-gray-500 hover:text-gray-800"
                                >
                                    End interview and get scorecard
                                </button>
                                <button
                                    disabled={processing || data.answer.trim().length < 2}
                                    className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                                >
                                    {processing ? 'Sending...' : 'Send answer'}
                                </button>
                            </div>
                        </form>
                    </Card>
                )}
            </PageShell>
        </AuthenticatedLayout>
    );
}

function Scorecard({ mock }) {
    return (
        <Card>
            <div className="flex items-center gap-4">
                <div className={`flex h-16 w-16 items-center justify-center rounded-full text-xl font-semibold text-white ${scoreColor(mock.score)}`}>
                    {mock.score}
                </div>
                <div>
                    <h3 className="font-semibold text-gray-900">Scorecard</h3>
                    <p className="text-sm text-gray-600">{mock.scorecard.verdict}</p>
                </div>
            </div>
            <div className="mt-6 space-y-5">
                {mock.scorecard.items.map((item, i) => (
                    <div key={i} className="border-t border-gray-100 pt-4">
                        <div className="flex items-start justify-between gap-4">
                            <div>
                                <Badge tone="indigo">{item.skill}</Badge>
                                <p className="mt-2 text-sm font-medium text-gray-900">{item.question}</p>
                            </div>
                            <span className="shrink-0 text-lg font-semibold tabular-nums text-gray-900">{item.score}%</span>
                        </div>
                        {item.comment && <p className="mt-2 text-sm text-gray-600">{item.comment}</p>}
                        {item.missed?.length > 0 && (
                            <ul className="ml-5 mt-2 list-disc text-sm text-rose-700">
                                {item.missed.map((p) => <li key={p}>{p}</li>)}
                            </ul>
                        )}
                    </div>
                ))}
            </div>
            <div className="mt-6 flex justify-between text-sm">
                <Link href={route('dashboard')} className="text-gray-600 hover:text-gray-900">Back to dashboard</Link>
                <Link href={route('mocks.index')} className="font-medium text-indigo-600 hover:text-indigo-500">Start another round</Link>
            </div>
        </Card>
    );
}
