import Markdown from '@/Components/Content/Markdown';
import { Badge, Card, DIFFICULTY, Header, McqOptions, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, router, usePage } from '@inertiajs/react';
import { useState } from 'react';

export default function Take({ assessmentId, question, progress }) {
    const { flash } = usePage().props;
    const [selected, setSelected] = useState(null);
    // The question just answered, kept so we can show feedback before moving on.
    const [answered, setAnswered] = useState(null);
    const [submitting, setSubmitting] = useState(false);

    const feedback = answered && flash?.feedback?.question_id === answered.question.id ? flash.feedback : null;
    const shown = answered ? answered.question : question;
    const pct = Math.round((progress.answered / progress.total) * 100);

    const submit = () => {
        const snapshot = { question, selected };
        setSubmitting(true);
        router.post(
            route('assessment.answer', assessmentId),
            { question_id: question.id, selected_index: selected },
            {
                preserveScroll: true,
                onSuccess: () => setAnswered(snapshot),
                onFinish: () => setSubmitting(false),
            },
        );
    };

    const next = () => {
        setAnswered(null);
        setSelected(null);
    };

    return (
        <AuthenticatedLayout header={<Header title="Skill assessment" subtitle="Answer honestly rather than guessing: a lucky guess hides a gap from your plan." />}>
            <Head title="Skill assessment" />
            <PageShell narrow>
                <div>
                    <div className="flex justify-between text-xs text-gray-500">
                        <span>{progress.answered} of about {progress.total} answered</span>
                        <button
                            className="hover:text-gray-700"
                            onClick={() => router.post(route('assessment.finish', assessmentId))}
                        >
                            Finish early and see results
                        </button>
                    </div>
                    <div className="mt-1 h-1.5 w-full rounded-full bg-gray-200">
                        <div className="h-full rounded-full bg-indigo-600 transition-all" style={{ width: `${pct}%` }} />
                    </div>
                </div>

                <Card>
                    <div className="flex items-center gap-2">
                        <Badge tone="indigo">{shown.track}</Badge>
                        <Badge>{DIFFICULTY[shown.difficulty]}</Badge>
                    </div>
                    <Markdown className="mt-4 text-lg font-medium prose-p:text-gray-900 dark:prose-p:text-gray-100">{shown.prompt}</Markdown>
                    <div className="mt-5">
                        <McqOptions
                            options={shown.options}
                            selected={answered ? answered.selected : selected}
                            onSelect={setSelected}
                            correctIndex={feedback ? feedback.answer_index : null}
                            disabled={!!answered || submitting}
                        />
                    </div>

                    {feedback ? (
                        <div className="mt-5 space-y-4">
                            <div
                                className={`rounded-lg p-4 text-sm ${
                                    feedback.is_correct ? 'bg-emerald-50 text-emerald-800' : 'bg-rose-50 text-rose-800'
                                }`}
                            >
                                <div className="font-semibold">{feedback.is_correct ? 'Correct' : 'Not quite'}</div>
                                {feedback.explanation && <p className="mt-1">{feedback.explanation}</p>}
                            </div>
                            <div className="flex justify-end">
                                <button
                                    onClick={next}
                                    className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500"
                                >
                                    Next question
                                </button>
                            </div>
                        </div>
                    ) : (
                        <div className="mt-5 flex justify-end">
                            <button
                                onClick={submit}
                                disabled={selected === null || submitting}
                                className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                            >
                                Submit answer
                            </button>
                        </div>
                    )}
                </Card>
            </PageShell>
        </AuthenticatedLayout>
    );
}
