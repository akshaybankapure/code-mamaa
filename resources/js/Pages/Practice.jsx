import Markdown from '@/Components/Content/Markdown';
import { Badge, Card, DIFFICULTY, ExplanationFeedback, Header, McqOptions, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, useForm, usePage } from '@inertiajs/react';

export default function Practice(props) {
    return <PracticeBody key={props.question.id} {...props} />;
}

function PracticeBody({ skill, mastery, question }) {
    const { flash } = usePage().props;
    const feedback = flash?.feedback?.question_id === question.id ? flash.feedback : null;
    const isMcq = question.type === 'mcq';

    const { data, setData, post, processing, errors } = useForm({
        question_id: question.id,
        source: 'practice',
        selected_index: null,
        answer: '',
    });

    const submit = (e) => {
        e.preventDefault();
        post(route('practice.store'), { preserveScroll: true });
    };

    const canSubmit = isMcq ? data.selected_index !== null : data.answer.trim().length >= 3;

    return (
        <AuthenticatedLayout header={<Header title={`Practise: ${skill.name}`} subtitle={`${skill.track} · mastery ${feedback?.mastery ?? mastery}%`} />}>
            <Head title={`Practise ${skill.name}`} />
            <PageShell narrow>
                <Card>
                    <div className="flex items-center gap-2">
                        <Badge tone="indigo">{isMcq ? 'Multiple choice' : 'Explain it'}</Badge>
                        <Badge>{DIFFICULTY[question.difficulty]}</Badge>
                    </div>
                    <Markdown className="mt-4 text-lg font-medium prose-p:text-gray-900 dark:prose-p:text-gray-100">{question.prompt}</Markdown>
                    <form onSubmit={submit} className="mt-5">
                        {isMcq ? (
                            <McqOptions
                                options={question.options}
                                selected={data.selected_index}
                                onSelect={(i) => setData('selected_index', i)}
                                correctIndex={feedback ? feedback.answer_index : null}
                                disabled={!!feedback}
                            />
                        ) : (
                            <textarea
                                value={data.answer}
                                onChange={(e) => setData('answer', e.target.value)}
                                rows={8}
                                disabled={!!feedback}
                                className="block w-full rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                                placeholder="Answer as you would out loud in an interview..."
                            />
                        )}
                        {(errors.answer || errors.selected_index) && (
                            <p className="mt-1 text-sm text-rose-600">{errors.answer || errors.selected_index}</p>
                        )}
                        {!feedback && (
                            <div className="mt-4 flex justify-end">
                                <button
                                    disabled={processing || !canSubmit}
                                    className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                                >
                                    {processing ? 'Checking...' : 'Submit'}
                                </button>
                            </div>
                        )}
                    </form>

                    {feedback && (
                        <div className="mt-5 space-y-4">
                            {isMcq ? (
                                <div className={`rounded-lg p-4 text-sm ${feedback.is_correct ? 'bg-emerald-50 text-emerald-800' : 'bg-rose-50 text-rose-800'}`}>
                                    <div className="font-semibold">{feedback.is_correct ? 'Correct' : 'Not quite'} · mastery now {feedback.mastery}%</div>
                                    {feedback.comment && <p className="mt-1">{feedback.comment}</p>}
                                </div>
                            ) : (
                                <ExplanationFeedback feedback={feedback} />
                            )}
                            <div className="flex justify-end">
                                <Link
                                    href={route('practice.show', skill.slug)}
                                    className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500"
                                >
                                    Next question
                                </Link>
                            </div>
                        </div>
                    )}
                </Card>
                <div className="flex justify-between text-sm">
                    <Link href={route('plan')} className="text-gray-600 hover:text-gray-900">← Back to plan</Link>
                    <Link href={route('lessons.show', skill.slug)} className="font-medium text-indigo-600 hover:text-indigo-500">
                        Read the lesson
                    </Link>
                </div>
            </PageShell>
        </AuthenticatedLayout>
    );
}
