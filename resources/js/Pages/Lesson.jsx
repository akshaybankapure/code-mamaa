import { Badge, Card, ExplanationFeedback, Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, useForm, usePage } from '@inertiajs/react';

export default function Lesson(props) {
    return <LessonBody key={props.check?.id ?? 0} {...props} />;
}

function LessonBody({ skill, mastery, lesson, check }) {
    const { flash } = usePage().props;
    const feedback = check && flash?.feedback?.question_id === check.id ? flash.feedback : null;
    const { data, setData, post, processing, errors } = useForm({
        question_id: check?.id,
        source: 'lesson_check',
        answer: '',
    });

    return (
        <AuthenticatedLayout header={<Header title={lesson.title} subtitle={`${skill.track} · about ${lesson.minutes} minutes`} />}>
            <Head title={skill.name} />
            <PageShell narrow>
                <Card>
                    <div className="flex items-center gap-2">
                        <Badge tone="indigo">{skill.name}</Badge>
                        <Badge>{mastery === null || mastery === undefined ? 'Not assessed' : `Mastery ${mastery}%`}</Badge>
                    </div>
                    <h3 className="mt-5 text-sm font-semibold uppercase tracking-wide text-gray-500">Intuition</h3>
                    {lesson.intuition.split('\n\n').map((p, i) => (
                        <p key={i} className="mt-2 leading-relaxed text-gray-800">{p}</p>
                    ))}
                    <h3 className="mt-6 text-sm font-semibold uppercase tracking-wide text-gray-500">Key points</h3>
                    <ul className="ml-5 mt-2 list-disc space-y-1.5 text-gray-800">
                        {lesson.key_points.map((p) => <li key={p}>{p}</li>)}
                    </ul>
                    <div className="mt-6 rounded-lg bg-indigo-50 p-4">
                        <h3 className="text-sm font-semibold text-indigo-900">How interviewers ask this</h3>
                        <p className="mt-1 text-sm text-indigo-900">{lesson.interview_angle}</p>
                    </div>
                </Card>

                {check && (
                    <Card>
                        <h3 className="font-semibold text-gray-900">Explain it back</h3>
                        <p className="mt-1 text-sm text-gray-500">Answer as you would out loud in an interview. You will get rubric-based feedback.</p>
                        <p className="mt-4 font-medium text-gray-900">{check.prompt}</p>
                        <form
                            onSubmit={(e) => {
                                e.preventDefault();
                                post(route('practice.store'), { preserveScroll: true });
                            }}
                        >
                            <textarea
                                value={data.answer}
                                onChange={(e) => setData('answer', e.target.value)}
                                rows={7}
                                className="mt-3 block w-full rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                                placeholder="Type your explanation..."
                            />
                            {errors.answer && <p className="mt-1 text-sm text-rose-600">{errors.answer}</p>}
                            <div className="mt-3 flex justify-end">
                                <button
                                    disabled={processing || data.answer.trim().length < 3}
                                    className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                                >
                                    {processing ? 'Grading...' : 'Check my answer'}
                                </button>
                            </div>
                        </form>
                        {feedback && (
                            <div className="mt-4">
                                <ExplanationFeedback feedback={feedback} />
                            </div>
                        )}
                    </Card>
                )}

                <div className="flex justify-between text-sm">
                    <Link href={route('plan')} className="text-gray-600 hover:text-gray-900">← Back to plan</Link>
                    <Link href={route('practice.show', skill.slug)} className="font-medium text-indigo-600 hover:text-indigo-500">
                        Practise this skill →
                    </Link>
                </div>
            </PageShell>
        </AuthenticatedLayout>
    );
}
