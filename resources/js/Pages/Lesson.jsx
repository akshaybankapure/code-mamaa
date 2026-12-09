import LessonContent from '@/Components/Content/LessonContent';
import Markdown from '@/Components/Content/Markdown';
import { outline } from '@/Components/Content/blocks';
import LessonTutor from '@/Components/Tutor/LessonTutor';
import { Badge, ExplanationFeedback, scoreColor } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, useForm, usePage } from '@inertiajs/react';
import { useEffect, useMemo, useState } from 'react';

export default function Lesson(props) {
    return <LessonBody key={props.check?.id ?? 0} {...props} />;
}

function useReadingProgress() {
    const [pct, setPct] = useState(0);
    useEffect(() => {
        const onScroll = () => {
            const h = document.documentElement;
            const max = h.scrollHeight - h.clientHeight;
            setPct(max > 0 ? Math.min(100, Math.round((h.scrollTop / max) * 100)) : 100);
        };
        onScroll();
        window.addEventListener('scroll', onScroll, { passive: true });
        return () => window.removeEventListener('scroll', onScroll);
    }, []);
    return pct;
}

function useActiveSection(anchors) {
    const [active, setActive] = useState(anchors[0] ?? null);
    useEffect(() => {
        if (!anchors.length) return undefined;
        const obs = new IntersectionObserver(
            (entries) => {
                const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
                if (visible[0]) setActive(visible[0].target.id);
            },
            { rootMargin: '-80px 0px -65% 0px' },
        );
        anchors.forEach((a) => {
            const el = document.getElementById(a);
            if (el) obs.observe(el);
        });
        return () => obs.disconnect();
    }, [anchors]);
    return active;
}

function MasteryDot({ value }) {
    return <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${value === null || value === undefined ? 'bg-gray-300' : scoreColor(value)}`} />;
}

function LessonBody({ skill, mastery, lesson, track, prev, next, check, canEdit, reading = [] }) {
    const { flash } = usePage().props;
    const feedback = check && flash?.feedback?.question_id === check.id ? flash.feedback : null;
    const { data, setData, post, processing, errors } = useForm({ question_id: check?.id, source: 'lesson_check', answer: '' });
    const progress = useReadingProgress();
    const toc = useMemo(() => outline(lesson.blocks), [lesson.blocks]);
    const anchors = useMemo(() => toc.map((t) => t.anchor), [toc]);
    const activeSection = useActiveSection(anchors);
    const quizzes = lesson.blocks.filter((b) => b.type === 'quiz').length;
    const [answered, setAnswered] = useState({});
    const right = Object.values(answered).filter(Boolean).length;

    return (
        <AuthenticatedLayout>
            <Head title={lesson.title} />
            <div className="fixed inset-x-0 top-0 z-50 h-1 bg-transparent">
                <div className="h-full bg-indigo-500 transition-[width] duration-150" style={{ width: `${progress}%` }} />
            </div>

            <div className="mx-auto grid max-w-7xl gap-8 px-4 py-8 sm:px-6 lg:grid-cols-[15rem_minmax(0,1fr)] xl:grid-cols-[15rem_minmax(0,1fr)_13rem] lg:px-8">
                {/* Track navigation */}
                <aside className="hidden lg:block">
                    <div className="sticky top-6 space-y-1">
                        <Link href={route('plan')} className="mb-3 block text-sm text-gray-500 hover:text-gray-900">← My plan</Link>
                        <div className="px-2 text-xs font-semibold uppercase tracking-wide text-gray-500">{track.name}</div>
                        <ul className="mt-2 space-y-0.5">
                            {track.skills.map((s) => (
                                <li key={s.slug}>
                                    <Link
                                        href={route('lessons.show', s.slug)}
                                        className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-sm ${s.current ? 'bg-indigo-50 font-medium text-indigo-700' : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'}`}
                                    >
                                        <MasteryDot value={s.mastery} />
                                        <span className="truncate">{s.name}</span>
                                        {s.mastery !== null && s.mastery !== undefined && <span className="ml-auto text-xs tabular-nums text-gray-400">{s.mastery}%</span>}
                                    </Link>
                                </li>
                            ))}
                        </ul>
                    </div>
                </aside>

                {/* Lesson */}
                <article className="min-w-0">
                    <div className="rounded-2xl border border-gray-200 bg-white px-6 py-8 shadow-sm sm:px-10">
                        <div className="flex flex-wrap items-center gap-2">
                            <Badge tone="indigo">{skill.track}</Badge>
                            <Badge>{mastery === null || mastery === undefined ? 'Not assessed' : `Mastery ${mastery}%`}</Badge>
                            <span className="text-sm text-gray-500">{lesson.minutes} min read</span>
                            {canEdit && <Link href={route('admin.content.lessons.edit', canEdit)} className="ml-auto text-sm font-medium text-indigo-600 hover:underline">Edit in studio</Link>}
                        </div>
                        <h1 className="mt-4 text-3xl font-bold tracking-tight text-gray-900 sm:text-4xl">{lesson.title}</h1>
                        {skill.summary && <p className="mt-3 text-lg leading-relaxed text-gray-600">{skill.summary}</p>}

                        {toc.length > 1 && (
                            <nav className="mt-6 rounded-xl bg-gray-50 p-4 text-sm xl:hidden">
                                <div className="mb-1 font-semibold text-gray-700">In this lesson</div>
                                <ol className="ml-5 list-decimal space-y-0.5">
                                    {toc.filter((t) => t.level === 2).map((t) => <li key={t.id}><a href={`#${t.anchor}`} className="text-gray-600 hover:text-indigo-600">{t.text}</a></li>)}
                                </ol>
                            </nav>
                        )}

                        <div className="mt-8" data-lesson-body>
                            {lesson.published ? (
                                <LessonContent blocks={lesson.blocks} onQuizAnswered={(id, ok) => setAnswered((a) => ({ ...a, [id]: a[id] ?? ok }))} />
                            ) : (
                                <div className="rounded-xl border-2 border-dashed border-gray-200 px-6 py-10 text-center">
                                    <div className="text-lg font-semibold text-gray-900">This lesson is being written</div>
                                    <p className="mt-1 text-sm text-gray-500">You can still practise the skill's questions below.</p>
                                </div>
                            )}
                        </div>
                    </div>

                    {check && (
                        <section className="mt-6 rounded-2xl border border-indigo-100 bg-white px-6 py-6 shadow-sm sm:px-10">
                            <div className="text-xs font-semibold uppercase tracking-wide text-indigo-600">Explain it back</div>
                            <p className="mt-1 text-sm text-gray-500">Answer as you would out loud in an interview. You get rubric-based feedback and your mastery updates.</p>
                            <Markdown className="mt-4 font-medium">{check.prompt}</Markdown>
                            <form onSubmit={(e) => { e.preventDefault(); post(route('practice.store'), { preserveScroll: true }); }}>
                                <textarea
                                    value={data.answer}
                                    onChange={(e) => setData('answer', e.target.value)}
                                    rows={7}
                                    className="mt-3 block w-full rounded-lg border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                                    placeholder="Type your explanation…"
                                />
                                {errors.answer && <p className="mt-1 text-sm text-rose-600">{errors.answer}</p>}
                                <div className="mt-3 flex items-center justify-between">
                                    <span className="text-xs text-gray-400">{data.answer.trim().split(/\s+/).filter(Boolean).length} words</span>
                                    <button disabled={processing || data.answer.trim().length < 3} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">
                                        {processing ? 'Grading…' : 'Check my answer'}
                                    </button>
                                </div>
                            </form>
                            {feedback && <div className="mt-4"><ExplanationFeedback feedback={feedback} /></div>}
                        </section>
                    )}

                    {reading.length > 0 && (
                        <section className="mt-6 rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
                            <div className="flex items-baseline justify-between gap-3">
                                <h2 className="text-sm font-semibold text-gray-900">Further reading in the free library</h2>
                                <Link href={route('library.progress')} className="text-xs font-medium text-indigo-600 hover:underline">Your library progress</Link>
                            </div>
                            <ul className="mt-3 grid gap-2 sm:grid-cols-2">
                                {reading.map((r) => (
                                    <li key={r.url}>
                                        <a href={r.url} className="block rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-700 hover:border-indigo-300 hover:text-indigo-600">{r.title}</a>
                                    </li>
                                ))}
                            </ul>
                        </section>
                    )}

                    <div className="mt-6 grid gap-3 sm:grid-cols-3">
                        {prev ? (
                            <Link href={route('lessons.show', prev.slug)} className="rounded-xl border border-gray-200 bg-white p-4 text-sm shadow-sm hover:border-indigo-300">
                                <div className="text-xs text-gray-500">← Previous</div>
                                <div className="font-medium text-gray-900">{prev.name}</div>
                            </Link>
                        ) : <span />}
                        <Link href={route('practice.show', skill.slug)} className="rounded-xl bg-indigo-600 p-4 text-center text-sm font-semibold text-white shadow-sm hover:bg-indigo-500">
                            Practise {skill.name}
                            <div className="text-xs font-normal text-indigo-100">Adaptive questions, graded</div>
                        </Link>
                        {next ? (
                            <Link href={route('lessons.show', next.slug)} className="rounded-xl border border-gray-200 bg-white p-4 text-right text-sm shadow-sm hover:border-indigo-300">
                                <div className="text-xs text-gray-500">Next →</div>
                                <div className="font-medium text-gray-900">{next.name}</div>
                            </Link>
                        ) : <span />}
                    </div>
                </article>

                {/* On this page */}
                <aside className="hidden xl:block">
                    <div className="sticky top-6 space-y-6">
                        {toc.length > 0 && (
                            <nav className="text-sm">
                                <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-gray-500">On this page</div>
                                <ul className="space-y-1 border-l border-gray-200">
                                    {toc.map((t) => (
                                        <li key={t.id}>
                                            <a
                                                href={`#${t.anchor}`}
                                                className={`-ml-px block border-l-2 py-0.5 ${t.level === 3 ? 'pl-6' : 'pl-3'} ${activeSection === t.anchor ? 'border-indigo-500 font-medium text-indigo-700' : 'border-transparent text-gray-500 hover:text-gray-900'}`}
                                            >
                                                {t.text}
                                            </a>
                                        </li>
                                    ))}
                                </ul>
                            </nav>
                        )}
                        <div className="rounded-xl border border-gray-200 bg-white p-4 text-sm shadow-sm">
                            <div className="text-xs font-semibold uppercase tracking-wide text-gray-500">Your progress</div>
                            <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-gray-100">
                                <div className="h-full rounded-full bg-indigo-500" style={{ width: `${progress}%` }} />
                            </div>
                            <div className="mt-1 text-xs text-gray-500">{progress}% read</div>
                            {quizzes > 0 && <div className="mt-2 text-xs text-gray-600">Quick checks: {right} / {quizzes} correct</div>}
                        </div>
                    </div>
                </aside>
            </div>
            <LessonTutor skill={skill} />
        </AuthenticatedLayout>
    );
}
