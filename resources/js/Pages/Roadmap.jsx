import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, router } from '@inertiajs/react';

// Mastery bands match the rest of the app: 80+ mastered, 50+ getting there.
function band(m) {
    if (m === null || m === undefined) return { key: 'new', label: 'Not started', ring: 'border-gray-200', bar: 'bg-gray-300', dot: 'bg-gray-300', text: 'text-gray-500' };
    if (m >= 80) return { key: 'done', label: 'Mastered', ring: 'border-emerald-300', bar: 'bg-emerald-500', dot: 'bg-emerald-500', text: 'text-emerald-700' };
    if (m >= 50) return { key: 'mid', label: 'Getting there', ring: 'border-amber-300', bar: 'bg-amber-500', dot: 'bg-amber-500', text: 'text-amber-700' };
    return { key: 'low', label: 'Gap', ring: 'border-rose-300', bar: 'bg-rose-500', dot: 'bg-rose-500', text: 'text-rose-700' };
}

function Ring({ value, size = 64, stroke = 7, children }) {
    const r = (size - stroke) / 2;
    const c = 2 * Math.PI * r;
    return (
        <div className="relative" style={{ width: size, height: size }}>
            <svg width={size} height={size} className="-rotate-90">
                <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={stroke} className="stroke-gray-200 dark:stroke-white/10" />
                <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={stroke} strokeLinecap="round" strokeDasharray={c} strokeDashoffset={c * (1 - Math.min(100, value) / 100)} className="stroke-indigo-500 transition-all" />
            </svg>
            <div className="absolute inset-0 flex items-center justify-center text-sm font-semibold tabular-nums text-gray-900">{children}</div>
        </div>
    );
}

function Weight({ n }) {
    return (
        <span className="flex gap-0.5" title={`Interview weight ${n}/5`}>
            {[1, 2, 3, 4, 5].map((i) => <span key={i} className={`h-1.5 w-1.5 rounded-full ${i <= n ? 'bg-indigo-500' : 'bg-gray-200 dark:bg-white/10'}`} />)}
        </span>
    );
}

function SkillNode({ s, isNext }) {
    const b = band(s.mastery);
    return (
        <Link
            href={route('lessons.show', s.slug)}
            className={`group relative flex w-full flex-col rounded-xl border-2 bg-white p-3.5 text-left shadow-sm transition hover:-translate-y-0.5 hover:shadow-md sm:w-[calc(50%-0.375rem)] lg:w-[calc(33.333%-0.5rem)] ${b.ring} ${isNext ? 'ring-4 ring-indigo-200 dark:ring-indigo-500/30' : ''}`}
        >
            {isNext && <span className="absolute -top-2.5 right-3 rounded-full bg-indigo-600 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-white">Up next</span>}
            <div className="flex items-start gap-2">
                <span className={`mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full ${b.dot}`} />
                <div className="min-w-0 flex-1">
                    <div className="font-semibold leading-snug text-gray-900 group-hover:text-indigo-700">{s.name}</div>
                    <div className="mt-0.5 line-clamp-2 text-xs text-gray-500">{s.summary}</div>
                </div>
            </div>
            <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-gray-100">
                <div className={`h-full rounded-full ${b.bar}`} style={{ width: `${s.mastery ?? 0}%` }} />
            </div>
            <div className="mt-2 flex items-center gap-3 text-[11px] text-gray-500">
                <span className={`font-medium ${b.text}`}>{s.mastery === null ? b.label : `${s.mastery}% · ${b.label}`}</span>
                <Weight n={s.weight} />
                <span className="ml-auto">{s.week ? `Week ${s.week}` : s.rank ? 'After interview' : ''}</span>
            </div>
            <div className="mt-2 flex gap-3 text-[11px] text-gray-400">
                <span>{s.has_lesson ? `${s.minutes} min lesson` : 'Lesson coming soon'}</span>
                <span>{s.questions} questions</span>
            </div>
        </Link>
    );
}

export default function Roadmap({ role, tracks, summary, next, hasAssessment }) {
    const pct = summary.skills ? Math.round((summary.mastered / summary.skills) * 100) : 0;
    const nextSlugs = new Set(next.map((n) => n.slug));

    return (
        <AuthenticatedLayout>
            <Head title="Roadmap" />
            <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
                {/* Hero */}
                <section className="overflow-hidden rounded-2xl bg-gradient-to-br from-indigo-600 via-indigo-600 to-violet-600 p-6 text-white shadow-lg sm:p-8">
                    <div className="flex flex-wrap items-center gap-6">
                        <div className="min-w-0 flex-1">
                            <div className="text-sm font-medium text-indigo-100">Your roadmap</div>
                            <h1 className="mt-1 text-3xl font-bold tracking-tight">{role}</h1>
                            <p className="mt-2 max-w-xl text-sm text-indigo-100">
                                Every skill interviewers test for this role, in learning order. Colours show your mastery; the plan puts your
                                biggest gaps first{summary.interview_date ? `, before ${new Date(summary.interview_date).toLocaleDateString()}` : ''}.
                            </p>
                            {next[0] && (
                                <Link href={route('lessons.show', next[0].slug)} className="mt-4 inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-sm font-semibold text-indigo-700 shadow hover:bg-indigo-50">
                                    Continue: {next[0].name} →
                                </Link>
                            )}
                        </div>
                        <div className="flex items-center gap-6 rounded-xl bg-white/10 p-4 backdrop-blur">
                            <div className="text-center">
                                <div className="text-3xl font-bold tabular-nums">{summary.mastered}<span className="text-lg text-indigo-200">/{summary.skills}</span></div>
                                <div className="text-xs text-indigo-100">skills mastered</div>
                            </div>
                            <div className="text-center">
                                <div className="text-3xl font-bold tabular-nums">{pct}%</div>
                                <div className="text-xs text-indigo-100">of the roadmap</div>
                            </div>
                            <div className="text-center">
                                <div className="text-3xl font-bold tabular-nums">{summary.weeks}</div>
                                <div className="text-xs text-indigo-100">weeks planned</div>
                            </div>
                        </div>
                    </div>
                </section>

                {!hasAssessment && (
                    <div className="mt-6 flex flex-wrap items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 px-5 py-4 text-sm text-amber-900">
                        <span>Take the 25-minute assessment so the roadmap can mark what you already know and skip it.</span>
                        <button onClick={() => router.post(route('assessment.start'))} className="ml-auto rounded-md bg-amber-600 px-3 py-1.5 font-semibold text-white hover:bg-amber-500">Start assessment</button>
                    </div>
                )}

                <div className="mt-6 flex flex-wrap items-center gap-4 text-xs text-gray-500">
                    {[band(null), band(10), band(60), band(90)].map((b) => (
                        <span key={b.key} className="flex items-center gap-1.5"><span className={`h-2.5 w-2.5 rounded-full ${b.dot}`} />{b.label}</span>
                    ))}
                    <span className="flex items-center gap-1.5"><Weight n={3} /> interview weight</span>
                </div>

                {/* Path */}
                <ol className="relative mt-6 space-y-8">
                    <span aria-hidden className="absolute bottom-6 left-5 top-6 w-0.5 bg-gradient-to-b from-indigo-300 via-gray-200 to-gray-200 dark:via-white/10 dark:to-white/10" />
                    {tracks.map((t, i) => (
                        <li key={t.slug} className="relative pl-14">
                            <div className={`absolute left-0 top-0 flex h-10 w-10 items-center justify-center rounded-full border-4 border-gray-100 text-sm font-bold shadow ${t.mastered === t.skills.length ? 'bg-emerald-500 text-white' : 'bg-indigo-600 text-white'}`}>
                                {t.mastered === t.skills.length ? '✓' : i + 1}
                            </div>
                            <div className="flex flex-wrap items-center gap-4">
                                <div className="min-w-0 flex-1">
                                    <h2 className="text-xl font-bold text-gray-900">{t.name}</h2>
                                    <p className="text-sm text-gray-500">{t.description}</p>
                                </div>
                                <div className="flex items-center gap-3 text-xs text-gray-500">
                                    <span>{t.mastered}/{t.skills.length} mastered</span>
                                    <Ring value={t.mastery} size={48} stroke={5}>{t.mastery}</Ring>
                                </div>
                            </div>
                            <div className="mt-4 flex flex-wrap gap-3">
                                {t.skills.map((s) => <SkillNode key={s.slug} s={s} isNext={nextSlugs.has(s.slug)} />)}
                            </div>
                        </li>
                    ))}
                </ol>
            </div>
        </AuthenticatedLayout>
    );
}
