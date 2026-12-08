import ApplicationLogo from '@/Components/ApplicationLogo';
import Markdown from '@/Components/Content/Markdown';
import { Head, Link } from '@inertiajs/react';
import { useState } from 'react';

const LOOP = [
    { title: 'Diagnose', body: 'An adaptive assessment maps what you already know across every track, so you never re-study it.' },
    { title: 'Plan', body: 'Your gaps, ranked by how often interviewers ask about them, packed into the weeks you have left.' },
    { title: 'Learn', body: 'Focused lessons with worked examples, maths and quick checks, plus an AI tutor that knows the page you are on.' },
    { title: 'Practise', body: 'Interview-style questions and coding problems that adapt to your level and skip what you saw recently.' },
    { title: 'Mock and measure', body: 'Mock interviews scored against a rubric, and one readiness score that says when to start applying.' },
];

const FEATURES = [
    { icon: '◎', title: 'Role roadmap', body: 'ML engineer, AI/LLM engineer or data scientist: a skill-by-skill path weighted to what that role is actually asked.' },
    { icon: '✦', title: 'AI tutor on every page', body: 'Stuck on attention or a window function? Ask. It answers from the lesson you are reading, and nudges instead of spoiling problems.' },
    { icon: '{ }', title: 'Code in the browser', body: 'Python, JavaScript, C++ and Java run right in the page against hidden tests. Nothing to install.' },
    { icon: '∑', title: 'ML coding, not just LeetCode', body: 'Implement softmax, attention, k-means, AUC and BPE from scratch, next to the DSA patterns interviews still use.' },
    { icon: '◷', title: 'Mock interviews', body: 'Open questions on your weakest skills, graded point by point against what a strong answer covers.' },
    { icon: '▦', title: 'Streaks that stick', body: 'A daily goal, a problem of the day and a heatmap of your study, so the habit outlasts the motivation.' },
];

const COMPARE = [
    ['Arrays, trees and graphs practice', true, true],
    ['ML theory: bias-variance, optimisation, evaluation', false, true],
    ['LLMs, RAG, fine-tuning and LLM evaluation', false, true],
    ['ML system design and MLOps', false, true],
    ['Implement ML algorithms from scratch, with tests', false, true],
    ['A plan built from your own gaps and deadline', false, true],
    ['Mock interviews with a rubric scorecard', false, true],
];

const FAQ = [
    ['Who is this for?', 'Engineers and data people with a few years of experience who are interviewing for ML engineer, AI/LLM engineer or data scientist roles, and want to close gaps fast rather than sit through a course.'],
    ['How is it different from DSA practice sites?', 'Those are great for data structures and algorithms, and we cover the patterns too. But AI and ML loops also test ML theory, system design, LLMs and experimentation. This covers the whole loop and plans it around your gaps.'],
    ['How long does it take?', 'The assessment takes about half an hour. After that you set your interview date and hours per week, and the plan fits them. No date yet? It plans for six weeks.'],
    ['Do I need to install anything?', 'No. Lessons, practice and the code editor all run in the browser, on desktop or laptop.'],
];

// Markdown (with maths) that takes its colour from the surrounding element, for the dark page.
function RichText({ text, className = '' }) {
    return <Markdown className={`prose-invert !text-inherit prose-p:my-0 ${className}`}>{text}</Markdown>;
}

function fmt(n) {
    return new Intl.NumberFormat('en-IN').format(n ?? 0);
}

function HeroPreview() {
    return (
        <div className="relative">
            <div className="absolute -inset-6 rounded-[2rem] bg-gradient-to-tr from-indigo-500/30 via-fuchsia-500/20 to-cyan-400/20 blur-2xl" aria-hidden="true" />
            <div className="relative space-y-3 rounded-2xl border border-white/10 bg-slate-900/90 p-4 shadow-2xl ring-1 ring-white/5 backdrop-blur">
                <div className="flex items-center gap-1.5 pb-1">
                    <span className="h-2.5 w-2.5 rounded-full bg-rose-400/80" />
                    <span className="h-2.5 w-2.5 rounded-full bg-amber-300/80" />
                    <span className="h-2.5 w-2.5 rounded-full bg-emerald-400/80" />
                    <span className="ml-3 text-[11px] text-slate-500">Your dashboard</span>
                </div>
                <div className="grid grid-cols-5 gap-3">
                    <div className="col-span-3 rounded-xl bg-slate-800/80 p-4">
                        <div className="text-xs text-slate-400">Interview readiness</div>
                        <div className="mt-1 flex items-end gap-2">
                            <span className="text-4xl font-bold tabular-nums text-white">72</span>
                            <span className="pb-1 text-sm text-emerald-400">+9 this week</span>
                        </div>
                        <div className="mt-3 space-y-2">
                            {[['ML concepts', 81, 'bg-emerald-400'], ['LLM system design', 64, 'bg-amber-400'], ['Statistics', 47, 'bg-rose-400']].map(([l, v, c]) => (
                                <div key={l}>
                                    <div className="flex justify-between text-[11px] text-slate-400"><span>{l}</span><span className="tabular-nums">{v}%</span></div>
                                    <div className="mt-0.5 h-1.5 rounded-full bg-slate-700"><div className={`h-full rounded-full ${c}`} style={{ width: `${v}%` }} /></div>
                                </div>
                            ))}
                        </div>
                    </div>
                    <div className="col-span-2 flex flex-col justify-between rounded-xl bg-gradient-to-br from-orange-500/20 to-rose-500/10 p-4 ring-1 ring-orange-400/20">
                        <div className="text-xs text-orange-200/80">Streak</div>
                        <div className="text-3xl font-bold text-white">🔥 12</div>
                        <div className="grid grid-cols-7 gap-1">
                            {Array.from({ length: 21 }, (_, i) => (
                                <span key={i} className={`h-2.5 rounded-sm ${[2, 5, 9, 13].includes(i) ? 'bg-slate-700' : i % 3 === 0 ? 'bg-orange-300' : 'bg-orange-500/70'}`} />
                            ))}
                        </div>
                    </div>
                </div>
                <div className="rounded-xl bg-slate-800/80 p-4">
                    <div className="flex items-center justify-between">
                        <div className="text-xs text-slate-400">Today's plan</div>
                        <div className="text-[11px] text-slate-500">2 of 3 done</div>
                    </div>
                    <ul className="mt-2 space-y-1.5 text-sm">
                        {[['Lesson: Attention and transformers', true], ['Code: scaled dot-product attention', true], ['Practice: A/B testing pitfalls', false]].map(([t, done]) => (
                            <li key={t} className="flex items-center gap-2">
                                <span className={`grid h-4 w-4 place-items-center rounded-full text-[10px] ${done ? 'bg-emerald-500 text-white' : 'border border-slate-500'}`}>{done ? '✓' : ''}</span>
                                <span className={done ? 'text-slate-400 line-through decoration-slate-600' : 'text-slate-100'}>{t}</span>
                            </li>
                        ))}
                    </ul>
                </div>
                <div className="rounded-xl bg-slate-950 p-4 font-mono text-[12px] leading-relaxed text-slate-300 ring-1 ring-white/5">
                    <div><span className="text-fuchsia-400">def</span> <span className="text-cyan-300">softmax</span>(z):</div>
                    <div className="pl-4">m = <span className="text-cyan-300">max</span>(z)  <span className="text-slate-500"># stable</span></div>
                    <div className="pl-4">e = [math.exp(x - m) <span className="text-fuchsia-400">for</span> x <span className="text-fuchsia-400">in</span> z]</div>
                    <div className="pl-4"><span className="text-fuchsia-400">return</span> [x / <span className="text-cyan-300">sum</span>(e) <span className="text-fuchsia-400">for</span> x <span className="text-fuchsia-400">in</span> e]</div>
                    <div className="mt-2 text-emerald-400">✓ 12 / 12 tests passed · 3 ms</div>
                </div>
            </div>
        </div>
    );
}

function TryOne({ sample, total, canRegister }) {
    const [picked, setPicked] = useState(null);
    if (!sample) return null;
    const answered = picked !== null;

    return (
        <section id="try" className="mx-auto max-w-3xl scroll-mt-20 py-20">
            <p className="text-center text-sm font-semibold uppercase tracking-wider text-indigo-400">Try one now</p>
            <h2 className="mt-2 text-center text-3xl font-bold tracking-tight text-white">A real question from the bank</h2>
            <div className="mt-8 rounded-2xl border border-white/10 bg-slate-900/70 p-6 shadow-xl">
                {sample.skill && <div className="mb-2 inline-block rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-xs font-medium text-indigo-300">{sample.skill}</div>}
                <div className="text-slate-100">
                    <RichText text={sample.prompt} className="prose-lg font-medium" />
                </div>
                <div className="mt-5 space-y-2">
                    {sample.options.map((o, i) => {
                        const state = !answered ? 'idle' : i === sample.answer ? 'right' : i === picked ? 'wrong' : 'dim';
                        const styles = {
                            idle: 'border-white/10 bg-slate-800/60 text-slate-200 hover:border-indigo-400/60 hover:bg-slate-800',
                            right: 'border-emerald-400/70 bg-emerald-500/10 text-emerald-100',
                            wrong: 'border-rose-400/70 bg-rose-500/10 text-rose-100',
                            dim: 'border-white/5 bg-slate-800/30 text-slate-500',
                        };
                        return (
                            <button
                                key={i}
                                type="button"
                                disabled={answered}
                                onClick={() => setPicked(i)}
                                className={`flex w-full items-start gap-3 rounded-xl border px-4 py-3 text-left text-sm transition ${styles[state]}`}
                            >
                                <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full border border-current text-[11px]">
                                    {state === 'right' ? '✓' : state === 'wrong' ? '✕' : String.fromCharCode(65 + i)}
                                </span>
                                <RichText text={o} className="prose-sm" />
                            </button>
                        );
                    })}
                </div>
                {answered && (
                    <div className="mt-5 rounded-xl bg-slate-800/70 p-4 text-sm text-slate-300">
                        <div className={`mb-1 font-semibold ${picked === sample.answer ? 'text-emerald-300' : 'text-amber-300'}`}>
                            {picked === sample.answer ? 'Correct.' : 'Not quite.'}
                        </div>
                        <RichText text={sample.explanation} className="prose-sm" />
                        {canRegister && (
                            <div className="mt-4 flex flex-wrap items-center gap-3">
                                <Link href={route('register')} className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-400">
                                    {fmt(total - 1)} more like this →
                                </Link>
                                <span className="text-xs text-slate-500">Free assessment, no card needed.</span>
                            </div>
                        )}
                    </div>
                )}
            </div>
        </section>
    );
}

export default function Welcome({ auth, roles, canLogin, canRegister, stats, tracks, sample }) {
    const appName = import.meta.env.VITE_APP_NAME;

    const cta = (label, big = false) =>
        auth.user ? (
            <Link href={route('dashboard')} className={`inline-flex items-center rounded-xl bg-indigo-500 font-semibold text-white shadow-lg shadow-indigo-500/25 transition hover:bg-indigo-400 ${big ? 'px-6 py-3.5 text-base' : 'px-4 py-2 text-sm'}`}>
                Go to your dashboard →
            </Link>
        ) : canRegister ? (
            <Link href={route('register')} className={`inline-flex items-center rounded-xl bg-indigo-500 font-semibold text-white shadow-lg shadow-indigo-500/25 transition hover:bg-indigo-400 ${big ? 'px-6 py-3.5 text-base' : 'px-4 py-2 text-sm'}`}>
                {label}
            </Link>
        ) : null;

    const numbers = [
        [stats.questions, 'interview questions'],
        [stats.problems, 'coding problems', `${stats.ml_problems} are ML coding`],
        [stats.skills, 'skills', `across ${stats.tracks} tracks`],
        [3, 'target roles', 'ML · AI/LLM · Data science'],
    ];

    return (
        <>
            <Head title="Interview prep for AI and ML roles">
                <meta name="description" content="Get interview-ready for ML engineer, AI/LLM engineer and data scientist roles: an adaptive assessment, a plan built from your gaps, lessons, coding problems, an AI tutor and mock interviews." />
            </Head>
            <div className="min-h-screen bg-slate-950 text-slate-300 antialiased">
                <div className="pointer-events-none absolute inset-x-0 top-0 h-[42rem] overflow-hidden" aria-hidden="true">
                    <div className="absolute left-1/2 top-[-12rem] h-[36rem] w-[72rem] -translate-x-1/2 rounded-full bg-gradient-to-r from-indigo-600/25 via-fuchsia-600/15 to-cyan-500/20 blur-3xl" />
                    <div className="absolute inset-0 bg-[linear-gradient(to_right,rgba(148,163,184,0.06)_1px,transparent_1px),linear-gradient(to_bottom,rgba(148,163,184,0.06)_1px,transparent_1px)] bg-[size:48px_48px] [mask-image:radial-gradient(ellipse_at_top,black_30%,transparent_70%)]" />
                </div>

                <header className="sticky top-0 z-30 border-b border-white/5 bg-slate-950/70 backdrop-blur">
                    <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
                        <Link href="/" className="flex items-center gap-2">
                            <ApplicationLogo className="h-8 w-8" />
                            <span className="font-semibold text-white">{appName}</span>
                        </Link>
                        <nav className="flex items-center gap-1 text-sm sm:gap-2">
                            <a href="#how" className="hidden px-3 py-2 text-slate-400 hover:text-white md:block">How it works</a>
                            <a href="#curriculum" className="hidden px-3 py-2 text-slate-400 hover:text-white md:block">Curriculum</a>
                            <a href="/library/" className="hidden px-3 py-2 text-slate-400 hover:text-white md:block">Free library</a>
                            <a href="#faq" className="hidden px-3 py-2 text-slate-400 hover:text-white lg:block">FAQ</a>
                            {!auth.user && canLogin && (
                                <Link href={route('login')} className="px-3 py-2 font-medium text-slate-300 hover:text-white">Log in</Link>
                            )}
                            {cta('Start free')}
                        </nav>
                    </div>
                </header>

                <main className="relative">
                    <section className="mx-auto grid max-w-6xl items-center gap-14 px-6 pb-20 pt-16 lg:grid-cols-[1.05fr_1fr] lg:pt-24">
                        <div>
                            <div className="inline-flex items-center gap-2 rounded-full border border-indigo-400/20 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-200">
                                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" /> Built for AI and ML interview loops
                            </div>
                            <h1 className="mt-5 text-4xl font-bold leading-[1.08] tracking-tight text-white sm:text-6xl">
                                Crack the AI/ML interview.{' '}
                                <span className="bg-gradient-to-r from-indigo-300 via-fuchsia-300 to-cyan-300 bg-clip-text text-transparent">Skip what you already know.</span>
                            </h1>
                            <p className="mt-6 max-w-xl text-lg leading-relaxed text-slate-400">
                                An adaptive assessment finds your gaps. A plan closes them before your interview date, with lessons,
                                ML and DSA coding problems, an AI tutor and mock interviews, all in one place.
                            </p>
                            <div className="mt-8 flex flex-wrap items-center gap-4">
                                {cta('Take the free assessment', true)}
                                {sample && <a href="#try" className="text-sm font-semibold text-slate-300 hover:text-white">Try a question first ↓</a>}
                            </div>
                            <div className="mt-8 flex flex-wrap gap-2">
                                {roles.map((r) => (
                                    <span key={r} className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-medium text-slate-300">{r}</span>
                                ))}
                            </div>
                        </div>
                        <HeroPreview />
                    </section>

                    <section className="border-y border-white/5 bg-slate-900/40">
                        <div className="mx-auto grid max-w-6xl grid-cols-2 gap-px px-6 md:grid-cols-4">
                            {numbers.map(([n, label, sub]) => (
                                <div key={label} className="px-2 py-8 text-center">
                                    <div className="text-3xl font-bold tabular-nums text-white sm:text-4xl">{fmt(n)}</div>
                                    <div className="mt-1 text-sm text-slate-400">{label}</div>
                                    {sub && <div className="text-xs text-slate-500">{sub}</div>}
                                </div>
                            ))}
                        </div>
                    </section>

                    <div className="mx-auto max-w-6xl px-6">
                        <section id="how" className="scroll-mt-20 py-24">
                            <p className="text-sm font-semibold uppercase tracking-wider text-indigo-400">How it works</p>
                            <h2 className="mt-2 max-w-2xl text-3xl font-bold tracking-tight text-white sm:text-4xl">One loop, run for you, until you are ready</h2>
                            <ol className="mt-12 grid gap-4 md:grid-cols-5">
                                {LOOP.map((s, i) => (
                                    <li key={s.title} className="relative rounded-2xl border border-white/10 bg-slate-900/60 p-5">
                                        <div className="grid h-8 w-8 place-items-center rounded-lg bg-indigo-500/15 text-sm font-bold text-indigo-300">{i + 1}</div>
                                        <h3 className="mt-4 font-semibold text-white">{s.title}</h3>
                                        <p className="mt-2 text-sm leading-relaxed text-slate-400">{s.body}</p>
                                    </li>
                                ))}
                            </ol>
                        </section>

                        <section className="grid gap-4 pb-8 sm:grid-cols-2 lg:grid-cols-3">
                            {FEATURES.map((f) => (
                                <div key={f.title} className="group rounded-2xl border border-white/10 bg-gradient-to-b from-slate-900/80 to-slate-900/30 p-6 transition hover:border-indigo-400/40">
                                    <div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-indigo-500/30 to-fuchsia-500/20 font-mono text-sm font-bold text-indigo-200 ring-1 ring-white/10">{f.icon}</div>
                                    <h3 className="mt-4 font-semibold text-white">{f.title}</h3>
                                    <p className="mt-2 text-sm leading-relaxed text-slate-400">{f.body}</p>
                                </div>
                            ))}
                        </section>

                        <TryOne sample={sample} total={stats.questions} canRegister={canRegister && !auth.user} />

                        <section id="curriculum" className="scroll-mt-20 py-16">
                            <p className="text-sm font-semibold uppercase tracking-wider text-indigo-400">Curriculum</p>
                            <h2 className="mt-2 text-3xl font-bold tracking-tight text-white sm:text-4xl">Everything an AI/ML loop asks</h2>
                            <p className="mt-3 max-w-2xl text-slate-400">Your plan picks from these, weighted to your role and ordered by your gaps.</p>
                            <div className="mt-10 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                                {tracks.map((t, i) => (
                                    <div key={t.slug} className="flex flex-col rounded-2xl border border-white/10 bg-slate-900/50 p-5 transition hover:border-indigo-400/40">
                                        <div className="text-xs font-medium text-slate-500">Track {i + 1}</div>
                                        <div className="mt-1 font-semibold text-white">{t.name}</div>
                                        <p className="mt-2 flex-1 text-xs leading-relaxed text-slate-400">{t.description}</p>
                                        <div className="mt-4 flex flex-wrap gap-1.5">
                                            {t.skills.map((s) => (
                                                <span key={s} className="rounded-md bg-indigo-500/10 px-2 py-0.5 text-[11px] text-indigo-200 ring-1 ring-indigo-400/20">{s}</span>
                                            ))}
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </section>

                        <section className="py-16">
                            <div className="overflow-hidden rounded-2xl border border-white/10">
                                <div className="grid grid-cols-[1fr_6rem_6rem] bg-slate-900/80 px-5 py-4 text-sm font-semibold text-white sm:grid-cols-[1fr_9rem_9rem]">
                                    <span>What AI/ML interviews test</span>
                                    <span className="text-center text-slate-400">DSA-only sites</span>
                                    <span className="text-center text-indigo-300">{appName}</span>
                                </div>
                                {COMPARE.map(([row, them, us]) => (
                                    <div key={row} className="grid grid-cols-[1fr_6rem_6rem] items-center border-t border-white/5 px-5 py-3 text-sm sm:grid-cols-[1fr_9rem_9rem]">
                                        <span className="text-slate-300">{row}</span>
                                        <span className={`text-center ${them ? 'text-emerald-400' : 'text-slate-600'}`}>{them ? '✓' : '—'}</span>
                                        <span className={`text-center ${us ? 'text-emerald-400' : 'text-slate-600'}`}>{us ? '✓' : '—'}</span>
                                    </div>
                                ))}
                            </div>
                        </section>

                        <section id="faq" className="mx-auto max-w-3xl scroll-mt-20 py-16">
                            <h2 className="text-center text-3xl font-bold tracking-tight text-white">Questions</h2>
                            <div className="mt-8 divide-y divide-white/5 rounded-2xl border border-white/10 bg-slate-900/50">
                                {FAQ.map(([q, a]) => (
                                    <details key={q} className="group px-5 py-4">
                                        <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-white">
                                            {q}
                                            <span className="ml-4 text-slate-500 transition group-open:rotate-45">+</span>
                                        </summary>
                                        <p className="mt-3 text-sm leading-relaxed text-slate-400">{a}</p>
                                    </details>
                                ))}
                            </div>
                        </section>

                        <section className="py-20">
                            <div className="relative overflow-hidden rounded-3xl border border-indigo-400/20 bg-gradient-to-br from-indigo-600/30 via-slate-900 to-fuchsia-600/20 px-8 py-14 text-center">
                                <h2 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">Find your gaps in one sitting</h2>
                                <p className="mx-auto mt-3 max-w-xl text-slate-300">Take the free assessment and get a plan for the weeks you have left.</p>
                                <div className="mt-8">{cta('Start free', true)}</div>
                            </div>
                        </section>
                    </div>
                </main>

                <footer className="border-t border-white/5 py-8 text-center text-xs text-slate-500">
                    <a href="/library/" className="font-medium text-slate-400 hover:text-white">
                        Free AI and ML interview prep library
                    </a>
                    <span className="mx-2">·</span>© {new Date().getFullYear()} {appName}
                </footer>
            </div>
        </>
    );
}
