import ApplicationLogo from '@/Components/ApplicationLogo';
import { Head, Link } from '@inertiajs/react';

const STEPS = [
    { title: 'Diagnose', body: 'An adaptive assessment maps what you already know across 8 tracks, so you never re-study it.' },
    { title: 'Plan', body: 'Your gaps, ranked by how often interviewers ask about them, packed into the weeks before your interview.' },
    { title: 'Learn and practise', body: '10-minute lessons that end with "explain it back", plus graded practice questions.' },
    { title: 'Mock interviews', body: 'An interviewer that probes your weak spots and returns a rubric scorecard.' },
    { title: 'Readiness score', body: 'One number that tells you when to stop studying and start applying.' },
];

export default function Welcome({ auth, roles, canLogin, canRegister }) {
    const appName = import.meta.env.VITE_APP_NAME;

    return (
        <>
            <Head title="Interview prep for AI and ML roles" />
            <div className="min-h-screen bg-gradient-to-b from-indigo-50 via-white to-white">
                <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-6">
                    <div className="flex items-center gap-2">
                        <ApplicationLogo className="h-9 w-9" />
                        <span className="font-semibold text-gray-900">{appName}</span>
                    </div>
                    <nav className="flex items-center gap-3 text-sm">
                        {auth.user ? (
                            <Link href={route('dashboard')} className="rounded-md bg-indigo-600 px-4 py-2 font-semibold text-white hover:bg-indigo-500">
                                Go to dashboard
                            </Link>
                        ) : (
                            <>
                                {canLogin && (
                                    <Link href={route('login')} className="px-3 py-2 font-medium text-gray-700 hover:text-gray-900">
                                        Log in
                                    </Link>
                                )}
                                {canRegister && (
                                    <Link href={route('register')} className="rounded-md bg-indigo-600 px-4 py-2 font-semibold text-white hover:bg-indigo-500">
                                        Start free
                                    </Link>
                                )}
                            </>
                        )}
                    </nav>
                </header>

                <main className="mx-auto max-w-6xl px-6">
                    <section className="py-16 text-center sm:py-24">
                        <p className="text-sm font-semibold uppercase tracking-wide text-indigo-600">For experienced engineers</p>
                        <h1 className="mx-auto mt-3 max-w-3xl text-4xl font-bold tracking-tight text-gray-900 sm:text-5xl">
                            Get interview-ready for AI and ML roles in weeks, not months
                        </h1>
                        <p className="mx-auto mt-5 max-w-2xl text-lg text-gray-600">
                            You don't need another course. You need to find your gaps, close them, and practise under real
                            interview pressure. We run that loop for you.
                        </p>
                        <div className="mt-8 flex flex-wrap justify-center gap-2">
                            {roles.map((r) => (
                                <span key={r} className="rounded-full bg-white px-3 py-1 text-sm font-medium text-gray-700 shadow-sm ring-1 ring-gray-200">
                                    {r}
                                </span>
                            ))}
                        </div>
                        {!auth.user && canRegister && (
                            <Link
                                href={route('register')}
                                className="mt-10 inline-block rounded-md bg-indigo-600 px-6 py-3 text-base font-semibold text-white shadow hover:bg-indigo-500"
                            >
                                Take the free skill assessment
                            </Link>
                        )}
                    </section>

                    <section className="grid gap-4 pb-24 sm:grid-cols-2 lg:grid-cols-5">
                        {STEPS.map((s, i) => (
                            <div key={s.title} className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
                                <div className="text-sm font-semibold text-indigo-600">Step {i + 1}</div>
                                <h3 className="mt-1 font-semibold text-gray-900">{s.title}</h3>
                                <p className="mt-2 text-sm text-gray-600">{s.body}</p>
                            </div>
                        ))}
                    </section>
                </main>

                <footer className="border-t border-gray-100 py-8 text-center text-xs text-gray-500">
                    <a href="/library/" className="font-medium text-gray-600 hover:text-indigo-600">
                        Free AI and ML interview prep library
                    </a>
                    <span className="mx-2">·</span>© {new Date().getFullYear()} {appName}
                </footer>
            </div>
        </>
    );
}
