import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head } from '@inertiajs/react';
import { useState } from 'react';

function Bar({ read, total, className = 'bg-emerald-500' }) {
    const pct = total ? Math.round((100 * read) / total) : 0;
    return (
        <div className="h-1.5 overflow-hidden rounded-full bg-gray-100 dark:bg-white/10">
            <div className={`h-full rounded-full ${className}`} style={{ width: `${pct}%` }} />
        </div>
    );
}

function Check({ read }) {
    return read ? (
        <svg viewBox="0 0 20 20" fill="currentColor" className="h-5 w-5 shrink-0 text-emerald-500" aria-label="Read">
            <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.857-9.809a.75.75 0 00-1.214-.882l-3.483 4.79-1.88-1.88a.75.75 0 10-1.06 1.061l2.5 2.5a.75.75 0 001.137-.089l4-5.5z" clipRule="evenodd" />
        </svg>
    ) : (
        <span className="h-5 w-5 shrink-0 rounded-full border-2 border-gray-200 dark:border-white/15" aria-label="Not read" />
    );
}

function Section({ section, unreadOnly }) {
    const [open, setOpen] = useState(section.read < section.total);
    const rows = unreadOnly ? section.pages.filter((p) => !p.read) : section.pages;
    if (unreadOnly && rows.length === 0) return null;

    return (
        <section className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
            <button type="button" onClick={() => setOpen(!open)} className="flex w-full items-center gap-4 px-5 py-4 text-left hover:bg-gray-50">
                <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                        <h2 className="font-semibold text-gray-900">{section.label}</h2>
                        <span className="text-xs tabular-nums text-gray-500">{section.read} / {section.total}</span>
                    </div>
                    {section.intro && <p className="mt-0.5 truncate text-sm text-gray-500">{section.intro}</p>}
                </div>
                <div className="hidden w-32 sm:block"><Bar read={section.read} total={section.total} /></div>
                <svg viewBox="0 0 20 20" fill="currentColor" className={`h-5 w-5 text-gray-400 transition ${open ? 'rotate-180' : ''}`}>
                    <path fillRule="evenodd" d="M5.23 7.21a.75.75 0 011.06.02L10 11.06l3.71-3.83a.75.75 0 111.08 1.04l-4.25 4.39a.75.75 0 01-1.08 0L5.21 8.27a.75.75 0 01.02-1.06z" clipRule="evenodd" />
                </svg>
            </button>
            {open && (
                <ul className="divide-y divide-gray-100 border-t border-gray-100">
                    {rows.map((p) => (
                        <li key={p.key}>
                            <a href={p.url} className="group flex items-center gap-4 px-5 py-3 text-sm hover:bg-gray-50">
                                <Check read={p.read} />
                                <span className={`min-w-0 flex-1 truncate font-medium group-hover:text-indigo-600 ${p.read ? 'text-gray-500' : 'text-gray-900'}`}>{p.title}</span>
                                {p.track_label && <span className="hidden shrink-0 text-xs text-gray-400 sm:inline">{p.track_label}</span>}
                            </a>
                        </li>
                    ))}
                    <li>
                        <a href={section.url} className="block px-5 py-2.5 text-xs font-medium text-indigo-600 hover:bg-gray-50">Open {section.label.toLowerCase()} in the library →</a>
                    </li>
                </ul>
            )}
        </section>
    );
}

export default function Progress({ sections, totals, recent, hubUrl }) {
    const [unreadOnly, setUnreadOnly] = useState(false);
    const pct = totals.total ? Math.round((100 * totals.read) / totals.total) : 0;

    return (
        <AuthenticatedLayout>
            <Head title="Free library" />
            <div className="mx-auto max-w-5xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
                <section className="rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-600 p-6 text-white shadow-lg sm:p-8">
                    <div className="flex flex-wrap items-center gap-6">
                        <div className="min-w-0 flex-1">
                            <div className="text-sm font-medium text-indigo-100">Free library</div>
                            <h1 className="mt-1 text-3xl font-bold tracking-tight">Your reading progress</h1>
                            <p className="mt-2 max-w-xl text-sm text-indigo-100">
                                Concepts, interview questions, patterns, cheat sheets and a glossary. Pages you finish are ticked off here and count
                                towards your daily streak.
                            </p>
                            <a href={hubUrl} className="mt-4 inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-sm font-semibold text-indigo-700 shadow hover:bg-indigo-50">
                                Browse the library →
                            </a>
                        </div>
                        <div className="rounded-xl bg-white/10 p-4 text-center backdrop-blur">
                            <div className="text-3xl font-bold tabular-nums">{totals.read}<span className="text-lg text-indigo-200"> / {totals.total}</span></div>
                            <div className="text-xs text-indigo-100">pages read · {pct}%</div>
                        </div>
                    </div>
                </section>

                {recent.length > 0 && (
                    <section className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
                        <h2 className="text-xs font-semibold uppercase tracking-wide text-gray-500">Recently read</h2>
                        <ul className="mt-3 flex flex-wrap gap-2">
                            {recent.map((r) => (
                                <li key={r.key}>
                                    <a href={r.url} className="inline-block rounded-full border border-gray-200 px-3 py-1 text-sm text-gray-700 hover:border-indigo-300 hover:text-indigo-600">{r.title}</a>
                                </li>
                            ))}
                        </ul>
                    </section>
                )}

                <div className="flex items-center justify-between">
                    <h2 className="text-lg font-semibold text-gray-900">Sections</h2>
                    <label className="flex items-center gap-2 text-sm text-gray-600">
                        <input type="checkbox" checked={unreadOnly} onChange={(e) => setUnreadOnly(e.target.checked)} className="rounded border-gray-300 text-indigo-600" />
                        Unread only
                    </label>
                </div>
                <div className="space-y-4">
                    {sections.map((s) => <Section key={s.key} section={s} unreadOnly={unreadOnly} />)}
                    {sections.length === 0 && <p className="text-sm text-gray-500">The library is being written. Check back soon.</p>}
                </div>
            </div>
        </AuthenticatedLayout>
    );
}
