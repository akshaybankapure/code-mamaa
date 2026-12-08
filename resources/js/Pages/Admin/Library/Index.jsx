import AdminShell from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { Link, router } from '@inertiajs/react';

export default function Index({ sections, pages, built, libraryUrl }) {
    const files = sections.reduce((n, s) => n + s.files, 0);

    return (
        <AdminShell
            title="Free library"
            subtitle="Public, no-sign-up pages for search traffic. Built-in pages ship with the code; pages you add here are stored as one small row each and published as static HTML."
            actions={
                <div className="flex gap-2">
                    <button
                        type="button"
                        onClick={() => router.post(route('admin.library.rebuild'), {}, { preserveScroll: true })}
                        className="rounded-md border border-gray-300 bg-white px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50"
                    >
                        Rebuild library
                    </button>
                    <Link href={route('admin.library.create')} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
                        New page
                    </Link>
                </div>
            }
        >
            <Card className="p-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h2 className="font-semibold text-gray-900">Built-in pages ({files})</h2>
                    {built ? (
                        <a href={libraryUrl} target="_blank" rel="noreferrer" className="text-sm text-indigo-600 hover:underline">Open the library</a>
                    ) : (
                        <span className="text-sm text-amber-600">Not built on this server yet. Use Rebuild library.</span>
                    )}
                </div>
                <div className="mt-3 grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
                    {sections.map((s) => (
                        <a key={s.key} href={s.url} target="_blank" rel="noreferrer" className="rounded-lg border border-gray-200 p-3 hover:border-indigo-300">
                            <div className="text-sm font-medium text-gray-900">{s.label}</div>
                            <div className="text-2xl font-semibold tabular-nums text-gray-900">{s.files}</div>
                            {s.flagged > 0 && <div className="text-xs text-amber-600">{s.flagged} awaiting review</div>}
                        </a>
                    ))}
                </div>
                <p className="mt-3 text-xs text-gray-500">
                    Built-in pages live in content/library/ in the code and are generated with <code>php artisan library:generate</code>. Pages awaiting review are reachable but hidden from search.
                </p>
            </Card>

            <Card className="mt-6 overflow-x-auto p-0">
                <table className="w-full text-sm">
                    <thead className="bg-gray-50 text-left text-xs uppercase tracking-wide text-gray-500">
                        <tr>
                            <th className="px-4 py-2">Page you added</th>
                            <th className="px-4 py-2">Section</th>
                            <th className="px-4 py-2">Status</th>
                            <th className="px-4 py-2 text-right">Size</th>
                            <th className="px-4 py-2">Updated</th>
                            <th className="px-4 py-2"></th>
                        </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-100">
                        {pages.map((p) => (
                            <tr key={p.id}>
                                <td className="px-4 py-2.5">
                                    <Link href={route('admin.library.edit', p.id)} className="font-medium text-gray-900 hover:text-indigo-600">{p.title}</Link>
                                    <div className="text-xs text-gray-400">/{p.section}/{p.slug}/</div>
                                </td>
                                <td className="px-4 py-2.5 text-gray-600">{sections.find((s) => s.key === p.section)?.label ?? p.section}</td>
                                <td className="px-4 py-2.5">{p.published ? <Badge tone="green">Live</Badge> : <Badge tone="amber">Draft</Badge>}</td>
                                <td className="px-4 py-2.5 text-right tabular-nums text-gray-500">{p.kb} KB</td>
                                <td className="px-4 py-2.5 text-gray-500">{p.updated}</td>
                                <td className="px-4 py-2.5 text-right">
                                    {p.published && <a href={p.url} target="_blank" rel="noreferrer" className="text-indigo-600 hover:underline">View</a>}
                                </td>
                            </tr>
                        ))}
                        {pages.length === 0 && (
                            <tr><td colSpan={6} className="px-4 py-8 text-center text-gray-500">No pages added yet. Built-in pages are listed above.</td></tr>
                        )}
                    </tbody>
                </table>
            </Card>
        </AdminShell>
    );
}
