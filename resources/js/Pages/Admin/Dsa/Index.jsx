import AdminShell from '@/Components/Admin/AdminShell';
import { Badge, Card, DIFFICULTY } from '@/Components/Learning/ui';
import { Link } from '@inertiajs/react';

export default function Index({ problems, topics, patterns }) {
    return (
        <AdminShell
            title="DSA problems"
            subtitle="The coding practice bank. Learners only see published problems; you can open drafts to try them."
            actions={
                <Link href={route('admin.dsa.create')} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
                    New problem
                </Link>
            }
        >
            <Card className="overflow-x-auto p-0">
                <table className="w-full text-sm">
                    <thead className="bg-gray-50 text-left text-xs uppercase tracking-wide text-gray-500">
                        <tr>
                            <th className="px-4 py-2">Problem</th>
                            <th className="px-4 py-2">Difficulty</th>
                            <th className="px-4 py-2">Pattern</th>
                            <th className="px-4 py-2 text-right">Tests</th>
                            <th className="px-4 py-2 text-right">Submissions</th>
                            <th className="px-4 py-2 text-right">Acceptance</th>
                            <th className="px-4 py-2 text-right">Solvers</th>
                            <th className="px-4 py-2">Status</th>
                            <th className="px-4 py-2"></th>
                        </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-100">
                        {problems.map((p) => (
                            <tr key={p.id}>
                                <td className="px-4 py-2.5">
                                    <Link href={route('admin.dsa.edit', p.slug)} className="font-medium text-gray-900 hover:text-indigo-600">{p.title}</Link>
                                    <div className="text-xs text-gray-400">{p.slug}</div>
                                </td>
                                <td className="px-4 py-2.5">{DIFFICULTY[p.difficulty]}</td>
                                <td className="px-4 py-2.5 text-gray-600">{patterns[p.pattern]?.label ?? <span className="text-gray-400">None</span>}</td>
                                <td className="px-4 py-2.5 text-right tabular-nums">{p.tests} <span className="text-gray-400">({p.samples} shown)</span></td>
                                <td className="px-4 py-2.5 text-right tabular-nums">{p.submissions}</td>
                                <td className="px-4 py-2.5 text-right tabular-nums">{p.acceptance != null ? `${p.acceptance}%` : '-'}</td>
                                <td className="px-4 py-2.5 text-right tabular-nums">{p.solvers}</td>
                                <td className="px-4 py-2.5">{p.is_published ? <Badge tone="green">Published</Badge> : <Badge tone="amber">Draft</Badge>}</td>
                                <td className="px-4 py-2.5 text-right">
                                    <Link href={route('dsa.show', p.slug)} className="text-indigo-600 hover:underline">Try it</Link>
                                </td>
                            </tr>
                        ))}
                        {problems.length === 0 && (
                            <tr><td colSpan={9} className="px-4 py-8 text-center text-gray-500">No problems yet.</td></tr>
                        )}
                    </tbody>
                </table>
            </Card>
        </AdminShell>
    );
}
