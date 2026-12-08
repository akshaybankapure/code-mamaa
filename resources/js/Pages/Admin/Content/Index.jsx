import AdminShell, { Table, Td } from '@/Components/Admin/AdminShell';
import { Card } from '@/Components/Learning/ui';
import { Link } from '@inertiajs/react';

export default function Index({ tracks }) {
    return (
        <AdminShell title="Content" subtitle="Lessons and question coverage per skill. Edit a lesson to change what learners read.">
            {tracks.map((t) => (
                <Card key={t.id}>
                    <h3 className="mb-3 font-semibold text-gray-900">{t.name}</h3>
                    <Table head={['Skill', 'Lesson', 'Multiple choice', 'Explain-it-back', 'Last edited', '']}>
                        {t.skills.map((s) => (
                            <tr key={s.id}>
                                <Td className="font-medium">{s.name}</Td>
                                <Td>{s.lesson?.title ?? <span className="text-rose-600">Missing</span>}</Td>
                                <Td className="tabular-nums">{s.mcq}</Td>
                                <Td className="tabular-nums">{s.explain}</Td>
                                <Td>{s.lesson?.updated ?? '—'}</Td>
                                <Td className="text-right">{s.lesson && <Link href={route('admin.content.edit', s.lesson.id)} className="text-indigo-600 hover:underline">Edit lesson</Link>}</Td>
                            </tr>
                        ))}
                    </Table>
                </Card>
            ))}
        </AdminShell>
    );
}
