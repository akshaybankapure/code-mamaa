import AdminShell, { Pagination, Table, Td } from '@/Components/Admin/AdminShell';
import { Card } from '@/Components/Learning/ui';
import { Link } from '@inertiajs/react';

export default function Audit({ actions }) {
    return (
        <AdminShell title="Audit log" subtitle="Every admin and support action, newest first.">
            <Card>
                <Table head={['Date', 'By', 'Action', 'Target', 'Details', 'IP']} empty="No admin actions yet.">
                    {actions.data.map((a) => (
                        <tr key={a.id}>
                            <Td>{a.date}</Td>
                            <Td>{a.actor}</Td>
                            <Td className="font-medium">{a.action}</Td>
                            <Td>{a.target_type === 'User' ? <Link href={route('admin.users.show', a.target_id)} className="text-indigo-600 hover:underline">{a.target}</Link> : (a.target ?? '—')}</Td>
                            <Td className="max-w-md truncate text-xs" title={JSON.stringify(a.meta)}>{Object.keys(a.meta).length ? JSON.stringify(a.meta) : '—'}</Td>
                            <Td className="font-mono text-xs">{a.ip ?? '—'}</Td>
                        </tr>
                    ))}
                </Table>
                <Pagination links={actions.links} />
            </Card>
        </AdminShell>
    );
}
