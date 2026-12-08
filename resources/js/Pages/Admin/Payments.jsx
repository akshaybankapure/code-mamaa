import AdminShell, { Pagination, Table, Td } from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { Link, router } from '@inertiajs/react';

export default function Payments({ payments, filters }) {
    return (
        <AdminShell title="Payments" subtitle={`${payments.total} payments`}>
            <Card>
                <select
                    value={filters.status ?? ''}
                    onChange={(e) => router.get(route('admin.payments.index'), { status: e.target.value || null }, { preserveState: true })}
                    className="mb-4 rounded-md border-gray-300 text-sm"
                >
                    <option value="">All statuses</option>
                    <option value="paid">Paid</option>
                    <option value="created">Started, not paid</option>
                    <option value="failed">Failed</option>
                    <option value="refunded">Refunded</option>
                </select>
                <Table head={['Date', 'User', 'Plan', 'Amount', 'Gateway', 'Status', 'Country', 'Reference']} empty="No payments yet.">
                    {payments.data.map((p) => (
                        <tr key={p.id}>
                            <Td>{p.date}</Td>
                            <Td>{p.user ? <Link href={route('admin.users.show', p.user.id)} className="text-indigo-600 hover:underline">{p.user.email}</Link> : '—'}</Td>
                            <Td>{p.plan ?? '—'}</Td>
                            <Td className="tabular-nums">{p.amount}</Td>
                            <Td>{p.gateway}</Td>
                            <Td><Badge tone={p.status === 'paid' ? 'green' : p.status === 'failed' ? 'rose' : 'gray'}>{p.status}</Badge></Td>
                            <Td>{p.country_code ?? '—'}</Td>
                            <Td className="font-mono text-xs">{p.reference ?? '—'}</Td>
                        </tr>
                    ))}
                </Table>
                <Pagination links={payments.links} />
            </Card>
        </AdminShell>
    );
}
