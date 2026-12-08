import AdminShell, { ACCESS_TONE, Pagination, Table, Td } from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { Link, router } from '@inertiajs/react';
import { useState } from 'react';

export default function Index({ users, filters, roles }) {
    const [q, setQ] = useState(filters.q ?? '');
    const apply = (next) => router.get(route('admin.users.index'), { ...filters, ...next }, { preserveState: true, replace: true });

    return (
        <AdminShell title="Users" subtitle={`${users.total} accounts`}>
            <Card>
                <div className="mb-4 flex flex-wrap items-center gap-3">
                    <form onSubmit={(e) => { e.preventDefault(); apply({ q: q || null }); }} className="flex gap-2">
                        <input
                            value={q}
                            onChange={(e) => setQ(e.target.value)}
                            placeholder="Name, email or IP"
                            className="w-64 rounded-md border-gray-300 text-sm shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                        />
                        <button className="rounded-md bg-gray-800 px-3 py-2 text-sm font-medium text-white">Search</button>
                    </form>
                    <select value={filters.status ?? ''} onChange={(e) => apply({ status: e.target.value || null })} className="rounded-md border-gray-300 text-sm">
                        <option value="">Any access</option>
                        <option value="trial">On trial</option>
                        <option value="paid">Paying</option>
                        <option value="expired">Expired</option>
                        <option value="suspended">Suspended</option>
                    </select>
                    <select value={filters.role ?? ''} onChange={(e) => apply({ role: e.target.value || null })} className="rounded-md border-gray-300 text-sm">
                        <option value="">Any role</option>
                        {Object.entries(roles).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                    </select>
                </div>

                <Table head={['Name', 'Email', 'Access', 'Role', 'Target', 'Country', 'Last seen', 'Joined']} empty="No users match.">
                    {users.data.map((u) => (
                        <tr key={u.id} className="hover:bg-gray-50">
                            <Td><Link href={route('admin.users.show', u.id)} className="font-medium text-indigo-600 hover:underline">{u.name}</Link></Td>
                            <Td>{u.email}</Td>
                            <Td><Badge tone={ACCESS_TONE[u.access]}>{u.access}</Badge></Td>
                            <Td>{u.role !== 'learner' ? <Badge tone="amber">{roles[u.role]}</Badge> : 'Learner'}</Td>
                            <Td>{u.target_role ?? '—'}</Td>
                            <Td>{u.country_code ?? '—'}</Td>
                            <Td>{u.last_seen ?? 'Never'}</Td>
                            <Td>{u.joined}</Td>
                        </tr>
                    ))}
                </Table>
                <Pagination links={users.links} />
            </Card>
        </AdminShell>
    );
}
