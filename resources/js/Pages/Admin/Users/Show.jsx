import AdminShell, { FlagList, Table, Td } from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { Link, router, useForm } from '@inertiajs/react';

export default function Show({ member, access, readiness, activity, payments, logins, audit, roles, plans, can }) {
    const suspendForm = useForm({ reason: '' });
    const grantForm = useForm({ days: 30, plan_id: '', note: '' });

    return (
        <AdminShell
            title={member.name}
            subtitle={member.email}
            actions={<Link href={route('admin.users.index')} className="text-sm text-indigo-600 hover:underline">All users</Link>}
        >
            {member.suspended_at && (
                <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
                    Suspended since {member.suspended_at}: {member.suspension_reason}
                </div>
            )}

            <div className="grid gap-6 lg:grid-cols-3">
                <Card>
                    <h3 className="font-semibold text-gray-900">Profile</h3>
                    <dl className="mt-3 space-y-1.5 text-sm">
                        <Row k="Role">{roles[member.role]}</Row>
                        <Row k="Email verified">{member.verified ? 'Yes' : 'No'}</Row>
                        <Row k="Target role">{member.target_role ?? '—'}</Row>
                        <Row k="Level">{member.seniority ?? '—'}</Row>
                        <Row k="Interview date">{member.interview_date ?? '—'}</Row>
                        <Row k="Joined">{member.joined}</Row>
                        <Row k="Last sign-in">{member.last_login ?? '—'}</Row>
                        <Row k="Last IP">{member.last_login_ip ?? '—'} {member.country_code && `(${member.country_code})`}</Row>
                        <Row k="Last seen">{member.last_seen ?? 'Never'}</Row>
                    </dl>
                </Card>

                <Card>
                    <h3 className="font-semibold text-gray-900">Access</h3>
                    <dl className="mt-3 space-y-1.5 text-sm">
                        <Row k="Status">{access.has_access ? <Badge tone="green">Has access</Badge> : <Badge>No access</Badge>}</Row>
                        <Row k="Plan">{access.plan ?? (access.on_trial ? 'Free trial' : '—')}</Row>
                        <Row k="Trial ends">{access.trial_ends_at ?? '—'}</Row>
                        <Row k="Paid access until">{access.access_until ?? '—'}</Row>
                    </dl>
                    <h3 className="mt-6 font-semibold text-gray-900">Learning</h3>
                    <dl className="mt-3 space-y-1.5 text-sm">
                        <Row k="Readiness">{readiness === null ? '—' : `${readiness}%`}</Row>
                        <Row k="Assessments">{activity.assessments}</Row>
                        <Row k="Practice answers">{activity.practice}</Row>
                        <Row k="Mock interviews">{activity.mocks}</Row>
                    </dl>
                </Card>

                <Card className="space-y-6">
                    {can.suspend && (
                        member.suspended_at ? (
                            <button
                                onClick={() => router.post(route('admin.users.unsuspend', member.id), {}, { preserveScroll: true })}
                                className="w-full rounded-md bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500"
                            >
                                Lift suspension
                            </button>
                        ) : (
                            <form onSubmit={(e) => { e.preventDefault(); suspendForm.post(route('admin.users.suspend', member.id), { preserveScroll: true, onSuccess: () => suspendForm.reset() }); }}>
                                <h3 className="font-semibold text-gray-900">Suspend account</h3>
                                <input
                                    value={suspendForm.data.reason}
                                    onChange={(e) => suspendForm.setData('reason', e.target.value)}
                                    placeholder="Reason (shown in the audit log)"
                                    className="mt-2 w-full rounded-md border-gray-300 text-sm"
                                />
                                {suspendForm.errors.reason && <p className="mt-1 text-xs text-rose-600">{suspendForm.errors.reason}</p>}
                                <button disabled={suspendForm.processing} className="mt-2 w-full rounded-md bg-rose-600 px-4 py-2 text-sm font-semibold text-white hover:bg-rose-500 disabled:opacity-50">
                                    Suspend and sign out
                                </button>
                            </form>
                        )
                    )}

                    {can.manage && (
                        <>
                            <div>
                                <h3 className="font-semibold text-gray-900">Role</h3>
                                <select
                                    value={member.role}
                                    onChange={(e) => router.patch(route('admin.users.role', member.id), { role: e.target.value }, { preserveScroll: true })}
                                    className="mt-2 w-full rounded-md border-gray-300 text-sm"
                                >
                                    {Object.entries(roles).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                                </select>
                                <p className="mt-1 text-xs text-gray-500">Support can view users and suspend learners. Admins can also change roles, plans and content.</p>
                            </div>
                            <form onSubmit={(e) => { e.preventDefault(); grantForm.post(route('admin.users.grant', member.id), { preserveScroll: true }); }}>
                                <h3 className="font-semibold text-gray-900">Grant access</h3>
                                <div className="mt-2 flex gap-2">
                                    <input type="number" min="1" max="730" value={grantForm.data.days} onChange={(e) => grantForm.setData('days', e.target.value)} className="w-24 rounded-md border-gray-300 text-sm" />
                                    <span className="self-center text-sm text-gray-500">days as</span>
                                    <select value={grantForm.data.plan_id} onChange={(e) => grantForm.setData('plan_id', e.target.value)} className="flex-1 rounded-md border-gray-300 text-sm">
                                        <option value="">Complimentary</option>
                                        {plans.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
                                    </select>
                                </div>
                                <input value={grantForm.data.note} onChange={(e) => grantForm.setData('note', e.target.value)} placeholder="Note, e.g. refund goodwill" className="mt-2 w-full rounded-md border-gray-300 text-sm" />
                                {grantForm.errors.days && <p className="mt-1 text-xs text-rose-600">{grantForm.errors.days}</p>}
                                <button disabled={grantForm.processing} className="mt-2 w-full rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Grant</button>
                            </form>
                        </>
                    )}
                </Card>
            </div>

            <Card>
                <h3 className="mb-3 font-semibold text-gray-900">Payments</h3>
                <Table head={['Date', 'Plan', 'Amount', 'Gateway', 'Status', 'Reference']} empty="No payments.">
                    {payments.map((p) => (
                        <tr key={p.id}>
                            <Td>{p.date}</Td><Td>{p.plan ?? '—'}</Td><Td className="tabular-nums">{p.amount}</Td>
                            <Td>{p.gateway}</Td><Td><Badge tone={p.status === 'paid' ? 'green' : p.status === 'failed' ? 'rose' : 'gray'}>{p.status}</Badge></Td>
                            <Td className="font-mono text-xs">{p.reference ?? '—'}</Td>
                        </tr>
                    ))}
                </Table>
            </Card>

            <Card>
                <h3 className="mb-3 font-semibold text-gray-900">Sign-in history</h3>
                <Table head={['Date', 'Event', 'IP', 'Country', 'Network', 'Flags']} empty="No sign-ins recorded.">
                    {logins.map((e) => (
                        <tr key={e.id} className={e.suspicious ? 'bg-amber-50/50' : ''}>
                            <Td>{e.date}</Td><Td>{e.type}</Td><Td className="font-mono text-xs">{e.ip}</Td>
                            <Td>{e.country ?? e.country_code ?? '—'}</Td><Td>{e.network ?? '—'}</Td>
                            <Td><FlagList flags={e.flags} /></Td>
                        </tr>
                    ))}
                </Table>
            </Card>

            <Card>
                <h3 className="mb-3 font-semibold text-gray-900">Admin actions on this account</h3>
                <Table head={['Date', 'By', 'Action', 'Details']} empty="None.">
                    {audit.map((a) => (
                        <tr key={a.id}><Td>{a.date}</Td><Td>{a.actor}</Td><Td>{a.action}</Td><Td className="text-xs">{JSON.stringify(a.meta)}</Td></tr>
                    ))}
                </Table>
            </Card>
        </AdminShell>
    );
}

function Row({ k, children }) {
    return (
        <div className="flex justify-between gap-4">
            <dt className="text-gray-500">{k}</dt>
            <dd className="text-right text-gray-900">{children}</dd>
        </div>
    );
}
