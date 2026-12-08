import AdminShell, { FlagList, Pagination, Stat, Table, Td } from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { Link, router, useForm } from '@inertiajs/react';
import { useState } from 'react';

const VIEWS = { flagged: 'Needs review', failed: 'Failed sign-ins', all: 'All events' };

export default function Security({ events, filters, flagLabels, summary, topFailedIps, blocks, geoDriver }) {
    const [q, setQ] = useState(filters.q ?? '');
    const blockForm = useForm({ ip: '', reason: '', days: '' });
    const apply = (next) => router.get(route('admin.security.index'), { ...filters, ...next }, { preserveState: true, replace: true });
    const block = (ip) => blockForm.setData({ ip, reason: 'Suspicious sign-in activity', days: '' });

    return (
        <AdminShell title="Security" subtitle="Sign-in activity, locations and suspicious patterns.">
            {geoDriver === 'none' && (
                <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
                    Location lookup is off, so country-based flags will not fire. Set <code>GEOIP_DRIVER=ipinfo</code> with a free IPinfo Lite token, or <code>header</code> behind a CDN that sends a country header.
                </div>
            )}

            <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                <Stat label="Sign-ins, 7 days" value={summary.logins_7d} />
                <Stat label="Failed, 7 days" value={summary.failed_7d} />
                <Stat label="Flagged, open" value={summary.flagged_open} />
                <Stat label="Blocked IPs" value={summary.blocked_ips} />
            </div>

            <div className="grid gap-6 lg:grid-cols-3">
                <Card className="lg:col-span-2">
                    <div className="mb-4 flex flex-wrap items-center gap-2">
                        {Object.entries(VIEWS).map(([k, v]) => (
                            <button key={k} onClick={() => apply({ view: k })}
                                className={`rounded-md px-3 py-1.5 text-sm font-medium ${filters.view === k ? 'bg-gray-900 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}>
                                {v}
                            </button>
                        ))}
                        <form onSubmit={(e) => { e.preventDefault(); apply({ q: q || null }); }} className="ml-auto">
                            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="IP, email or country code" className="w-56 rounded-md border-gray-300 text-sm" />
                        </form>
                    </div>
                    <Table head={['Date', 'Event', 'Account', 'IP', 'Location', 'Flags', '']} empty="Nothing to review.">
                        {events.data.map((e) => (
                            <tr key={e.id} className={e.suspicious && !e.reviewed ? 'bg-amber-50/50' : ''}>
                                <Td>{e.date}</Td>
                                <Td><Badge tone={e.type === 'failed' || e.type === 'blocked' ? 'rose' : 'gray'}>{e.type}</Badge></Td>
                                <Td>{e.user ? <Link href={route('admin.users.show', e.user.id)} className="text-indigo-600 hover:underline">{e.user.email}</Link> : (e.email ?? '—')}</Td>
                                <Td className="font-mono text-xs">{e.ip}</Td>
                                <Td title={e.network ?? ''}>{e.country ?? e.country_code ?? '—'}</Td>
                                <Td><FlagList flags={e.flags} labels={flagLabels} /></Td>
                                <Td className="space-x-3 text-right">
                                    {e.suspicious && !e.reviewed && (
                                        <button onClick={() => router.post(route('admin.security.review', e.id), {}, { preserveScroll: true })} className="text-indigo-600 hover:underline">Mark reviewed</button>
                                    )}
                                    <button onClick={() => block(e.ip)} className="text-rose-600 hover:underline">Block IP</button>
                                </Td>
                            </tr>
                        ))}
                    </Table>
                    <Pagination links={events.links} />
                </Card>

                <div className="space-y-6">
                    <Card>
                        <h3 className="font-semibold text-gray-900">Block an IP</h3>
                        <form onSubmit={(e) => { e.preventDefault(); blockForm.post(route('admin.security.block'), { preserveScroll: true, onSuccess: () => blockForm.reset() }); }} className="mt-3 space-y-2">
                            <input value={blockForm.data.ip} onChange={(e) => blockForm.setData('ip', e.target.value)} placeholder="IP address" className="w-full rounded-md border-gray-300 font-mono text-sm" />
                            {blockForm.errors.ip && <p className="text-xs text-rose-600">{blockForm.errors.ip}</p>}
                            <input value={blockForm.data.reason} onChange={(e) => blockForm.setData('reason', e.target.value)} placeholder="Reason" className="w-full rounded-md border-gray-300 text-sm" />
                            <input type="number" min="1" value={blockForm.data.days} onChange={(e) => blockForm.setData('days', e.target.value)} placeholder="Days (empty = permanent)" className="w-full rounded-md border-gray-300 text-sm" />
                            <button disabled={blockForm.processing} className="w-full rounded-md bg-rose-600 px-4 py-2 text-sm font-semibold text-white hover:bg-rose-500 disabled:opacity-50">Block</button>
                        </form>
                        {blocks.length > 0 && (
                            <ul className="mt-4 divide-y divide-gray-100 text-sm">
                                {blocks.map((b) => (
                                    <li key={b.id} className="flex items-center justify-between py-2">
                                        <span>
                                            <span className="font-mono text-xs">{b.ip}</span>
                                            <span className="block text-xs text-gray-500">{b.reason ?? 'No reason'} · {b.expires ? `until ${b.expires}` : 'permanent'}</span>
                                        </span>
                                        <button onClick={() => router.delete(route('admin.security.unblock', b.id), { preserveScroll: true })} className="text-xs text-indigo-600 hover:underline">Unblock</button>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </Card>
                    <Card>
                        <h3 className="font-semibold text-gray-900">Most failed sign-ins, 7 days</h3>
                        {topFailedIps.length === 0 ? <p className="mt-2 text-sm text-gray-500">None.</p> : (
                            <ul className="mt-3 divide-y divide-gray-100 text-sm">
                                {topFailedIps.map((r) => (
                                    <li key={r.ip} className="flex justify-between py-1.5">
                                        <button onClick={() => apply({ q: r.ip, view: 'all' })} className="font-mono text-xs text-indigo-600 hover:underline">{r.ip}</button>
                                        <span className="tabular-nums text-gray-700">{r.attempts} {r.country_code && `· ${r.country_code}`}</span>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </Card>
                </div>
            </div>
        </AdminShell>
    );
}
