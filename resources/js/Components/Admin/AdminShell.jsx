import { Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, Link, usePage } from '@inertiajs/react';

const TABS = [
    { label: 'Analytics', route: 'admin.dashboard', match: 'admin.dashboard' },
    { label: 'Users', route: 'admin.users.index', match: 'admin.users.*' },
    { label: 'Payments', route: 'admin.payments.index', match: 'admin.payments.*' },
    { label: 'Security', route: 'admin.security.index', match: 'admin.security.*' },
    { label: 'Plans', route: 'admin.plans.index', match: 'admin.plans.*', admin: true },
    { label: 'Content', route: 'admin.content.index', match: 'admin.content.*', admin: true },
    { label: 'DSA problems', route: 'admin.dsa.index', match: 'admin.dsa.*', admin: true },
    { label: 'Free library', route: 'admin.library.index', match: 'admin.library.*', admin: true },
    { label: 'Audit log', route: 'admin.audit', match: 'admin.audit' },
];

export default function AdminShell({ title, subtitle, actions, children }) {
    const { auth } = usePage().props;

    return (
        <AuthenticatedLayout
            header={
                <div className="space-y-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                        <Header title={title} subtitle={subtitle} />
                        {actions}
                    </div>
                    <nav className="-mb-2 flex flex-wrap gap-1 text-sm">
                        {TABS.filter((t) => !t.admin || auth.user.is_admin).map((t) => (
                            <Link
                                key={t.route}
                                href={route(t.route)}
                                className={`rounded-md px-3 py-1.5 font-medium ${
                                    route().current(t.match)
                                        ? 'bg-indigo-50 text-indigo-700'
                                        : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
                                }`}
                            >
                                {t.label}
                            </Link>
                        ))}
                    </nav>
                </div>
            }
        >
            <Head title={`Admin · ${title}`} />
            <PageShell>{children}</PageShell>
        </AuthenticatedLayout>
    );
}

export function Pagination({ links }) {
    if (!links || links.length <= 3) return null;
    return (
        <div className="mt-4 flex flex-wrap gap-1 text-sm">
            {links.map((l, i) => (
                <Link
                    key={i}
                    href={l.url ?? '#'}
                    preserveScroll
                    className={`rounded px-2.5 py-1 ${
                        l.active ? 'bg-indigo-600 text-white' : l.url ? 'text-gray-700 hover:bg-gray-100' : 'text-gray-300'
                    }`}
                    dangerouslySetInnerHTML={{ __html: l.label }}
                />
            ))}
        </div>
    );
}

export function Stat({ label, value, hint }) {
    return (
        <div className="rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
            <div className="text-xs font-medium uppercase tracking-wide text-gray-500">{label}</div>
            <div className="mt-1 text-2xl font-semibold tabular-nums text-gray-900">{value}</div>
            {hint && <div className="mt-0.5 text-xs text-gray-500">{hint}</div>}
        </div>
    );
}

export function Table({ head, children, empty = 'Nothing here yet.' }) {
    const rows = Array.isArray(children) ? children.filter(Boolean) : children;
    return (
        <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-gray-200 text-sm">
                <thead>
                    <tr>
                        {head.map((h) => (
                            <th key={h} className="whitespace-nowrap px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-gray-500">
                                {h}
                            </th>
                        ))}
                    </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                    {rows && (!Array.isArray(rows) || rows.length > 0) ? (
                        rows
                    ) : (
                        <tr>
                            <td colSpan={head.length} className="px-3 py-6 text-center text-gray-500">{empty}</td>
                        </tr>
                    )}
                </tbody>
            </table>
        </div>
    );
}

export function Td({ children, className = '' }) {
    return <td className={`whitespace-nowrap px-3 py-2 text-gray-700 ${className}`}>{children}</td>;
}

export const ACCESS_TONE = { paid: 'green', trial: 'indigo', expired: 'gray', suspended: 'rose', staff: 'amber' };

export const FLAG_LABELS = {
    new_country: 'New country',
    impossible_travel: 'Fast country change',
    many_ips: 'Many IPs (sharing?)',
    shared_ip: 'Many accounts on IP',
    failed_burst: 'Failed-login burst',
    hosting_network: 'VPN / datacenter',
    tor: 'Tor',
    blocked_country: 'Blocked country',
};

export function FlagList({ flags, labels = {} }) {
    if (!flags?.length) return <span className="text-gray-400">—</span>;
    return (
        <span className="flex flex-wrap gap-1">
            {flags.map((f) => (
                <span key={f} title={labels[f] ?? FLAG_LABELS[f]} className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800">
                    <span aria-hidden>⚠</span>
                    {FLAG_LABELS[f] ?? f}
                </span>
            ))}
        </span>
    );
}
