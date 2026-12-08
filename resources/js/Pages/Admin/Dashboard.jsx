import AdminShell, { Stat } from '@/Components/Admin/AdminShell';
import { BarList, DailyColumns } from '@/Components/Admin/charts';
import { Card } from '@/Components/Learning/ui';
import { Link } from '@inertiajs/react';

export default function Dashboard({ stats }) {
    const k = stats.kpis;
    const money = (v) => new Intl.NumberFormat(undefined, { style: 'currency', currency: stats.currency, maximumFractionDigits: 0 }).format(v);

    return (
        <AdminShell
            title="Analytics"
            subtitle={`Updated ${stats.generated_at}. Figures refresh every 10 minutes.`}
            actions={
                <Link href={route('admin.dashboard', { refresh: 1 })} className="text-sm text-indigo-600 hover:underline">
                    Refresh now
                </Link>
            }
        >
            <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                <Stat label="Users" value={k.users} hint={`+${k.signups_7d} this week, +${k.signups_30d} in 30 days`} />
                <Stat label="Active learners" value={k.active_7d} hint={`7 days (${k.active_30d} in 30 days)`} />
                <Stat label="Paying now" value={k.paying} hint={`${k.on_trial} on free trial`} />
                <Stat label="Trial to paid" value={`${k.conversion}%`} hint="Users who ever paid" />
                <Stat label="Revenue, 30 days" value={k.revenue_30d} hint={`${k.revenue_total} all time`} />
                <Stat label="MRR estimate" value={k.mrr} hint="Active plans spread per month" />
                <Stat label="Flagged sign-ins" value={k.flagged_logins} hint={<Link href={route('admin.security.index')} className="text-indigo-600 hover:underline">Review</Link>} />
                <Stat label="Suspended" value={k.suspended} />
            </div>

            <div className="grid gap-6 lg:grid-cols-3">
                <Card><DailyColumns data={stats.daily} field="signups" label="Sign-ups per day" /></Card>
                <Card><DailyColumns data={stats.daily} field="learners" label="Learners practising per day" /></Card>
                <Card><DailyColumns data={stats.daily} field="revenue" label="Revenue per day" format={money} /></Card>
            </div>

            <div className="grid gap-6 lg:grid-cols-3">
                <Card>
                    <h3 className="mb-4 font-semibold text-gray-900">Funnel</h3>
                    <BarList rows={stats.funnel} showShareOf={stats.funnel[0]?.value} />
                </Card>
                <Card>
                    <h3 className="mb-4 font-semibold text-gray-900">Target role</h3>
                    <BarList rows={stats.roles} />
                    <h3 className="mb-4 mt-6 font-semibold text-gray-900">Top countries</h3>
                    <BarList rows={stats.countries} />
                </Card>
                <Card>
                    <h3 className="mb-4 font-semibold text-gray-900">Learning, last 7 days</h3>
                    <dl className="grid grid-cols-2 gap-4 text-sm">
                        <div><dt className="text-gray-500">Practice answers</dt><dd className="text-xl font-semibold tabular-nums">{stats.learning.practice_7d}</dd></div>
                        <div><dt className="text-gray-500">Mock interviews</dt><dd className="text-xl font-semibold tabular-nums">{stats.learning.mocks_7d}</dd></div>
                        <div><dt className="text-gray-500">Avg practice score (30d)</dt><dd className="text-xl font-semibold tabular-nums">{stats.learning.avg_practice_score_30d}%</dd></div>
                        <div><dt className="text-gray-500">Avg mock score (30d)</dt><dd className="text-xl font-semibold tabular-nums">{stats.learning.avg_mock_score_30d}%</dd></div>
                    </dl>
                </Card>
            </div>
        </AdminShell>
    );
}
