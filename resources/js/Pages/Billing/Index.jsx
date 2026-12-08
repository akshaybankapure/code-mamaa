import { Badge, Card, Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, router } from '@inertiajs/react';
import { useState } from 'react';

function xsrfToken() {
    const match = document.cookie.match(/(?:^|; )XSRF-TOKEN=([^;]*)/);
    return match ? decodeURIComponent(match[1]) : '';
}

function loadScript(src) {
    return new Promise((resolve, reject) => {
        if (document.querySelector(`script[src="${src}"]`)) return resolve();
        const s = document.createElement('script');
        s.src = src;
        s.onload = resolve;
        s.onerror = () => reject(new Error('Could not load the payment window.'));
        document.body.appendChild(s);
    });
}

export default function Billing({ status, plans, payments }) {
    const [busy, setBusy] = useState(null);
    const [error, setError] = useState(null);

    const buy = async (plan) => {
        setBusy(plan.id);
        setError(null);
        try {
            const res = await fetch(route('billing.checkout'), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', Accept: 'application/json', 'X-XSRF-TOKEN': xsrfToken() },
                credentials: 'same-origin',
                body: JSON.stringify({ plan_id: plan.id }),
            });
            const body = await res.json();
            if (!res.ok) throw new Error(body.message ?? 'Checkout failed. Please try again.');

            if (body.type === 'redirect') {
                window.location.href = body.url;
                return;
            }

            if (body.type === 'razorpay') {
                await loadScript('https://checkout.razorpay.com/v1/checkout.js');
                const rzp = new window.Razorpay({
                    ...body.options,
                    theme: { color: '#4f46e5' },
                    handler: (resp) => router.post(route('billing.confirm', body.payment_id), resp),
                    modal: { ondismiss: () => setBusy(null) },
                });
                rzp.on('payment.failed', (r) => setError(r.error?.description ?? 'Payment failed.'));
                rzp.open();
            }
        } catch (e) {
            setError(e.message);
            setBusy(null);
        }
    };

    return (
        <AuthenticatedLayout header={<Header title="Plan and billing" subtitle="One-time payments. No auto-renewal: buy again whenever you want more time." />}>
            <Head title="Billing" />
            <PageShell narrow>
                <Card>
                    <div className="flex flex-wrap items-center justify-between gap-3">
                        <div>
                            <div className="text-sm text-gray-500">Your access</div>
                            <div className="mt-1 text-lg font-semibold text-gray-900">
                                {!status.enforced ? 'Full access' : status.plan
                                    ? `${status.plan}, until ${status.access_until}`
                                    : status.on_trial
                                        ? `Free trial, ${status.trial_days_left} day${status.trial_days_left === 1 ? '' : 's'} left`
                                        : 'No active plan'}
                            </div>
                        </div>
                        {status.has_access ? <Badge tone="green">Active</Badge> : <Badge tone="rose">Expired</Badge>}
                    </div>
                    {status.plan && status.access_until && (
                        <p className="mt-2 text-sm text-gray-500">Buying another plan now adds its days after {status.access_until}.</p>
                    )}
                </Card>

                {error && <div className="rounded-md bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</div>}

                <div className="grid gap-6 md:grid-cols-2">
                    {plans.map((plan) => (
                        <Card key={plan.id} className="flex flex-col">
                            <h3 className="text-lg font-semibold text-gray-900">{plan.name}</h3>
                            {plan.description && <p className="mt-1 text-sm text-gray-500">{plan.description}</p>}
                            <div className="mt-4 text-3xl font-semibold tabular-nums text-gray-900">{plan.price}</div>
                            <div className="text-sm text-gray-500">{plan.duration_days} days of access</div>
                            <ul className="mt-4 flex-1 space-y-1.5 text-sm text-gray-700">
                                {plan.features.map((f) => (
                                    <li key={f} className="flex gap-2"><span className="text-emerald-600">✓</span>{f}</li>
                                ))}
                            </ul>
                            <button
                                onClick={() => buy(plan)}
                                disabled={busy !== null}
                                className="mt-6 rounded-md bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                            >
                                {busy === plan.id ? 'Opening checkout...' : `Buy ${plan.name}`}
                            </button>
                        </Card>
                    ))}
                    {plans.length === 0 && <Card><p className="text-sm text-gray-500">Plans are not available yet.</p></Card>}
                </div>

                {payments.length > 0 && (
                    <Card>
                        <h3 className="font-semibold text-gray-900">Payment history</h3>
                        <ul className="mt-3 divide-y divide-gray-100 text-sm">
                            {payments.map((p) => (
                                <li key={p.id} className="flex justify-between py-2">
                                    <span>{p.plan} · {p.date}</span>
                                    <span className="tabular-nums text-gray-700">{p.amount} {p.status === 'refunded' && <Badge tone="amber">Refunded</Badge>}</span>
                                </li>
                            ))}
                        </ul>
                    </Card>
                )}
            </PageShell>
        </AuthenticatedLayout>
    );
}
