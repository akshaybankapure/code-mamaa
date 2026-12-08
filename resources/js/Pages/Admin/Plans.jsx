import AdminShell from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { useForm } from '@inertiajs/react';
import { useState } from 'react';

const BLANK = { slug: '', name: '', description: '', price: '', currency: 'INR', duration_days: 30, features: '', is_active: true, sort_order: 0 };

export default function Plans({ plans }) {
    const [adding, setAdding] = useState(false);

    return (
        <AdminShell
            title="Plans"
            subtitle="Prices learners see on the billing page. Each purchase adds the plan's days of access."
            actions={!adding && <button onClick={() => setAdding(true)} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">New plan</button>}
        >
            {adding && <PlanForm plan={BLANK} onDone={() => setAdding(false)} />}
            {plans.length === 0 && !adding && (
                <Card><p className="text-sm text-gray-500">No plans yet. Run <code>php artisan db:seed --class=PlanSeeder</code> or add one.</p></Card>
            )}
            {plans.map((p) => <PlanForm key={p.id} plan={p} />)}
        </AdminShell>
    );
}

function PlanForm({ plan, onDone }) {
    const isNew = !plan.id;
    const { data, setData, post, patch, processing, errors, isDirty } = useForm({
        slug: plan.slug, name: plan.name, description: plan.description ?? '', price: plan.price, currency: plan.currency,
        duration_days: plan.duration_days, features: plan.features ?? '', is_active: plan.is_active, sort_order: plan.sort_order,
    });
    const submit = (e) => {
        e.preventDefault();
        if (isNew) post(route('admin.plans.store'), { preserveScroll: true, onSuccess: onDone });
        else patch(route('admin.plans.update', plan.id), { preserveScroll: true });
    };
    const field = (name, label, props = {}) => (
        <label className="block text-sm">
            <span className="text-gray-600">{label}</span>
            <input value={data[name]} onChange={(e) => setData(name, e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" {...props} />
            {errors[name] && <span className="text-xs text-rose-600">{errors[name]}</span>}
        </label>
    );

    return (
        <Card>
            <form onSubmit={submit} className="space-y-4">
                <div className="flex items-center justify-between">
                    <h3 className="font-semibold text-gray-900">{isNew ? 'New plan' : plan.name}</h3>
                    <div className="flex items-center gap-2">
                        {!isNew && <Badge tone="gray">{plan.sales} sold</Badge>}
                        {!isNew && (data.is_active ? <Badge tone="green">Live</Badge> : <Badge>Hidden</Badge>)}
                    </div>
                </div>
                <div className="grid gap-4 md:grid-cols-4">
                    {field('name', 'Name')}
                    {field('slug', 'Slug')}
                    {field('price', 'Price (major units, e.g. 999)', { type: 'number', step: '0.01', min: '1' })}
                    {field('currency', 'Currency', { maxLength: 3 })}
                    {field('duration_days', 'Access days', { type: 'number', min: '1' })}
                    {field('sort_order', 'Order', { type: 'number', min: '0' })}
                    <div className="md:col-span-2">{field('description', 'Short description')}</div>
                </div>
                <label className="block text-sm">
                    <span className="text-gray-600">Features, one per line</span>
                    <textarea rows={3} value={data.features} onChange={(e) => setData('features', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" />
                </label>
                <div className="flex items-center justify-between">
                    <label className="flex items-center gap-2 text-sm text-gray-700">
                        <input type="checkbox" checked={data.is_active} onChange={(e) => setData('is_active', e.target.checked)} className="rounded border-gray-300 text-indigo-600" />
                        Show on the billing page
                    </label>
                    <div className="flex gap-2">
                        {isNew && <button type="button" onClick={onDone} className="rounded-md px-4 py-2 text-sm text-gray-600 hover:bg-gray-100">Cancel</button>}
                        <button disabled={processing || (!isNew && !isDirty)} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-40">
                            {isNew ? 'Create plan' : 'Save'}
                        </button>
                    </div>
                </div>
            </form>
        </Card>
    );
}
