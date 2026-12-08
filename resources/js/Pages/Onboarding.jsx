import InputError from '@/Components/InputError';
import InputLabel from '@/Components/InputLabel';
import PrimaryButton from '@/Components/PrimaryButton';
import TextInput from '@/Components/TextInput';
import { Card, Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, useForm } from '@inertiajs/react';

const ROLE_INFO = {
    ml_engineer: { icon: '◆', blurb: 'Models in production: ML theory, coding, system design and MLOps.' },
    ai_engineer: { icon: '✦', blurb: 'LLM products: RAG, evaluation, fine-tuning and LLM system design.' },
    data_scientist: { icon: '∑', blurb: 'Statistics, experiments, SQL and product sense, plus core ML.' },
};

const STEPS = ['Your target', 'Quick assessment', 'Your plan'];

function weeksFromNow(weeks) {
    const d = new Date();
    d.setDate(d.getDate() + weeks * 7);
    return d.toISOString().slice(0, 10);
}

function Chip({ active, onClick, children }) {
    return (
        <button
            type="button"
            onClick={onClick}
            className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                active ? 'border-indigo-500 bg-indigo-50 text-indigo-700' : 'border-gray-200 text-gray-600 hover:border-indigo-300'
            }`}
        >
            {children}
        </button>
    );
}

export default function Onboarding({ roles, seniorities, profile, isEditing }) {
    const { data, setData, post, processing, errors } = useForm({
        target_role: profile.target_role ?? '',
        seniority: profile.seniority ?? 'senior',
        interview_date: profile.interview_date ?? '',
        hours_per_week: profile.hours_per_week ?? 8,
    });

    const submit = (e) => {
        e.preventDefault();
        post(route('onboarding.store'));
    };

    return (
        <AuthenticatedLayout
            header={
                <Header
                    title={isEditing ? 'Goals and schedule' : 'Set your target'}
                    subtitle="Takes a minute. These set your deadline and the bar your readiness score is measured against."
                />
            }
        >
            <Head title="Your target" />
            <PageShell narrow>
                {!isEditing && (
                    <ol className="flex items-center gap-2 text-xs font-medium sm:text-sm">
                        {STEPS.map((step, i) => (
                            <li key={step} className="flex flex-1 items-center gap-2">
                                <span className={`grid h-6 w-6 shrink-0 place-items-center rounded-full text-xs ${i === 0 ? 'bg-indigo-600 text-white' : 'bg-gray-200 text-gray-600'}`}>{i + 1}</span>
                                <span className={i === 0 ? 'text-gray-900' : 'text-gray-500'}>{step}</span>
                                {i < STEPS.length - 1 && <span className="h-px flex-1 bg-gray-200" />}
                            </li>
                        ))}
                    </ol>
                )}
                <Card>
                    <form onSubmit={submit} className="space-y-6">
                        <div>
                            <InputLabel value="Which role are you interviewing for?" />
                            <div className="mt-2 grid gap-3 sm:grid-cols-3">
                                {Object.entries(roles).map(([key, label]) => (
                                    <button
                                        type="button"
                                        key={key}
                                        onClick={() => setData('target_role', key)}
                                        className={`rounded-xl border p-4 text-left transition ${
                                            data.target_role === key
                                                ? 'border-indigo-500 bg-indigo-50 ring-2 ring-indigo-200'
                                                : 'border-gray-200 hover:border-indigo-300'
                                        }`}
                                    >
                                        <span className="grid h-8 w-8 place-items-center rounded-lg bg-indigo-100 text-sm text-indigo-700">{ROLE_INFO[key]?.icon ?? '•'}</span>
                                        <span className={`mt-3 block text-sm font-semibold ${data.target_role === key ? 'text-indigo-700' : 'text-gray-900'}`}>{label}</span>
                                        {ROLE_INFO[key] && <span className="mt-1 block text-xs leading-relaxed text-gray-500">{ROLE_INFO[key].blurb}</span>}
                                    </button>
                                ))}
                            </div>
                            <InputError message={errors.target_role} className="mt-2" />
                        </div>

                        <div>
                            <InputLabel htmlFor="seniority" value="Level you are targeting" />
                            <select
                                id="seniority"
                                value={data.seniority}
                                onChange={(e) => setData('seniority', e.target.value)}
                                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                            >
                                {Object.entries(seniorities).map(([key, label]) => (
                                    <option key={key} value={key}>{label}</option>
                                ))}
                            </select>
                            <InputError message={errors.seniority} className="mt-2" />
                        </div>

                        <div className="grid gap-6 sm:grid-cols-2">
                            <div>
                                <InputLabel htmlFor="interview_date" value="Interview date (optional)" />
                                <TextInput
                                    id="interview_date"
                                    type="date"
                                    value={data.interview_date}
                                    onChange={(e) => setData('interview_date', e.target.value)}
                                    className="mt-1 block w-full"
                                />
                                <div className="mt-2 flex flex-wrap gap-1.5">
                                    {[2, 4, 8].map((w) => (
                                        <Chip key={w} active={data.interview_date === weeksFromNow(w)} onClick={() => setData('interview_date', weeksFromNow(w))}>
                                            In {w} weeks
                                        </Chip>
                                    ))}
                                    <Chip active={!data.interview_date} onClick={() => setData('interview_date', '')}>Not sure</Chip>
                                </div>
                                <p className="mt-1 text-xs text-gray-500">No date yet? We plan for six weeks.</p>
                                <InputError message={errors.interview_date} className="mt-2" />
                            </div>
                            <div>
                                <InputLabel htmlFor="hours_per_week" value="Study hours per week" />
                                <TextInput
                                    id="hours_per_week"
                                    type="number"
                                    min="1"
                                    max="60"
                                    value={data.hours_per_week}
                                    onChange={(e) => setData('hours_per_week', e.target.value)}
                                    className="mt-1 block w-full"
                                />
                                <div className="mt-2 flex flex-wrap gap-1.5">
                                    {[[4, 'Light'], [8, 'Steady'], [15, 'Intense']].map(([h, label]) => (
                                        <Chip key={h} active={Number(data.hours_per_week) === h} onClick={() => setData('hours_per_week', h)}>
                                            {label} · {h}h
                                        </Chip>
                                    ))}
                                </div>
                                <InputError message={errors.hours_per_week} className="mt-2" />
                            </div>
                        </div>

                        <div className="flex items-center justify-end gap-4">
                            {!isEditing && <span className="text-xs text-gray-500">Next: a short adaptive assessment, about half an hour.</span>}
                            <PrimaryButton disabled={processing || !data.target_role}>
                                {isEditing ? 'Save changes' : 'Continue'}
                            </PrimaryButton>
                        </div>
                    </form>
                </Card>
            </PageShell>
        </AuthenticatedLayout>
    );
}
