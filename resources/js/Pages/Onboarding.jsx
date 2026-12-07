import InputError from '@/Components/InputError';
import InputLabel from '@/Components/InputLabel';
import PrimaryButton from '@/Components/PrimaryButton';
import TextInput from '@/Components/TextInput';
import { Card, Header, PageShell } from '@/Components/Learning/ui';
import AuthenticatedLayout from '@/Layouts/AuthenticatedLayout';
import { Head, useForm } from '@inertiajs/react';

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
                                        className={`rounded-lg border px-4 py-3 text-sm font-medium transition ${
                                            data.target_role === key
                                                ? 'border-indigo-500 bg-indigo-50 text-indigo-700 ring-2 ring-indigo-200'
                                                : 'border-gray-200 text-gray-700 hover:border-indigo-300'
                                        }`}
                                    >
                                        {label}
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
                                <InputError message={errors.hours_per_week} className="mt-2" />
                            </div>
                        </div>

                        <div className="flex justify-end">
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
