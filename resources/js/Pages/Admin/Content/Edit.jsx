import AdminShell from '@/Components/Admin/AdminShell';
import { Card } from '@/Components/Learning/ui';
import { Link, useForm } from '@inertiajs/react';

export default function Edit({ lesson }) {
    const { data, setData, patch, processing, errors } = useForm({
        title: lesson.title, intuition: lesson.intuition, key_points: lesson.key_points, interview_angle: lesson.interview_angle, minutes: lesson.minutes,
    });
    const area = (name, label, rows, hint) => (
        <label className="block text-sm">
            <span className="font-medium text-gray-700">{label}</span>
            {hint && <span className="ml-2 text-xs text-gray-500">{hint}</span>}
            <textarea rows={rows} value={data[name]} onChange={(e) => setData(name, e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" />
            {errors[name] && <span className="text-xs text-rose-600">{errors[name]}</span>}
        </label>
    );

    return (
        <AdminShell
            title={`Edit lesson: ${lesson.skill}`}
            actions={<Link href={route('admin.content.index')} className="text-sm text-indigo-600 hover:underline">Back to content</Link>}
        >
            <Card>
                <form onSubmit={(e) => { e.preventDefault(); patch(route('admin.content.update', lesson.id)); }} className="space-y-5">
                    <div className="grid gap-4 md:grid-cols-4">
                        <label className="block text-sm md:col-span-3">
                            <span className="font-medium text-gray-700">Title</span>
                            <input value={data.title} onChange={(e) => setData('title', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" />
                        </label>
                        <label className="block text-sm">
                            <span className="font-medium text-gray-700">Minutes</span>
                            <input type="number" min="1" max="120" value={data.minutes} onChange={(e) => setData('minutes', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" />
                        </label>
                    </div>
                    {area('intuition', 'Intuition', 8, 'Blank line between paragraphs')}
                    {area('key_points', 'Key points', 6, 'One per line')}
                    {area('interview_angle', 'How interviewers ask this', 3)}
                    <div className="flex justify-end">
                        <button disabled={processing} className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">Save lesson</button>
                    </div>
                </form>
            </Card>
        </AdminShell>
    );
}
