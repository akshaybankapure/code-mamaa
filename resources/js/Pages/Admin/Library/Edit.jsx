import AdminShell from '@/Components/Admin/AdminShell';
import { Badge, Card } from '@/Components/Learning/ui';
import { Link, router, useForm } from '@inertiajs/react';
import { send } from '@/Components/Content/api';
import { useEffect, useState } from 'react';

const STARTER = `One or two sentences that answer the question directly. This becomes the page summary.

## First section

Text, lists, tables and code blocks are all fine.

## Frequently asked questions

### A question people search for?
A short answer. Questions here are also sent to search engines as FAQ data.
`;

export default function Edit({ page, sections, tracks }) {
    const isNew = !page;
    const { data, setData, post, put, processing, errors } = useForm({
        section: page?.section ?? sections[0].key,
        slug: page?.slug ?? '',
        title: page?.title ?? '',
        description: page?.description ?? '',
        track: page?.track ?? '',
        related: page?.related ?? '',
        body: page?.body ?? STARTER,
    });
    const [preview, setPreview] = useState(null);
    const minWords = sections.find((s) => s.key === data.section)?.min_words ?? 0;
    const words = data.body.trim() ? data.body.trim().split(/\s+/).length : 0;

    useEffect(() => setPreview(null), [data.body]);

    const submit = (e) => {
        e.preventDefault();
        if (isNew) post(route('admin.library.store'), { preserveScroll: true });
        else put(route('admin.library.update', page.id), { preserveScroll: true });
    };
    const showPreview = async () => {
        const res = await send(route('admin.library.preview'), 'POST', { body: data.body });
        setPreview(res.html);
    };

    const label = (name, text, hint, el) => (
        <label className="block text-sm">
            <span className="font-medium text-gray-700">{text}</span>
            {hint && <span className="ml-2 text-xs text-gray-500">{hint}</span>}
            {el}
            {errors[name] && <span className="mt-1 block text-xs text-rose-600">{errors[name]}</span>}
        </label>
    );
    const input = (name, props = {}) => (
        <input value={data[name] ?? ''} onChange={(e) => setData(name, e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" {...props} />
    );

    return (
        <AdminShell
            title={isNew ? 'New library page' : page.title}
            subtitle="Write in markdown. Publishing writes a static page, adds it to the sitemap and refreshes the section list."
            actions={
                <div className="flex items-center gap-2">
                    {page && (page.published ? <Badge tone="green">Live</Badge> : <Badge tone="amber">Draft</Badge>)}
                    {page?.published && (
                        <a href={page.url} target="_blank" rel="noreferrer" className="text-sm text-indigo-600 hover:underline">View live</a>
                    )}
                    <Link href={route('admin.library.index')} className="text-sm text-gray-600 hover:text-gray-900">Back</Link>
                </div>
            }
        >
            <form onSubmit={submit} className="grid gap-6 lg:grid-cols-3">
                <Card className="space-y-4 p-5 lg:col-span-2">
                    {label('title', 'Title', 'Natural search phrasing, under 65 characters', input('title', { maxLength: 160 }))}
                    {label('description', 'Meta description', `${data.description.length} characters, aim for 140 to 160`,
                        <textarea rows={2} value={data.description} onChange={(e) => setData('description', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm" />)}
                    {label('body', 'Body (markdown)', `${words} words${minWords ? `, built-in pages in this section have at least ${minWords}` : ''}`,
                        <textarea rows={26} value={data.body} onChange={(e) => setData('body', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 font-mono text-sm" />)}
                    <div className="flex flex-wrap gap-2">
                        <button type="button" onClick={showPreview} className="rounded-md border border-gray-300 bg-white px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50">
                            Preview
                        </button>
                    </div>
                    {preview !== null && (
                        <div className="prose max-w-none rounded-lg border border-gray-200 p-4 text-sm dark:prose-invert" dangerouslySetInnerHTML={{ __html: preview }} />
                    )}
                </Card>

                <div className="space-y-6">
                    <Card className="space-y-4 p-5">
                        {label('section', 'Section', null,
                            <select value={data.section} onChange={(e) => setData('section', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm">
                                {sections.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                            </select>)}
                        {label('slug', 'Address', 'Leave empty to use the title', input('slug', { placeholder: 'e.g. kv-cache' }))}
                        <p className="-mt-2 text-xs text-gray-500">/library/{data.section}/{data.slug || '…'}/</p>
                        {label('track', 'Track', 'Used for related links', (
                            <select value={data.track ?? ''} onChange={(e) => setData('track', e.target.value)} className="mt-1 w-full rounded-md border-gray-300 text-sm">
                                <option value="">None</option>
                                {Object.entries(tracks).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                            </select>
                        ))}
                        {label('related', 'Related pages', 'Optional: section/slug, comma separated', input('related', { placeholder: 'concepts/attention-mechanism' }))}
                        <button type="submit" disabled={processing} className="w-full rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50">
                            {isNew ? 'Save draft' : page.published ? 'Save and update live page' : 'Save draft'}
                        </button>
                    </Card>

                    {page && (
                        <Card className="space-y-2 p-5">
                            {page.published ? (
                                <button type="button" onClick={() => router.post(route('admin.library.unpublish', page.id), {}, { preserveScroll: true })}
                                    className="w-full rounded-md border border-gray-300 bg-white px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50">
                                    Unpublish
                                </button>
                            ) : (
                                <button type="button" onClick={() => router.post(route('admin.library.publish', page.id), {}, { preserveScroll: true })}
                                    className="w-full rounded-md bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500">
                                    Publish
                                </button>
                            )}
                            <button type="button"
                                onClick={() => { if (window.confirm('Delete this page?')) router.delete(route('admin.library.destroy', page.id)); }}
                                className="w-full rounded-md px-4 py-2 text-sm font-semibold text-rose-600 hover:bg-rose-50">
                                Delete
                            </button>
                        </Card>
                    )}
                </div>
            </form>
        </AdminShell>
    );
}
