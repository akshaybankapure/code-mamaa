// Lesson block types: what the studio can insert and the empty shape of each.

export const BLOCK_TYPES = [
    { type: 'heading', label: 'Section heading', hint: 'Starts a section; shows in the table of contents', icon: 'H' },
    { type: 'markdown', label: 'Text', hint: 'Paragraphs, lists, tables, links, inline code and $maths$', icon: '¶' },
    { type: 'callout', label: 'Callout', hint: 'Tip, warning, key idea or how interviewers ask it', icon: '!' },
    { type: 'code', label: 'Code', hint: 'Highlighted code with a copy button', icon: '</>' },
    { type: 'math', label: 'Formula', hint: 'A display equation in LaTeX', icon: '∑' },
    { type: 'image', label: 'Image', hint: 'Upload a diagram or link one', icon: '▣' },
    { type: 'video', label: 'Video', hint: 'YouTube, Vimeo or Loom link', icon: '▶' },
    { type: 'example', label: 'Worked example', hint: 'A problem with a reveal-on-click solution', icon: '✎' },
    { type: 'quiz', label: 'Quick check', hint: 'A multiple-choice question learners answer inline', icon: '?' },
    { type: 'divider', label: 'Divider', hint: 'A horizontal rule', icon: '—' },
];

export const CALLOUTS = {
    note: { label: 'Note', icon: 'ℹ', cls: 'border-sky-300 bg-sky-50 text-sky-950 dark:border-sky-400/40 dark:bg-sky-400/10 dark:text-sky-100' },
    tip: { label: 'Tip', icon: '✓', cls: 'border-emerald-300 bg-emerald-50 text-emerald-950 dark:border-emerald-400/40 dark:bg-emerald-400/10 dark:text-emerald-100' },
    warning: { label: 'Common mistake', icon: '⚠', cls: 'border-amber-300 bg-amber-50 text-amber-950 dark:border-amber-400/40 dark:bg-amber-400/10 dark:text-amber-100' },
    key: { label: 'Key idea', icon: '★', cls: 'border-violet-300 bg-violet-50 text-violet-950 dark:border-violet-400/40 dark:bg-violet-400/10 dark:text-violet-100' },
    interview: { label: 'In the interview', icon: '◎', cls: 'border-indigo-300 bg-indigo-50 text-indigo-950 dark:border-indigo-400/40 dark:bg-indigo-400/10 dark:text-indigo-100' },
};

export function newId() {
    return Math.random().toString(36).slice(2, 12);
}

export function newBlock(type) {
    const base = { id: newId(), type };
    switch (type) {
        case 'heading': return { ...base, level: 2, text: '' };
        case 'markdown': return { ...base, text: '' };
        case 'callout': return { ...base, variant: 'tip', title: '', text: '' };
        case 'code': return { ...base, language: 'python', code: '', caption: '' };
        case 'math': return { ...base, tex: '', caption: '' };
        case 'image': return { ...base, url: '', alt: '', caption: '' };
        case 'video': return { ...base, url: '', caption: '' };
        case 'example': return { ...base, title: '', problem: '', solution: '' };
        case 'quiz': return { ...base, prompt: '', options: ['', ''], answer: 0, explanation: '' };
        default: return base;
    }
}

// Same rules as App\Services\Content\VideoEmbed on the server.
export function videoEmbed(url) {
    let u;
    try {
        u = new URL((url || '').trim());
    } catch {
        return null;
    }
    if (u.protocol !== 'https:') return null;
    const host = u.hostname.replace(/^(www\.|m\.)/, '').toLowerCase();
    let id = null;
    if (host === 'youtu.be') id = u.pathname.replace(/^\/|\/$/g, '');
    else if (host === 'youtube.com' || host === 'youtube-nocookie.com') {
        if (u.pathname === '/watch') id = u.searchParams.get('v');
        else id = (u.pathname.match(/^\/(embed|shorts|live)\/([^/]+)/) || [])[2] ?? null;
    }
    if (id !== null) return /^[A-Za-z0-9_-]{6,20}$/.test(id) ? `https://www.youtube-nocookie.com/embed/${id}` : null;
    if (host === 'vimeo.com' || host === 'player.vimeo.com') {
        const m = u.pathname.match(/\/(\d{5,12})(?:$|\/)/);
        return m ? `https://player.vimeo.com/video/${m[1]}` : null;
    }
    if (host === 'loom.com') {
        const m = u.pathname.match(/^\/(share|embed)\/([a-f0-9]{16,40})/);
        return m ? `https://www.loom.com/embed/${m[2]}` : null;
    }
    return null;
}

export function slugify(text, used) {
    const base = (text || 'section').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'section';
    let slug = base;
    let n = 2;
    while (used.has(slug)) slug = `${base}-${n++}`;
    used.add(slug);
    return slug;
}

// Sections for the table of contents: one per heading block, with the blocks that follow it.
export function outline(blocks) {
    const used = new Set();
    return blocks
        .filter((b) => b.type === 'heading' && (b.text || '').trim())
        .map((b) => ({ id: b.id, anchor: slugify(b.text, used), text: b.text, level: b.level ?? 2 }));
}

export function estimateMinutes(blocks) {
    let words = 0;
    let extra = 0;
    const count = (s) => (s || '').trim().split(/\s+/).filter(Boolean).length;
    for (const b of blocks) {
        for (const k of ['text', 'title', 'problem', 'solution', 'prompt', 'explanation', 'caption']) words += count(b[k]);
        extra += { code: 1, math: 0.5, video: 4, quiz: 1, example: 2 }[b.type] ?? 0;
    }
    return Math.max(1, Math.round(words / 200 + extra));
}
