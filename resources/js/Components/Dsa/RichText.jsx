import { Fragment } from 'react';

// Renders the small text format problems are written in: blank-line paragraphs, lines starting
// with "- " as bullets, `code` and **bold**. Builds React nodes, never raw HTML.
function inline(text) {
    return text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((part, i) => {
        if (part.startsWith('`') && part.endsWith('`') && part.length > 1) {
            return (
                <code key={i} className="rounded bg-gray-100 px-1 py-0.5 font-mono text-[0.85em] text-gray-800">
                    {part.slice(1, -1)}
                </code>
            );
        }
        if (part.startsWith('**') && part.endsWith('**') && part.length > 3) {
            return <strong key={i} className="font-semibold text-gray-900">{part.slice(2, -2)}</strong>;
        }
        return <Fragment key={i}>{part}</Fragment>;
    });
}

export default function RichText({ text, className = '' }) {
    const blocks = (text || '').trim().split(/\n\s*\n/);
    return (
        <div className={`space-y-3 text-sm leading-6 text-gray-700 ${className}`}>
            {blocks.map((block, i) => {
                const lines = block.split('\n');
                if (lines.every((l) => l.trim().startsWith('- '))) {
                    return (
                        <ul key={i} className="list-disc space-y-1 pl-5">
                            {lines.map((l, j) => <li key={j}>{inline(l.trim().slice(2))}</li>)}
                        </ul>
                    );
                }
                return <p key={i}>{inline(lines.join(' '))}</p>;
            })}
        </div>
    );
}
