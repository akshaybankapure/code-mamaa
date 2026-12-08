import Markdown from '@/Components/Content/Markdown';

// Problem statements and approaches are Markdown: paragraphs, "- " bullets, `code`, **bold**,
// tables and $maths$ for the ML problems. Raw HTML is never rendered.
export default function RichText({ text, className = '' }) {
    return <Markdown className={`prose-sm text-gray-700 prose-p:my-3 prose-ul:my-3 ${className}`}>{text}</Markdown>;
}
