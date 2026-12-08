import 'highlight.js/styles/github-dark.css';
import 'katex/dist/katex.min.css';
import ReactMarkdown from 'react-markdown';
import rehypeKatex from 'rehype-katex';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import { highlight } from './highlight';

// Markdown with tables, task lists, $inline$ and $$display$$ maths, and highlighted code fences.
// Raw HTML is not rendered, so authored text cannot inject markup.
const safeUrl = (url) => (/^(https?:|mailto:|\/|#)/i.test(url || '') ? url : '');

export default function Markdown({ children, className = '' }) {
    return (
        <div className={`prose prose-slate max-w-none dark:prose-invert prose-headings:scroll-mt-24 prose-a:text-indigo-600 prose-code:rounded prose-code:bg-gray-100 prose-code:px-1 prose-code:py-0.5 prose-code:font-normal prose-code:before:content-none prose-code:after:content-none prose-pre:bg-[#0d1117] prose-pre:p-0 dark:prose-code:bg-white/10 ${className}`}>
            <ReactMarkdown
                remarkPlugins={[remarkGfm, [remarkMath, { singleDollarTextMath: true }]]}
                rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: 'ignore' }]]}
                urlTransform={safeUrl}
                components={{
                    a: ({ node, ...props }) => <a {...props} target={props.href?.startsWith('#') ? undefined : '_blank'} rel="noopener noreferrer" />,
                    pre: ({ node, ...props }) => <pre {...props} className="overflow-x-auto rounded-lg p-4 text-[13px] leading-6 text-slate-100" />,
                    code: ({ node, className, children, ...props }) => {
                        const lang = /language-(\w+)/.exec(className || '')?.[1];
                        if (!lang) return <code className={className} {...props}>{children}</code>;
                        // highlight() escapes the source and only adds its own span tags.
                        return <code className="hljs !bg-transparent !p-0" dangerouslySetInnerHTML={{ __html: highlight(String(children).replace(/\n$/, ''), lang) }} />;
                    },
                }}
            >
                {children || ''}
            </ReactMarkdown>
        </div>
    );
}
