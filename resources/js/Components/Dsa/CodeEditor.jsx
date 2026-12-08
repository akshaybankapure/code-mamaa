import { useEffect, useRef } from 'react';

const INDENT = '    ';

/**
 * A light code editor: a monospace textarea with line numbers, Tab / Shift+Tab indenting,
 * auto-indent on Enter and Ctrl/Cmd+Enter to run. No extra dependencies to download.
 */
export default function CodeEditor({ value, onChange, onRun, onSubmit, minRows = 18 }) {
    const area = useRef(null);
    const gutter = useRef(null);
    const lines = Math.max(value.split('\n').length, minRows);

    useEffect(() => {
        const sync = () => gutter.current && (gutter.current.scrollTop = area.current.scrollTop);
        const el = area.current;
        el.addEventListener('scroll', sync);
        return () => el.removeEventListener('scroll', sync);
    }, []);

    const replace = (text, start, end, selStart, selEnd = selStart) => {
        const el = area.current;
        onChange(value.slice(0, start) + text + value.slice(end));
        requestAnimationFrame(() => el.setSelectionRange(selStart, selEnd));
    };

    const onKeyDown = (e) => {
        const el = e.currentTarget;
        const { selectionStart: s, selectionEnd: t } = el;

        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            (e.shiftKey ? onSubmit : onRun)?.();
            return;
        }

        if (e.key === 'Tab') {
            e.preventDefault();
            const lineStart = value.lastIndexOf('\n', s - 1) + 1;
            if (s === t && !e.shiftKey) {
                replace(INDENT, s, t, s + INDENT.length);
                return;
            }
            const block = value.slice(lineStart, t);
            const changed = e.shiftKey
                ? block.replace(/^( {1,4}|\t)/gm, '')
                : block.replace(/^/gm, INDENT);
            replace(changed, lineStart, t, lineStart, lineStart + changed.length);
            return;
        }

        if (e.key === 'Enter' && !e.shiftKey && s === t) {
            e.preventDefault();
            const lineStart = value.lastIndexOf('\n', s - 1) + 1;
            const line = value.slice(lineStart, s);
            let indent = line.match(/^\s*/)[0];
            if (/[{[(:]\s*$/.test(line)) indent += INDENT;
            replace(`\n${indent}`, s, t, s + 1 + indent.length);
        }
    };

    return (
        <div className="flex overflow-hidden rounded-lg border border-gray-800 bg-gray-950 font-mono text-[13px] leading-5">
            <div
                ref={gutter}
                aria-hidden="true"
                className="select-none overflow-hidden border-r border-gray-800 bg-gray-900 px-2 py-3 text-right text-gray-500"
            >
                {Array.from({ length: lines }, (_, i) => (
                    <div key={i}>{i + 1}</div>
                ))}
            </div>
            <textarea
                ref={area}
                value={value}
                onChange={(e) => onChange(e.target.value)}
                onKeyDown={onKeyDown}
                spellCheck={false}
                autoCapitalize="off"
                autoComplete="off"
                autoCorrect="off"
                wrap="off"
                rows={lines}
                aria-label="Code editor"
                className="block w-full resize-none overflow-auto whitespace-pre border-0 bg-transparent px-3 py-3 font-mono text-[13px] leading-5 text-gray-100 caret-indigo-400 focus:ring-0"
                style={{ tabSize: 4, maxHeight: '32rem' }}
            />
        </div>
    );
}
