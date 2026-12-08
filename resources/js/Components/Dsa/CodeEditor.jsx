import { autocompletion, completeAnyWord, completeFromList } from '@codemirror/autocomplete';
import { indentWithTab } from '@codemirror/commands';
import { cpp } from '@codemirror/lang-cpp';
import { java } from '@codemirror/lang-java';
import { javascript } from '@codemirror/lang-javascript';
import { python } from '@codemirror/lang-python';
import { indentUnit } from '@codemirror/language';
import { Compartment, EditorState, Prec } from '@codemirror/state';
import { oneDark } from '@codemirror/theme-one-dark';
import { EditorView, keymap } from '@codemirror/view';
import { basicSetup } from 'codemirror';
import { useEffect, useRef } from 'react';

// Extra completions on top of each language's own: the standard-library names people reach
// for in interviews, plus every word already in the file.
const WORDS = {
    javascript: ['Map', 'Set', 'Array', 'Math.max', 'Math.min', 'Math.floor', 'Infinity', 'push', 'pop', 'shift', 'unshift', 'slice', 'splice', 'sort', 'reverse', 'includes', 'indexOf', 'length', 'has', 'get', 'set', 'add', 'delete', 'fill', 'from', 'console.log'],
    python: ['defaultdict', 'Counter', 'deque', 'heapq', 'heappush', 'heappop', 'heapify', 'bisect_left', 'bisect_right', 'enumerate', 'range', 'len', 'sorted', 'reversed', 'min', 'max', 'sum', 'append', 'appendleft', 'popleft', 'float("inf")', 'List', 'Optional', 'print'],
    cpp: ['vector', 'unordered_map', 'unordered_set', 'map', 'set', 'pair', 'priority_queue', 'queue', 'stack', 'deque', 'string', 'push_back', 'emplace_back', 'pop_back', 'size', 'empty', 'begin', 'end', 'sort', 'reverse', 'max', 'min', 'INT_MAX', 'INT_MIN', 'auto', 'nullptr', 'cout', 'endl'],
    java: ['HashMap', 'HashSet', 'ArrayList', 'LinkedList', 'ArrayDeque', 'PriorityQueue', 'TreeMap', 'Deque', 'List', 'Map', 'Set', 'Integer', 'Integer.MAX_VALUE', 'Integer.MIN_VALUE', 'Arrays.sort', 'Arrays.fill', 'Collections.sort', 'Math.max', 'Math.min', 'getOrDefault', 'containsKey', 'put', 'get', 'add', 'offer', 'poll', 'peek', 'size', 'isEmpty', 'length()', 'charAt', 'System.out.println'],
};

const LANGS = {
    javascript: () => javascript(),
    python: () => python(),
    cpp: () => cpp(),
    java: () => java(),
};

function languageExtension(lang) {
    const support = (LANGS[lang] ?? LANGS.javascript)();
    const extra = completeFromList(WORDS[lang] ?? []);
    return [support, support.language.data.of({ autocomplete: extra }), support.language.data.of({ autocomplete: completeAnyWord })];
}

const lightTheme = EditorView.theme({
    '&': { backgroundColor: '#ffffff', color: '#1f2937' },
    '.cm-gutters': { backgroundColor: '#f8fafc', color: '#94a3b8', borderRight: '1px solid #e5e7eb' },
    '.cm-activeLine': { backgroundColor: '#f5f7ff' },
    '.cm-activeLineGutter': { backgroundColor: '#eef2ff', color: '#4f46e5' },
}, { dark: false });

const baseTheme = (fontSize) =>
    EditorView.theme({
        '&': { height: '100%', fontSize: `${fontSize}px` },
        '.cm-scroller': { fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace', lineHeight: '1.6' },
        '.cm-content': { paddingBlock: '10px' },
        '&.cm-focused': { outline: 'none' },
    });

/**
 * CodeMirror 6 editor: syntax highlighting, autocomplete, bracket matching and auto-closing,
 * multiple cursors (Alt/Option-click, Ctrl/Cmd-D), search (Ctrl/Cmd-F), code folding, undo history.
 * Ctrl/Cmd-Enter runs, Ctrl/Cmd-Shift-Enter submits.
 */
export default function CodeEditor({ value, onChange, language, dark, fontSize = 14, onRun, onSubmit }) {
    const host = useRef(null);
    const view = useRef(null);
    const comps = useRef({ lang: new Compartment(), theme: new Compartment(), size: new Compartment() });
    const handlers = useRef({ onChange, onRun, onSubmit });
    handlers.current = { onChange, onRun, onSubmit };

    useEffect(() => {
        const c = comps.current;
        view.current = new EditorView({
            parent: host.current,
            state: EditorState.create({
                doc: value,
                extensions: [
                    Prec.highest(keymap.of([
                        { key: 'Mod-Enter', run: () => (handlers.current.onRun?.(), true) },
                        { key: 'Mod-Shift-Enter', run: () => (handlers.current.onSubmit?.(), true) },
                    ])),
                    basicSetup,
                    keymap.of([indentWithTab]),
                    indentUnit.of('    '),
                    EditorState.tabSize.of(4),
                    autocompletion({ activateOnTyping: true }),
                    c.lang.of(languageExtension(language)),
                    c.theme.of(dark ? oneDark : lightTheme),
                    c.size.of(baseTheme(fontSize)),
                    EditorView.updateListener.of((u) => u.docChanged && handlers.current.onChange(u.state.doc.toString())),
                    EditorView.contentAttributes.of({ 'aria-label': 'Code editor' }),
                ],
            }),
        });
        return () => view.current.destroy();
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    // Replace the document when the code changes from outside (language switch, reset).
    useEffect(() => {
        const v = view.current;
        if (v && v.state.doc.toString() !== value) {
            v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: value } });
        }
    }, [value]);

    useEffect(() => {
        view.current?.dispatch({ effects: comps.current.lang.reconfigure(languageExtension(language)) });
    }, [language]);

    useEffect(() => {
        view.current?.dispatch({ effects: comps.current.theme.reconfigure(dark ? oneDark : lightTheme) });
    }, [dark]);

    useEffect(() => {
        view.current?.dispatch({ effects: comps.current.size.reconfigure(baseTheme(fontSize)) });
    }, [fontSize]);

    return <div ref={host} className="h-full min-h-0 overflow-hidden" />;
}
