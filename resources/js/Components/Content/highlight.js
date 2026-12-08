import hljs from 'highlight.js/lib/core';
import bash from 'highlight.js/lib/languages/bash';
import cpp from 'highlight.js/lib/languages/cpp';
import go from 'highlight.js/lib/languages/go';
import java from 'highlight.js/lib/languages/java';
import javascript from 'highlight.js/lib/languages/javascript';
import json from 'highlight.js/lib/languages/json';
import python from 'highlight.js/lib/languages/python';
import sql from 'highlight.js/lib/languages/sql';
import typescript from 'highlight.js/lib/languages/typescript';
import yaml from 'highlight.js/lib/languages/yaml';

const LANGS = { bash, cpp, go, java, javascript, json, python, sql, typescript, yaml };
Object.entries(LANGS).forEach(([name, lang]) => hljs.registerLanguage(name, lang));

const escape = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const ALIASES = { py: 'python', js: 'javascript', jsx: 'javascript', ts: 'typescript', sh: 'bash', shell: 'bash', 'c++': 'cpp', yml: 'yaml', golang: 'go' };

// Returns escaped, highlighted HTML for a code block.
export function highlight(code, lang) {
    const language = ALIASES[lang] ?? lang;
    if (!LANGS[language]) return escape(code);
    try {
        return hljs.highlight(code, { language, ignoreIllegals: true }).value;
    } catch {
        return escape(code);
    }
}
