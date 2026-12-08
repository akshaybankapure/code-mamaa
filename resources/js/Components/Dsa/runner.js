// One shared in-browser code runner per page load. The package is loaded on demand so it never
// weighs down pages that don't run code, and each language runtime downloads the first time
// it is used and is then cached by the browser.
let runnerPromise = null;
let modulePromise = null;
const listeners = new Set();

const loadModule = () => (modulePromise ??= import('@neuralinc1/code-runner').catch((e) => {
    modulePromise = null;
    throw e;
}));

const absolute = (url) => new URL(url, window.location.origin).href;

export function getRunner({ base = '/runner/', pyodide = null, clang = null } = {}) {
    if (!runnerPromise) {
        runnerPromise = loadModule().then(
            ({ CodeRunner }) =>
                new CodeRunner({
                    assetBaseUrl: absolute(base),
                    teavmBaseUrl: absolute(`${base}teavm/`),
                    ...(pyodide ? { pyodideIndexUrl: absolute(pyodide) } : {}),
                    ...(clang ? { clangBundleUrl: absolute(clang) } : {}),
                    onProgress: (event) => listeners.forEach((fn) => fn(event)),
                }),
        );
        runnerPromise.catch(() => {
            runnerPromise = null;
        });
    }
    return runnerPromise;
}

/** Subscribe to "Downloading Python 40%"-style progress. Returns an unsubscribe function. */
export function onRunnerProgress(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
}

export const VERDICTS = {
    accepted: { label: 'Accepted', tone: 'green' },
    wrong_answer: { label: 'Wrong answer', tone: 'rose' },
    runtime_error: { label: 'Runtime error', tone: 'rose' },
    time_limit_exceeded: { label: 'Time limit exceeded', tone: 'amber' },
    memory_limit_exceeded: { label: 'Memory limit exceeded', tone: 'amber' },
    compile_error: { label: 'Compile error', tone: 'rose' },
    internal_error: { label: 'Runner error', tone: 'gray' },
    cancelled: { label: 'Cancelled', tone: 'gray' },
};

/**
 * The comparison to use for a problem. For the JSON modes, an empty linked list or tree counts
 * the same whether a language's harness prints it as null or as [] (they differ by language).
 */
export async function comparatorFor(mode) {
    const { compareOutputs } = await loadModule();
    if (mode !== 'json' && mode !== 'json-unordered') {
        return (actual, expected, test) => compareOutputs(actual, expected, test, mode);
    }
    const empty = (s) => (s.trim() === '[]' ? 'null' : s);
    return (actual, expected, test) => compareOutputs(empty(actual), empty(expected), test, mode);
}

/**
 * When a runtime fails to start, check whether the runner's worker files are being served at
 * all; a missing public/runner folder is the usual cause and the runner only says "worker crashed".
 */
export async function explainLoadFailure(message, { base = '/runner/' } = {}) {
    if (!/failed to load|worker crashed/i.test(message ?? '')) return message;
    try {
        const res = await fetch(new URL(`${base}workers/javascript.worker.js`, window.location.origin), { method: 'HEAD', cache: 'no-store' });
        if (!res.ok) {
            return `The code runner's files are missing from this site (${base}workers/ returned ${res.status}). ` +
                'Run "npm run runner:assets" (or "npm run build") so they are copied to public/runner, then reload.';
        }
    } catch {
        // Fall through to the original message.
    }
    return `${message}. If an ad or script blocker is on for this site, try turning it off and reloading.`;
}
