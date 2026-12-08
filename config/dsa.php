<?php

return [
    // Languages learners can pick. Code runs in the learner's browser, so these cost the server nothing.
    // Each runtime downloads only when a learner first runs that language. Java needs its compiler
    // self-hosted in public/runner/teavm/ (`npm run build` fetches it); while those files are
    // missing, Java is left out of the list automatically.
    'languages' => array_values(array_filter(array_map('trim', explode(',', (string) env('DSA_LANGUAGES', 'javascript,python,cpp,java'))))),

    'language_labels' => [
        'javascript' => 'JavaScript',
        'python' => 'Python 3',
        'cpp' => 'C++20',
        'java' => 'Java',
    ],

    // Per test case. The runner skips the rest after the first time-out.
    'timeout_ms' => (int) env('DSA_TIMEOUT_MS', 3000),
    'memory_limit_mb' => (int) env('DSA_MEMORY_LIMIT_MB', 256),

    // Where the runner's worker files are served from (copied there by `npm run build`).
    'asset_base_url' => env('DSA_RUNNER_ASSET_URL', '/runner/'),

    // Python and C++ runtimes load from jsDelivr by default (pinned versions, cached by the browser).
    // To self-host them, copy them in with `npx code-runner copy-assets public/runner --with-pyodide
    // --with-clang` and set these to /runner/pyodide/ and /runner/clang/bundle.js.
    'pyodide_index_url' => env('DSA_PYODIDE_URL'),
    'clang_bundle_url' => env('DSA_CLANG_URL'),

    'topics' => [
        'arrays' => 'Arrays & hashing',
        'two-pointers' => 'Two pointers',
        'sliding-window' => 'Sliding window',
        'stack' => 'Stack',
        'binary-search' => 'Binary search',
        'linked-list' => 'Linked list',
        'trees' => 'Trees',
        'heap' => 'Heap / priority queue',
        'graphs' => 'Graphs',
        'intervals' => 'Intervals',
        'dp' => 'Dynamic programming',
        'greedy' => 'Greedy',
        'strings' => 'Strings',
        'math' => 'Math & bits',
    ],
];
