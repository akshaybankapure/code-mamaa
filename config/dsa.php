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
        'linear-algebra' => 'Linear algebra',
        'probability' => 'Probability',
        'metrics' => 'Evaluation metrics',
        'ml-algorithms' => 'Classic ML',
        'deep-learning' => 'Deep learning',
        'nlp' => 'NLP',
        'retrieval' => 'Retrieval & embeddings',
        'computer-vision' => 'Computer vision',
    ],

    // The roadmap order of the problem list. Each problem belongs to one pattern. "track" splits
    // classic DSA from ML coding rounds (implementing models and metrics from scratch).
    'patterns' => [
        'arrays-hashing' => ['label' => 'Arrays & hashing', 'track' => 'dsa', 'blurb' => 'Hash maps and sets turn repeated scans into O(1) lookups.'],
        'two-pointers' => ['label' => 'Two pointers', 'track' => 'dsa', 'blurb' => 'Walk inward from both ends of a sorted or symmetric array.'],
        'sliding-window' => ['label' => 'Sliding window', 'track' => 'dsa', 'blurb' => 'Grow and shrink a window over a sequence instead of re-scanning it.'],
        'stack' => ['label' => 'Stack', 'track' => 'dsa', 'blurb' => 'Most-recent-first matching, and monotonic stacks for "next greater" questions.'],
        'binary-search' => ['label' => 'Binary search', 'track' => 'dsa', 'blurb' => 'Halve the search space whenever a condition is monotonic.'],
        'linked-list' => ['label' => 'Linked list', 'track' => 'dsa', 'blurb' => 'Pointer rewiring, dummy heads and fast/slow pointers.'],
        'trees' => ['label' => 'Trees', 'track' => 'dsa', 'blurb' => 'Recursion, DFS and level-order BFS on binary trees.'],
        'heap' => ['label' => 'Heap / priority queue', 'track' => 'dsa', 'blurb' => 'Keep the top k of a stream without sorting everything.'],
        'intervals' => ['label' => 'Intervals', 'track' => 'dsa', 'blurb' => 'Sort by start or end, then sweep.'],
        'greedy' => ['label' => 'Greedy', 'track' => 'dsa', 'blurb' => 'Make the locally best choice and prove it never hurts.'],
        'graphs' => ['label' => 'Graphs', 'track' => 'dsa', 'blurb' => 'BFS, DFS and topological sort on grids and dependency graphs.'],
        'dp' => ['label' => 'Dynamic programming', 'track' => 'dsa', 'blurb' => 'Define a state, write the recurrence, then fill a table.'],
        'ml-math' => ['label' => 'Math & metrics', 'track' => 'ml', 'blurb' => 'Softmax, similarity, losses and evaluation metrics, written by hand.'],
        'ml-models' => ['label' => 'Models from scratch', 'track' => 'ml', 'blurb' => 'Gradient descent, k-means, kNN and other classics without a library.'],
        'ml-llm' => ['label' => 'LLMs & retrieval', 'track' => 'ml', 'blurb' => 'Attention, tokenization and the retrieval step of RAG.'],
    ],

    'tracks' => [
        'dsa' => 'DSA patterns',
        'ml' => 'ML coding',
    ],
];
