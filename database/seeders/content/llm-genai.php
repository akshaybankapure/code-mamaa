<?php

return [
    'slug' => 'llm-genai',
    'name' => 'LLMs and GenAI',
    'description' => 'Retrieval-augmented generation, evaluation, fine-tuning and agents: the core of AI engineering interviews.',
    'skills' => [
        [
            'slug' => 'rag',
            'name' => 'Retrieval-augmented generation (RAG)',
            'summary' => 'Chunking, embeddings, retrieval, reranking and grounding answers in sources.',
            'lesson' => [
                'title' => 'RAG from ingestion to answer',
                'intuition' => "RAG gives a language model the facts it needs at question time instead of hoping they are in its weights. Documents are split into chunks, embedded and indexed; at query time the most relevant chunks are retrieved and placed in the prompt, and the model answers from them.\n\nMost RAG failures are retrieval failures: the right chunk never reached the prompt.",
                'key_points' => [
                    'Pipeline: ingest → chunk → embed → index → retrieve (top-k) → optionally rerank → generate with citations.',
                    'Chunk size trades context completeness against retrieval precision; overlap avoids cutting facts in half.',
                    'Hybrid retrieval (BM25 keyword + dense vectors) beats either alone on many corpora.',
                    'A cross-encoder reranker over the top 50 improves precision before the top 5 go into the prompt.',
                    'Evaluate retrieval (recall@k, MRR) separately from generation (faithfulness, answer relevance).',
                ],
                'interview_angle' => 'Expect a design question: "Build a support bot over 2 million help-centre articles." Structure it as ingestion, retrieval, generation, evaluation and cost, and say how you would debug a wrong answer.',
            ],
            'mcq' => [
                [1, 'In a RAG system, what is stored in the vector index?', ['The model weights', 'Embeddings of document chunks', 'User passwords', 'The final answers'], 1, 'Chunks are embedded and indexed so similar ones can be found for a query.'],
                [2, 'Your RAG bot gives confident wrong answers. Logs show the correct document exists but is never in the top-5 results. The best first fix is:', ['Switch to a larger generator model', 'Improve retrieval, e.g. hybrid search, better chunking or a reranker', 'Raise the temperature', 'Remove citations'], 1, 'The failure is in retrieval; a better generator cannot use text it never sees.'],
                [3, 'Why is a cross-encoder reranker usually applied only to the top N retrieved candidates rather than the whole corpus?', ['Cross-encoders cannot score short texts', 'Cross-encoders score each query-document pair jointly, which is accurate but too expensive to run over millions of documents', 'Cross-encoders need labelled data at query time', 'Rerankers only work with BM25'], 1, 'Bi-encoders allow precomputed embeddings; cross-encoders need a forward pass per pair.'],
            ],
            'explain' => [
                [3, 'Design a RAG system for answering questions over a company\'s internal documentation. How would you evaluate and improve it?', [
                    ['point' => 'Chunking and embedding strategy for ingestion', 'keywords' => ['chunk', 'embed']],
                    ['point' => 'Retrieval approach (vector search, hybrid with keyword, top-k)', 'keywords' => ['vector', 'hybrid', 'bm25', 'keyword', 'top-k', 'top k']],
                    ['point' => 'Reranking or filtering before generation', 'keywords' => ['rerank', 'cross-encoder', 'filter', 'metadata']],
                    ['point' => 'Grounding and citations to reduce hallucination', 'keywords' => ['citation', 'cite', 'ground', 'hallucinat', 'source']],
                    ['point' => 'Separate evaluation of retrieval and generation', 'keywords' => ['recall', 'faithful', 'eval', 'golden', 'test set']],
                ]],
            ],
        ],
        [
            'slug' => 'llm-evaluation',
            'name' => 'LLM evaluation',
            'summary' => 'Offline eval sets, LLM-as-judge, online metrics and regression testing for prompts.',
            'lesson' => [
                'title' => 'How to know your LLM feature works',
                'intuition' => "LLM outputs are open-ended, so exact-match accuracy rarely captures quality. Teams build a golden set of real inputs with reference answers or rubrics, then score each model or prompt change against it, often using a stronger model as a judge, calibrated against human labels.\n\nTreat prompts like code: every change runs the eval suite before it ships.",
                'key_points' => [
                    'Start with 50-200 representative, labelled examples, including known hard cases and past failures.',
                    'Metrics: task success, faithfulness/groundedness, format validity, safety, latency and cost.',
                    'LLM-as-judge needs a clear rubric, position-bias controls and periodic agreement checks with humans.',
                    'Online: thumbs up/down, task completion, escalation rate, and A/B tests for big changes.',
                    'Track regressions per slice (language, topic, customer tier), not just the average.',
                ],
                'interview_angle' => 'A common prompt: "We changed the model and users say it got worse, but the average eval score went up. What happened?" Talk about slices, judge bias and eval-set drift.',
            ],
            'mcq' => [
                [1, 'What is a "golden set" in LLM evaluation?', ['The training data', 'A curated set of representative inputs with expected outputs or rubrics used to score changes', 'The model\'s system prompt', 'The most expensive model'], 1, 'It is the fixed benchmark you re-run on every change.'],
                [2, 'A known weakness of LLM-as-judge pairwise comparisons is:', ['They cannot read long text', 'Position bias: preferring whichever answer is shown first', 'They always prefer shorter answers', 'They need GPU training'], 1, 'Swap the order and average, or randomise positions, to control for it.'],
                [3, 'Your average eval score rose after a prompt change, but a key customer segment complains. The most useful next step is:', ['Ship anyway since the average rose', 'Break results down by slice to find where quality regressed', 'Increase temperature', 'Delete the segment from the eval set'], 1, 'Averages hide regressions in important slices.'],
            ],
            'explain' => [
                [2, 'How would you set up evaluation for a new LLM-powered feature before and after launch?', [
                    ['point' => 'Build a labelled golden set from real or representative inputs', 'keywords' => ['golden', 'test set', 'labelled', 'labeled', 'dataset', 'examples']],
                    ['point' => 'Define metrics beyond accuracy (faithfulness, format, safety, cost, latency)', 'keywords' => ['faithful', 'latency', 'cost', 'safety', 'format']],
                    ['point' => 'Use LLM-as-judge with a rubric and validate against humans', 'keywords' => ['judge', 'rubric', 'human']],
                    ['point' => 'Run evals on every change (regression testing / CI)', 'keywords' => ['regression', 'ci', 'every change', 'before shipping']],
                    ['point' => 'Online monitoring or A/B testing after launch', 'keywords' => ['a/b', 'online', 'feedback', 'monitor']],
                ]],
            ],
        ],
        [
            'slug' => 'fine-tuning',
            'name' => 'Fine-tuning and adaptation',
            'summary' => 'Prompting vs RAG vs fine-tuning, LoRA, instruction tuning and preference tuning.',
            'lesson' => [
                'title' => 'When to fine-tune, and how',
                'intuition' => "Prompting changes what you ask, RAG changes what the model knows at answer time, and fine-tuning changes how the model behaves. Fine-tune for consistent format, tone or a narrow skill; use RAG for facts that change.\n\nParameter-efficient methods such as LoRA train small low-rank matrices alongside frozen weights, cutting memory and storage enough to fine-tune large models on one GPU.",
                'key_points' => [
                    'Try prompting, then RAG, before fine-tuning; fine-tuning is costly to maintain.',
                    'LoRA: W + BA where B and A are low-rank; only A and B train. QLoRA adds a 4-bit quantised base model.',
                    'Supervised fine-tuning (SFT) on input-output pairs; preference tuning (RLHF, DPO) on chosen vs rejected answers.',
                    'Data quality beats quantity: a few thousand clean, diverse examples often suffice for SFT.',
                    'Watch for catastrophic forgetting and evaluate on general tasks as well as the target task.',
                ],
                'interview_angle' => 'Typical question: "Your legal-summary model must follow a strict template and cite clauses. RAG, fine-tuning or both?" Justify with cost, freshness and controllability.',
            ],
            'mcq' => [
                [1, 'Which approach is best for keeping a model up to date with documents that change weekly?', ['Full fine-tuning every week', 'Retrieval-augmented generation', 'Increasing context length only', 'Lowering temperature'], 1, 'RAG fetches current facts at query time without retraining.'],
                [2, 'What does LoRA train?', ['All model weights', 'Small low-rank matrices added to frozen weight matrices', 'Only the embedding layer', 'A separate reward model'], 1, 'LoRA learns a low-rank update BA while the base weights stay frozen.'],
                [3, 'DPO (direct preference optimisation) differs from classic RLHF mainly because it:', ['Needs no preference data', 'Optimises directly on chosen/rejected pairs without training a separate reward model or running RL', 'Only works with LoRA', 'Uses unsupervised pretraining'], 1, 'DPO turns preference learning into a classification-style loss on pairs.'],
            ],
            'explain' => [
                [2, 'A team wants to fine-tune an LLM for their customer support bot. How do you decide between prompting, RAG and fine-tuning?', [
                    ['point' => 'Start with prompting as the cheapest baseline', 'keywords' => ['prompt', 'baseline', 'cheapest', 'first']],
                    ['point' => 'RAG for changing or factual knowledge', 'keywords' => ['rag', 'retriev', 'knowledge', 'up to date', 'fresh']],
                    ['point' => 'Fine-tuning for behaviour, format, tone or latency/cost', 'keywords' => ['format', 'tone', 'behavio', 'style', 'smaller model']],
                    ['point' => 'Mentions parameter-efficient methods or data requirements', 'keywords' => ['lora', 'peft', 'examples', 'data quality', 'labelled']],
                    ['point' => 'Evaluation to compare options', 'keywords' => ['eval', 'measure', 'compare', 'benchmark']],
                ]],
            ],
        ],
    ],
];
