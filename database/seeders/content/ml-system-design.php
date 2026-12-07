<?php

return [
    'slug' => 'ml-system-design',
    'name' => 'ML system design',
    'description' => 'Framing an ML problem end to end: data, features, models, serving and metrics.',
    'skills' => [
        [
            'slug' => 'problem-framing',
            'name' => 'Problem framing and metrics',
            'summary' => 'Turning a vague product ask into an ML objective with offline and online metrics.',
            'lesson' => [
                'title' => 'The first ten minutes of a design round',
                'intuition' => "Strong candidates do not jump to a model. They clarify the business goal, decide whether ML is needed, pick the prediction target and label source, then name offline and online metrics before any architecture.\n\nA good framing makes every later choice easy to justify.",
                'key_points' => [
                    'Clarify: users, scale, latency budget, freshness, constraints (privacy, fairness).',
                    'Define the ML task: what is predicted, for whom, at what moment, and where labels come from.',
                    'Offline metrics (AUC, NDCG, recall@k) must correlate with online metrics (CTR, retention, revenue).',
                    'Start with a simple baseline (heuristic or logistic regression) before deep models.',
                    'Call out risks: label leakage, feedback loops, cold start, class imbalance.',
                ],
                'interview_angle' => 'A reliable structure: requirements → framing → data and labels → features → model → evaluation → serving → monitoring. Say it out loud at the start so the interviewer can follow.',
            ],
            'mcq' => [
                [1, 'In an ML design interview, what should you do first?', ['Pick a transformer architecture', 'Clarify the business goal, constraints and success metrics', 'Write training code', 'Choose a cloud provider'], 1, 'Framing and requirements come before modelling.'],
                [2, 'Offline AUC improved but online click-through fell after launch. A plausible cause is:', ['AUC is always wrong', 'The offline metric or data does not reflect the online objective (e.g. position bias or distribution shift)', 'The model is too small', 'The servers are too fast'], 1, 'Offline/online mismatch is a classic failure: check the label definition, biases and shift.'],
                [3, 'Which is an example of label leakage in a churn model?', ['Using the customer\'s tenure', 'Using a "cancellation reason" field that is only filled in after the customer churns', 'Using last month\'s usage', 'Using the customer\'s plan type'], 1, 'Features only available after the outcome leak the label.'],
            ],
            'explain' => [
                [2, 'You are asked to build a model that predicts which users will churn next month. How do you frame the problem before choosing a model?', [
                    ['point' => 'Clarify business goal and how predictions will be used (intervention)', 'keywords' => ['business', 'goal', 'intervention', 'retention', 'use the prediction']],
                    ['point' => 'Precise label definition and time window', 'keywords' => ['label', 'define churn', 'window', 'time']],
                    ['point' => 'Avoid leakage with point-in-time features', 'keywords' => ['leak', 'point-in-time', 'point in time', 'future']],
                    ['point' => 'Offline and online metrics, handling class imbalance', 'keywords' => ['precision', 'recall', 'auc', 'imbalance', 'metric']],
                    ['point' => 'Simple baseline first', 'keywords' => ['baseline', 'logistic', 'heuristic', 'simple']],
                ]],
            ],
        ],
        [
            'slug' => 'recommendation-systems',
            'name' => 'Recommendation and ranking systems',
            'summary' => 'Candidate generation, ranking, two-tower models and feedback loops.',
            'lesson' => [
                'title' => 'Two-stage recommenders',
                'intuition' => "Scoring every item for every request is too slow at scale, so recommenders work in stages. Candidate generation narrows millions of items to hundreds with cheap methods (two-tower embeddings with approximate nearest neighbour search, co-occurrence, popularity). A heavier ranking model then orders those hundreds using rich features.\n\nA re-ranking layer applies business rules such as diversity and freshness.",
                'key_points' => [
                    'Two-tower model: separate user and item encoders; item embeddings precomputed and indexed (ANN).',
                    'Ranking model: gradient-boosted trees or deep models with cross features, trained on clicks/watch time.',
                    'Implicit feedback is biased by position and exposure; use negative sampling and debiasing.',
                    'Cold start: content features, popularity priors, onboarding questions, exploration.',
                    'Feedback loops: the model shapes its own training data; reserve traffic for exploration.',
                ],
                'interview_angle' => '"Design a video recommendation feed" is the single most common ML design question. Show the funnel with rough numbers (10M → 1,000 → 50 → 10) and the latency budget per stage.',
            ],
            'mcq' => [
                [1, 'Why do large recommenders use a separate candidate generation stage?', ['To improve fonts', 'Scoring every item with the full ranking model per request is too slow', 'Ranking models cannot handle users', 'To avoid using embeddings'], 1, 'A cheap first stage reduces millions of items to a few hundred.'],
                [2, 'In a two-tower model, why can item embeddings be precomputed?', ['Items never change', 'The item tower does not depend on the user, so item vectors can be indexed for nearest-neighbour search', 'Users are all the same', 'The model has no parameters'], 1, 'User and item towers interact only through a dot product at the end.'],
                [3, 'A feed model trained only on logged clicks keeps recommending the same popular items. This is mainly a:', ['Vanishing gradient', 'Feedback loop / exposure bias in logged data', 'Hardware limit', 'Tokenisation issue'], 1, 'Items never shown never get clicks; add exploration and debiasing.'],
            ],
            'explain' => [
                [3, 'Design a recommendation system for the home feed of a video platform with 100 million users.', [
                    ['point' => 'Multi-stage funnel: candidate generation then ranking', 'keywords' => ['candidate', 'retrieval', 'ranking', 'stage', 'funnel']],
                    ['point' => 'Embeddings or two-tower with approximate nearest neighbour search', 'keywords' => ['two-tower', 'two tower', 'embedding', 'ann', 'nearest neighbo']],
                    ['point' => 'Training labels and objectives (watch time, clicks, negatives)', 'keywords' => ['watch time', 'click', 'label', 'negative', 'objective']],
                    ['point' => 'Cold start and exploration', 'keywords' => ['cold start', 'explor', 'new user', 'new item']],
                    ['point' => 'Online evaluation and latency', 'keywords' => ['a/b', 'latency', 'online', 'ms']],
                ]],
            ],
        ],
        [
            'slug' => 'serving-architecture',
            'name' => 'Model serving and data pipelines',
            'summary' => 'Batch vs real-time inference, feature stores, latency and training-serving skew.',
            'lesson' => [
                'title' => 'Getting predictions to users',
                'intuition' => "Some predictions can be computed in batch overnight and looked up (daily churn scores). Others need fresh context and must run in real time within a latency budget (fraud checks at payment).\n\nThe hardest bugs come from features computed one way in training and another way in serving, called training-serving skew. Feature stores exist largely to prevent it.",
                'key_points' => [
                    'Batch inference: cheap, simple, stale; online inference: fresh, needs low-latency infrastructure.',
                    'Feature store: one definition of each feature, offline store for training, online store for serving.',
                    'Point-in-time correct joins prevent future data leaking into training rows.',
                    'Latency levers: smaller models, distillation, quantisation, caching, batching requests.',
                    'Roll out with shadow mode, canary and A/B tests; keep the previous model ready for rollback.',
                ],
                'interview_angle' => 'Expect "fraud detection with a 100 ms budget": which features are precomputed, which are computed on request, and how you keep them consistent with training.',
            ],
            'mcq' => [
                [1, 'Which use case most needs real-time (online) inference?', ['Monthly sales forecast', 'Card fraud check at the moment of payment', 'Weekly marketing segmentation', 'Annual report'], 1, 'The decision must be made within the transaction.'],
                [2, 'Training-serving skew means:', ['The model is too large to serve', 'Features or preprocessing differ between training and production', 'Servers are in different regions', 'The training set is shuffled'], 1, 'Inconsistent feature logic silently degrades accuracy in production.'],
                [3, 'Why do feature stores emphasise point-in-time correct joins for training data?', ['To speed up serving', 'So each training example only uses feature values that were available at that example\'s timestamp, avoiding leakage', 'To compress features', 'To remove the need for labels'], 1, 'Joining the latest feature values onto old events leaks the future.'],
            ],
            'explain' => [
                [2, 'Compare batch and real-time model serving, and explain how you would prevent training-serving skew.', [
                    ['point' => 'Batch: precomputed, cheap, stale predictions', 'keywords' => ['batch', 'precompute', 'stale', 'offline']],
                    ['point' => 'Real-time: fresh, latency constraints, more infrastructure', 'keywords' => ['real-time', 'real time', 'latency', 'online']],
                    ['point' => 'Shared feature definitions or a feature store', 'keywords' => ['feature store', 'same code', 'shared', 'single definition']],
                    ['point' => 'Monitoring feature distributions in production', 'keywords' => ['monitor', 'distribution', 'log features', 'compare']],
                ]],
            ],
        ],
    ],
];
