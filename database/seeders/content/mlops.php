<?php

return [
    'slug' => 'mlops',
    'name' => 'MLOps and production',
    'description' => 'Deploying, monitoring and reproducing models once they leave the notebook.',
    'skills' => [
        [
            'slug' => 'monitoring-drift',
            'name' => 'Monitoring and drift',
            'summary' => 'Data drift, concept drift, alerting and when to retrain.',
            'lesson' => [
                'title' => 'Models decay: catching it early',
                'intuition' => "A model is trained on yesterday's world. Data drift is when inputs change (new user mix, a new app version). Concept drift is when the relationship between inputs and the label changes (fraudsters adapt).\n\nYou rarely get labels immediately, so you monitor input and prediction distributions as early warnings and confirm with delayed ground truth.",
                'key_points' => [
                    'Monitor inputs (PSI, KL divergence, missing-value rates), outputs (score distribution) and business KPIs.',
                    'Data drift: P(X) changes; concept drift: P(Y|X) changes; label shift: P(Y) changes.',
                    'Delayed labels: use proxies and backfill true metrics when labels arrive.',
                    'Retrain on a schedule, on a drift trigger, or both; always validate before promotion.',
                    'Data quality checks (schema, ranges, nulls) catch most incidents before drift metrics do.',
                ],
                'interview_angle' => '"Your model\'s precision dropped 10% last week. Walk me through the investigation." Start with data pipelines and quality, then drift, then the model.',
            ],
            'mcq' => [
                [1, 'Concept drift refers to a change in:', ['The input distribution only', 'The relationship between inputs and the target', 'The model\'s code', 'The server hardware'], 1, 'P(Y|X) changes, so the same inputs now mean something different.'],
                [2, 'Labels for a fraud model arrive 30 days late. What can you monitor in the meantime?', ['Nothing', 'Input feature and prediction score distributions', 'Only the training loss', 'Only GPU usage'], 1, 'Distribution shifts are early warning signs until labels arrive.'],
                [3, 'Accuracy dropped sharply overnight across all segments. What is the most likely first suspect?', ['Gradual concept drift', 'A broken upstream data pipeline or schema change', 'Too much regularisation', 'The random seed'], 1, 'Sudden, broad drops usually come from data bugs, not slow drift.'],
            ],
            'explain' => [
                [2, 'How would you monitor a model in production, and how would you decide when to retrain it?', [
                    ['point' => 'Data quality checks on inputs', 'keywords' => ['schema', 'null', 'missing', 'quality', 'range']],
                    ['point' => 'Drift metrics on features and predictions', 'keywords' => ['drift', 'psi', 'kl', 'distribution']],
                    ['point' => 'Performance metrics with delayed labels or proxies', 'keywords' => ['label', 'proxy', 'delay', 'ground truth']],
                    ['point' => 'Retraining triggers: schedule or threshold, with validation before deploy', 'keywords' => ['schedule', 'trigger', 'threshold', 'validate', 'retrain']],
                ]],
            ],
        ],
        [
            'slug' => 'deployment',
            'name' => 'Deployment and rollout',
            'summary' => 'Packaging models, canary releases, shadow testing and rollback.',
            'lesson' => [
                'title' => 'Shipping models safely',
                'intuition' => "Deploying a model is deploying software whose behaviour you cannot fully test with unit tests. So teams ship gradually: shadow mode first (the new model scores live traffic but its outputs are not used), then a small canary percentage, then a full A/B test, with automatic rollback if guardrail metrics move.",
                'key_points' => [
                    'Package the model with its preprocessing and exact dependency versions (container image).',
                    'Model registry tracks versions, lineage, metrics and approval stage.',
                    'Shadow → canary → A/B → full rollout; define guardrail metrics up front.',
                    'Keep the previous version deployable for instant rollback.',
                    'Latency and cost are release criteria too, not just accuracy.',
                ],
                'interview_angle' => 'Interviewers like candidates who name guardrails ("latency p99, error rate, revenue per session") and who know shadow mode cannot measure user-facing impact.',
            ],
            'mcq' => [
                [1, 'In shadow deployment, the new model:', ['Replaces the old model for all users', 'Scores live traffic but its predictions are not shown to users', 'Is only tested offline', 'Is trained on production data in real time'], 1, 'Shadow mode compares behaviour safely before exposure.'],
                [2, 'What is the main purpose of a model registry?', ['Speed up training', 'Version models with their metadata, lineage and approval status', 'Store raw data', 'Replace monitoring'], 1, 'It is the source of truth for which model is where.'],
                [3, 'Why can shadow mode not replace an A/B test for a recommender?', ['Shadow mode is too expensive', 'Users never see shadow predictions, so their effect on behaviour (clicks, retention) cannot be measured', 'Shadow mode has no logs', 'A/B tests do not need traffic'], 1, 'Only exposure reveals how users react.'],
            ],
            'explain' => [
                [2, 'Describe how you would roll out a new version of a production model safely.', [
                    ['point' => 'Versioned packaging or model registry', 'keywords' => ['registry', 'version', 'container', 'docker']],
                    ['point' => 'Shadow or offline comparison first', 'keywords' => ['shadow', 'offline', 'replay']],
                    ['point' => 'Gradual rollout: canary then A/B', 'keywords' => ['canary', 'a/b', 'gradual', 'percentage']],
                    ['point' => 'Guardrail metrics and rollback plan', 'keywords' => ['guardrail', 'rollback', 'roll back', 'latency']],
                ]],
            ],
        ],
        [
            'slug' => 'reproducibility',
            'name' => 'Experiment tracking and reproducibility',
            'summary' => 'Versioning data, code and configs so any result can be rebuilt.',
            'lesson' => [
                'title' => 'Can you rebuild last month\'s model?',
                'intuition' => "A result you cannot reproduce cannot be trusted or debugged. Reproducibility means pinning everything that produced a model: the code commit, the exact data snapshot, the configuration and hyperparameters, the environment and random seeds.\n\nExperiment trackers record these automatically for each run alongside metrics.",
                'key_points' => [
                    'Version code (git), data (snapshots, DVC, table versions) and config together.',
                    'Log hyperparameters, metrics, artifacts and environment per run.',
                    'Fix random seeds, but note GPU non-determinism; report variance over several seeds.',
                    'Pipelines as code (orchestrators) make training repeatable and schedulable.',
                    'Keep train/validation/test splits fixed and documented to avoid silent test leakage.',
                ],
                'interview_angle' => 'Expect "a colleague cannot reproduce your 2% gain, what do you check?" Mention data versions, seeds, variance between runs and environment drift.',
            ],
            'mcq' => [
                [1, 'Which is NOT needed to reproduce a training run?', ['Code version', 'Data snapshot', 'Hyperparameters', 'The office Wi-Fi password'], 3, 'Everything else defines the run.'],
                [2, 'A 0.3% accuracy gain disappears on re-run. The best next step is:', ['Publish it anyway', 'Run several seeds and compare the gain to run-to-run variance', 'Increase the learning rate', 'Remove the test set'], 1, 'Small gains can be noise; measure variance.'],
                [3, 'Why are fixed random seeds sometimes insufficient for bit-exact reproducibility on GPUs?', ['GPUs ignore seeds', 'Some parallel GPU kernels use non-deterministic reduction order', 'Seeds only work in Python 2', 'Data loaders cannot be seeded'], 1, 'Floating-point addition order varies across parallel runs unless deterministic kernels are forced.'],
            ],
            'explain' => [
                [1, 'What would you put in place so that any model your team ships can be reproduced six months later?', [
                    ['point' => 'Code versioning tied to each run', 'keywords' => ['git', 'commit', 'code version']],
                    ['point' => 'Data versioning or snapshots', 'keywords' => ['data version', 'snapshot', 'dvc', 'data snapshot']],
                    ['point' => 'Config, hyperparameters and environment captured', 'keywords' => ['config', 'hyperparameter', 'environment', 'docker', 'requirements']],
                    ['point' => 'Experiment tracking of metrics and artifacts', 'keywords' => ['track', 'mlflow', 'log', 'artifact', 'registry']],
                ]],
            ],
        ],
    ],
];
