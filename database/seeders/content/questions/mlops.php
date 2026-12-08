<?php

return [
    'monitoring-drift' => [
        'mcq' => [
            [1, 'What does the Population Stability Index (PSI) measure?', ['The difference between two distributions of a feature or score', 'Model accuracy on labelled data', 'Serving latency', 'GPU utilisation'], 0, 'PSI compares a current distribution with a reference one, binned. Larger values mean larger shift.'],
            [1, 'Input feature distributions shift, but the relationship P(Y|X) stays the same. This is called:', ['Concept drift', 'Label drift', 'Covariate shift (data drift)', 'Overfitting'], 2, 'Covariate shift changes P(X) only. Concept drift changes P(Y|X).'],
            [1, 'After an upstream service deploy, a feature\'s null rate jumps from 1% to 40%. What is this most likely?', ['Concept drift', 'Natural seasonality', 'Expected behaviour', 'A data quality or pipeline issue, caught by schema and null-rate checks'], 3, 'A sudden step change tied to a deploy points to a broken pipeline rather than gradual real-world drift.'],
            [2, 'A drift alert fires every Monday because weekend traffic looks different. What is a good fix?', ['Turn off monitoring', 'Compare against a reference window with matching seasonality (e.g. the same weekday) or use seasonality-aware baselines', 'Retrain every Monday', 'Raise the PSI threshold to a very large number'], 1, 'The baseline should reflect normal periodic patterns, so alerts reflect real change.'],
            [2, 'With millions of rows, a KS test flags statistically significant but tiny drift on many features every day. How do you cut the noise?', ['Retrain on every alert', 'Ignore drift entirely', 'Combine significance with effect-size thresholds (such as PSI) and tie alerts to model impact', 'Use only a stricter p-value'], 2, 'Large samples make trivial shifts significant, so effect size and impact on predictions matter.'],
            [2, 'A model slowly degrades and labels arrive weekly. Which retraining policy is sound?', ['A schedule plus triggers on monitored metric drops, with a validation gate before promotion', 'Retrain only when users complain', 'Retrain every minute', 'Never retrain'], 0, 'Combining schedule and triggers catches both gradual and sudden decay, and the gate prevents regressions.'],
            [3, 'A feature with low importance shows strong drift, but labelled performance metrics are unchanged. What is the right response?', ['Immediately retrain and redeploy', 'Treat it as low severity: log it and keep watching, since drift without performance impact does not require retraining', 'Delete the feature in production now', 'Roll back the model'], 1, 'Drift is a signal, not a verdict. Prioritise by impact on predictions and outcomes.'],
            [3, 'A fraud model blocks high-risk transactions, so you only get labels for those it allowed. Metrics on labelled data look fine but are biased. What is a fix?', ['Use only the labelled data', 'Ignore the issue', 'Raise the blocking threshold', 'Let a small random sample of would-be-blocked traffic through (or otherwise explore) to collect unbiased labels'], 3, 'Selective labels create a feedback loop. A randomised holdout provides unbiased estimates at a controlled cost.'],
        ],
        'explain' => [
            [3, 'Your fraud model\'s precision has dropped. How do you determine whether it is a pipeline bug, data drift or concept drift, and what do you do about each?', [
                ['point' => 'Rule out pipeline and data quality issues first: schema, nulls, units, recent upstream or code deploys', 'keywords' => ['pipeline', 'schema', 'null', 'quality', 'deploy', 'upstream']],
                ['point' => 'Compare current feature and prediction distributions with a reference using PSI/KS and look at when the change started', 'keywords' => ['psi', 'ks', 'distribution', 'reference', 'baseline', 'prediction']],
                ['point' => 'Segment the metrics by cohort, region or product to localise the problem', 'keywords' => ['segment', 'cohort', 'slice', 'region', 'localis']],
                ['point' => 'If inputs are stable but labels show P(Y|X) changed it is concept drift, so retrain on fresh data, validate and roll out gradually; fix pipeline bugs at the source', 'keywords' => ['concept', 'retrain', 'fresh', 'validate', 'roll', 'fix']],
            ]],
        ],
    ],
    'deployment' => [
        'mcq' => [
            [1, 'What is a canary release?', ['Every user gets the new version at once', 'The model is tested only offline', 'A small slice of traffic gets the new version first and the rollout widens as metrics stay healthy', 'Traffic is copied invisibly to the new version'], 2, 'Canary limits blast radius. Copying traffic invisibly describes shadow deployment.'],
            [1, 'What makes rollback fast and low-risk?', ['Retraining the previous model', 'Keeping the previous model version registered and deployable so traffic can be switched back', 'Rewriting the serving code', 'Waiting for the next release'], 1, 'Versioned, immutable artefacts allow a quick switch back.'],
            [1, 'Why package a model in a container image?', ['It bundles the model with its dependencies so it runs consistently across environments', 'It speeds up training', 'It tunes hyperparameters', 'It labels data'], 0, 'Containers remove "works on my machine" differences in libraries and system packages.'],
            [2, 'A 5% canary shows p99 latency up 40% while quality proxies look unchanged. What do you do?', ['Promote to 100%', 'Ignore latency because quality is unchanged', 'Increase the canary share to confirm', 'Halt or roll back and investigate, since latency is a guardrail in promotion criteria'], 3, 'Promotion gates should include latency, errors and cost as well as quality.'],
            [2, 'How does blue-green deployment differ from canary?', ['Blue-green shifts traffic gradually and canary does not', 'Blue-green runs two full environments and switches all traffic at once, allowing instant switch back; canary shifts traffic gradually', 'They are identical', 'Blue-green is used only for training'], 1, 'Blue-green favours fast cutover and rollback; canary favours gradual risk exposure.'],
            [2, 'A model passes offline validation but crashes in production on unseen categorical values. Which pre-promotion gate would have caught it?', ['More training epochs', 'A bigger GPU', 'Schema/contract and integration tests on the serving path with edge-case inputs', 'Turning off input validation'], 2, 'Offline accuracy tests do not exercise the serving code path or malformed inputs.'],
            [3, 'You want to detect a 1% relative lift in an A/B test of a new model. What is the sound approach?', ['Stop as soon as the p-value dips below 0.05', 'Run for one hour', 'Compare training accuracy', 'Pre-compute the sample size from baseline variance and minimum detectable effect, and run a fixed duration covering weekly cycles'], 3, 'Peeking inflates false positives, and small effects need adequate power and full cycles of behaviour.'],
            [3, 'A model is trained on features produced by one version of the preprocessing code, but serving uses a newer version. How do you prevent this class of failure?', ['Bundle or pin the model with the exact feature transformation version it was trained with, and test for parity', 'Always use the latest transform', 'Hard-code feature values', 'Let separate teams own each part without coordination'], 0, 'Model and feature logic are coupled; versioning them together avoids silent skew.'],
        ],
        'explain' => [
            [2, 'Describe a CI/CD pipeline for ML models and the checks that gate each stage.', [
                ['point' => 'Automated tests on code and data validation (schema, ranges, nulls) before training', 'keywords' => ['test', 'validation', 'schema', 'data', 'unit']],
                ['point' => 'Training and evaluation with a quality gate comparing against baseline or the current production model', 'keywords' => ['evaluat', 'baseline', 'gate', 'threshold', 'metric', 'compare']],
                ['point' => 'Build a versioned artefact (container, registry entry) and deploy in stages such as shadow then canary', 'keywords' => ['container', 'docker', 'registry', 'version', 'canary', 'shadow', 'staged']],
                ['point' => 'Automated monitoring and rollback triggers on latency, errors and quality guardrails', 'keywords' => ['monitor', 'rollback', 'latency', 'error', 'alert', 'guardrail']],
            ]],
        ],
    ],
    'reproducibility' => [
        'mcq' => [
            [1, 'What is the purpose of data versioning tools such as DVC?', ['Compressing models', 'Tracking dataset versions alongside code commits so a run can be tied to exact data', 'Tuning the learning rate', 'Serving predictions'], 1, 'Data changes can alter results as much as code, so datasets need versions.'],
            [1, 'Which set is best to log for each experiment?', ['Only the final accuracy', 'Nothing until the model is good', 'Only the code', 'Parameters, metrics, code commit, data version, environment and output artefacts'], 3, 'Everything needed to compare and rebuild the run should be recorded.'],
            [1, 'Results changed after a routine pip upgrade. How do you prevent this?', ['Pin dependency versions with a lock file or container image', 'Use more random seeds', 'Delete the pip cache', 'Lower the learning rate'], 0, 'Library versions affect numerics and defaults, so environments must be pinned.'],
            [2, 'Two runs with the same global seed differ because DataLoader workers apply random augmentation. What helps?', ['Remove the seed', 'Use CPU only', 'Seed the workers (worker_init_fn or a seeded generator) and seed Python, NumPy and torch', 'Increase the batch size'], 2, 'Each worker has its own random state, which must be seeded explicitly.'],
            [2, 'Model A scores 0.851 and model B 0.853, with a standard deviation of 0.004 across seeds. What do you conclude?', ['The difference is within seed noise, so you cannot claim B is better', 'B is clearly better', 'A is clearly better', 'You need a GPU to say'], 0, 'A 0.002 gap is smaller than run-to-run variation, so more seeds or a significance test are needed.'],
            [2, 'A team tunes hyperparameters repeatedly against the test set. What is wrong?', ['Nothing, it is standard', 'It needs more data', 'It is normal practice', 'The test set leaks into model selection, making the estimate optimistic; tune on validation data or CV and keep the test set for the final check'], 3, 'Repeated test-set use turns it into a validation set and biases the final estimate.'],
            [3, 'A model from six months ago cannot be rebuilt because the training table was overwritten. What is the root-cause fix?', ['Use better seeds', 'Use a smaller table', 'Immutable, versioned data snapshots (or time travel or content hashes) referenced by each run', 'Log more loss values'], 2, 'Reproducibility requires the exact data to exist; seeds cannot recover deleted data.'],
            [3, 'Identical code, data and seed give slightly different metrics on two GPU types. What is the best response?', ['Bit-exact results are always possible with seeds', 'Record hardware and library versions, enable deterministic algorithms where needed, and judge reproducibility within a statistical tolerance', 'Ignore GPUs and use fp64 everywhere', 'Discard the results'], 1, 'Parallel reductions and kernels can differ across hardware, so define acceptable tolerance and document the environment.'],
        ],
        'explain' => [
            [2, 'Design an experiment-tracking workflow for a team running hundreds of experiments a month.', [
                ['point' => 'Log params, metrics and artefacts for every run in a central tracker (e.g. MLflow or W&B)', 'keywords' => ['mlflow', 'wandb', 'weights', 'log', 'tracker', 'metrics', 'param', 'artifact', 'artefact']],
                ['point' => 'Link each run to the code commit, data version and environment', 'keywords' => ['commit', 'git', 'data version', 'dvc', 'snapshot', 'environment', 'docker', 'lock']],
                ['point' => 'Tags, naming conventions and comparison views so runs can be found and compared', 'keywords' => ['tag', 'naming', 'compare', 'dashboard', 'search', 'convention']],
                ['point' => 'Promote winners through a model registry, and use seeds and multiple runs to judge significance', 'keywords' => ['registry', 'promot', 'seed', 'variance', 'significan', 'repeat']],
            ]],
        ],
    ],
];
