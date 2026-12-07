<?php

return [
    'slug' => 'stats-experimentation',
    'name' => 'Statistics and experimentation',
    'description' => 'Probability, hypothesis tests and A/B testing: the backbone of data science interviews.',
    'skills' => [
        [
            'slug' => 'probability-bayes',
            'name' => 'Probability and Bayes',
            'summary' => 'Conditional probability, Bayes\' rule and common distributions.',
            'lesson' => [
                'title' => 'Bayes\' rule in practice',
                'intuition' => "Bayes' rule updates a belief with evidence: P(A|B) = P(B|A)·P(A) / P(B). The classic trap is ignoring the base rate. A 99%-accurate test for a disease affecting 1 in 1,000 people still produces mostly false positives.",
                'key_points' => [
                    'P(A|B) = P(B|A) P(A) / P(B); P(B) expands by the law of total probability.',
                    'Base-rate neglect is the most common error in interview puzzles.',
                    'Know Bernoulli, binomial, Poisson, normal and exponential, with their means and variances.',
                    'Expected value is linear even for dependent variables.',
                    'Independence means P(A∩B) = P(A)P(B); mutually exclusive events are NOT independent (unless one has probability zero).',
                ],
                'interview_angle' => 'Expect a medical-test or spam-filter puzzle. Write the numbers as counts out of 100,000 people; it is faster and harder to get wrong.',
            ],
            'mcq' => [
                [1, 'If A and B are independent, P(A and B) equals:', ['P(A) + P(B)', 'P(A) × P(B)', 'P(A | B) × P(A)', '0'], 1, 'That is the definition of independence.'],
                [2, 'A disease affects 1% of people. A test has 90% sensitivity and 9% false-positive rate. Roughly what is P(disease | positive)?', ['90%', '50%', '9%', '1%'], 2, '0.9×0.01 / (0.9×0.01 + 0.09×0.99) ≈ 0.009 / 0.098 ≈ 9%.'],
                [3, 'The number of support tickets per hour, arriving independently at a constant average rate, is best modelled by:', ['A normal distribution', 'A Poisson distribution', 'A uniform distribution', 'A beta distribution'], 1, 'Counts of independent events in a fixed interval at a constant rate are Poisson.'],
            ],
            'explain' => [
                [2, 'Explain Bayes\' theorem using a medical test example, and why a highly accurate test can still give mostly false positives.', [
                    ['point' => 'States Bayes\' rule with prior, likelihood and evidence', 'keywords' => ['prior', 'likelihood', 'posterior', 'p(a|b)', 'bayes']],
                    ['point' => 'Base rate (prevalence) drives the result', 'keywords' => ['base rate', 'prevalence', 'rare']],
                    ['point' => 'Distinguishes sensitivity and false-positive rate', 'keywords' => ['sensitivity', 'false positive', 'specificity']],
                    ['point' => 'Works through numbers or counts', 'keywords' => ['out of', '1000', '1,000', '100,000', 'per', '%']],
                ]],
            ],
        ],
        [
            'slug' => 'hypothesis-testing',
            'name' => 'Hypothesis testing',
            'summary' => 'p-values, confidence intervals, errors, power and multiple testing.',
            'lesson' => [
                'title' => 'What a p-value really says',
                'intuition' => "A p-value is the probability of seeing data at least this extreme if the null hypothesis were true. It is not the probability the null is true. A confidence interval gives the range of effect sizes compatible with the data, which is usually more useful than a yes/no.",
                'key_points' => [
                    'Type I error (α): false positive; Type II error (β): false negative; power = 1 − β.',
                    'Power rises with sample size, effect size and α; falls with variance.',
                    'A 95% CI excludes zero exactly when a two-sided test rejects at α = 0.05.',
                    'Testing many hypotheses inflates false positives; use Bonferroni or false discovery rate control.',
                    'Statistical significance is not practical significance; report effect sizes.',
                ],
                'interview_angle' => 'You will be asked to explain a p-value to a product manager in one sentence. Practise: "If the change did nothing, we would see a difference this big only 3% of the time."',
            ],
            'mcq' => [
                [1, 'A Type I error is:', ['Failing to detect a real effect', 'Rejecting the null hypothesis when it is actually true', 'Using the wrong test', 'Having too much data'], 1, 'It is a false positive.'],
                [2, 'A p-value of 0.03 means:', ['There is a 3% chance the null hypothesis is true', 'If the null were true, data at least this extreme would occur about 3% of the time', 'The effect size is 3%', 'The result is practically important'], 1, 'It is a statement about the data assuming the null.'],
                [3, 'You test 20 independent metrics at α = 0.05 and the treatment truly does nothing. The chance of at least one "significant" result is about:', ['5%', '20%', '64%', '100%'], 2, '1 − 0.95^20 ≈ 0.64.'],
            ],
            'explain' => [
                [2, 'Explain statistical power. How would you increase it, and why does it matter before running an experiment?', [
                    ['point' => 'Power is the probability of detecting a true effect (1 - beta)', 'keywords' => ['1 - beta', '1-beta', 'true effect', 'detect', 'false negative', 'type ii']],
                    ['point' => 'Increase by sample size or larger effect / lower variance', 'keywords' => ['sample size', 'more users', 'variance', 'effect size']],
                    ['point' => 'Trade-off with significance level alpha', 'keywords' => ['alpha', 'significance level', 'type i']],
                    ['point' => 'Pre-experiment sample size calculation / minimum detectable effect', 'keywords' => ['minimum detectable', 'mde', 'sample size calculation', 'before']],
                ]],
            ],
        ],
        [
            'slug' => 'ab-testing',
            'name' => 'A/B testing in practice',
            'summary' => 'Experiment design, randomisation units, guardrails, peeking and novelty effects.',
            'lesson' => [
                'title' => 'Running experiments you can trust',
                'intuition' => "An A/B test randomly splits users so the only systematic difference between groups is the change. Most bad decisions come from design flaws, not the maths: the wrong randomisation unit, stopping early when results look good, or ignoring that users behave differently at first simply because something is new.",
                'key_points' => [
                    'Pick the primary metric, guardrail metrics and minimum detectable effect before starting.',
                    'Randomise at the unit the metric is measured on (user, session, cluster for network effects).',
                    'Peeking and stopping early inflates false positives; fix duration or use sequential methods.',
                    'Check sample ratio mismatch (SRM): a 50/50 split that came out 52/48 signals a bug.',
                    'Novelty and primacy effects fade; run at least one or two full weekly cycles.',
                ],
                'interview_angle' => 'Product case questions often end in "the test is significant, do we ship?" Check SRM, guardrails, segment consistency, novelty, and practical size of the effect before saying yes.',
            ],
            'mcq' => [
                [1, 'Why are users randomly assigned to control and treatment?', ['To make the test faster', 'So differences between groups are due to the change, not pre-existing differences', 'To reduce server load', 'To increase the effect size'], 1, 'Randomisation balances confounders on average.'],
                [2, 'A 50/50 test ends with 50,400 users in control and 47,100 in treatment. You should first:', ['Ship the winner', 'Investigate a sample ratio mismatch, which suggests an assignment or logging bug', 'Double the test length', 'Ignore it, splits are never exact'], 1, 'A difference this large is extremely unlikely by chance and invalidates the results.'],
                [3, 'For a social feature where users influence their friends, user-level randomisation can bias results because:', ['Users dislike experiments', 'Treatment effects spill over to control users through the network (interference)', 'It reduces sample size', 'It causes SRM'], 1, 'Use cluster or graph-based randomisation to limit interference.'],
            ],
            'explain' => [
                [3, 'Walk me through designing an A/B test for a new checkout button, from hypothesis to the ship decision.', [
                    ['point' => 'Hypothesis and primary metric (e.g. conversion)', 'keywords' => ['hypothesis', 'conversion', 'primary metric']],
                    ['point' => 'Guardrail metrics', 'keywords' => ['guardrail', 'revenue', 'latency', 'refund']],
                    ['point' => 'Sample size / power / minimum detectable effect and duration', 'keywords' => ['sample size', 'power', 'mde', 'minimum detectable', 'duration', 'weeks']],
                    ['point' => 'Randomisation unit and checks like SRM', 'keywords' => ['randomi', 'srm', 'sample ratio', 'unit']],
                    ['point' => 'Avoid peeking; consider novelty effects and segments', 'keywords' => ['peek', 'novelty', 'segment', 'early stopping']],
                ]],
            ],
        ],
    ],
];
