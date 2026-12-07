<?php

return [
    'slug' => 'ml-fundamentals',
    'name' => 'ML fundamentals and math',
    'description' => 'The concepts every ML interview opens with: generalisation, regularisation, optimisation and evaluation.',
    'skills' => [
        [
            'slug' => 'bias-variance',
            'name' => 'Bias, variance and generalisation',
            'summary' => 'Why models underfit or overfit, and how to diagnose which one you have.',
            'lesson' => [
                'title' => 'Bias-variance in ten minutes',
                'intuition' => "A model's error on new data has three parts: bias (wrong assumptions, so it misses the pattern), variance (too sensitive to the particular training sample) and irreducible noise.\n\nA straight line through a curve has high bias. A degree-20 polynomial through 15 points has high variance: retrain on a new sample and it changes wildly.",
                'key_points' => [
                    'Expected test error = bias² + variance + irreducible noise (for squared loss).',
                    'High bias: training and validation error are both high and close together.',
                    'High variance: training error is low but validation error is much higher.',
                    'Fix bias with a richer model, better features or less regularisation; fix variance with more data, regularisation, simpler models or ensembling (bagging).',
                    'Learning curves (error vs training-set size) are the fastest way to tell which problem you have.',
                ],
                'interview_angle' => 'Interviewers rarely want the formula alone. They give you train and validation numbers and ask what you would do next. Name the diagnosis, then two concrete fixes and how you would confirm them.',
            ],
            'mcq' => [
                [1, 'Your model has 2% training error and 25% validation error. What is the most likely problem?', ['High bias (underfitting)', 'High variance (overfitting)', 'Label leakage', 'Irreducible noise'], 1, 'A large gap between training and validation error is the classic sign of high variance.'],
                [2, 'Which change is MOST likely to reduce variance without changing the model family?', ['Adding polynomial features', 'Reducing the L2 penalty', 'Collecting more training data', 'Training for more epochs'], 2, 'More data reduces variance; the other options increase model capacity or fit.'],
                [3, 'Bagging (as in random forests) mainly reduces error by:', ['Reducing bias by fitting residuals sequentially', 'Reducing variance by averaging decorrelated models', 'Reducing irreducible noise', 'Reducing both bias and variance equally'], 1, 'Averaging many high-variance, partly decorrelated trees lowers variance; boosting is the method that attacks bias.'],
            ],
            'explain' => [
                [2, 'Explain the bias-variance trade-off and how you would tell, from training and validation curves, which side a model is on.', [
                    ['point' => 'Defines bias as error from overly simple assumptions (underfitting)', 'keywords' => ['underfit', 'too simple', 'assumption']],
                    ['point' => 'Defines variance as sensitivity to the training sample (overfitting)', 'keywords' => ['overfit', 'sensitive', 'memoriz', 'memoris']],
                    ['point' => 'Uses the gap between training and validation error to diagnose', 'keywords' => ['gap', 'validation error', 'training error', 'learning curve']],
                    ['point' => 'Gives concrete fixes for each side', 'keywords' => ['regulari', 'more data', 'more features', 'complex']],
                ]],
            ],
        ],
        [
            'slug' => 'regularization',
            'name' => 'Regularisation',
            'summary' => 'L1, L2, dropout and early stopping: what each does and when to use it.',
            'lesson' => [
                'title' => 'Regularisation: L1, L2 and friends',
                'intuition' => "Regularisation adds a cost for complexity so the model prefers simpler explanations. L2 (ridge) shrinks all weights smoothly toward zero. L1 (lasso) pushes some weights to exactly zero, so it also selects features.\n\nIn deep learning, dropout, weight decay, data augmentation and early stopping play the same role.",
                'key_points' => [
                    'L2 adds λ‖w‖² to the loss; it corresponds to a Gaussian prior on weights.',
                    'L1 adds λ‖w‖₁; its corners make exact zeros likely, giving sparse models (a Laplace prior).',
                    'Elastic net mixes both and behaves better with correlated features than pure L1.',
                    'λ is chosen by cross-validation; features must be scaled first or the penalty is unfair.',
                    'Early stopping and dropout are implicit regularisers; weight decay equals L2 for plain SGD but not for Adam (hence AdamW).',
                ],
                'interview_angle' => 'Expect "why does L1 give sparsity?" (draw the diamond vs circle constraint) and "what happens if you forget to scale features before ridge?".',
            ],
            'mcq' => [
                [1, 'Which penalty tends to set some weights exactly to zero?', ['L2 (ridge)', 'L1 (lasso)', 'Dropout', 'Batch normalisation'], 1, 'The L1 penalty has corners on the axes, so optimal solutions often land on them, giving zero weights.'],
                [2, 'Why should features be standardised before fitting ridge regression?', ['Ridge cannot handle negative values', 'The penalty treats all weights equally, so feature scale changes how much each is shrunk', 'It makes the closed-form solution exist', 'It removes multicollinearity'], 1, 'Without scaling, features measured in small units need large weights and get penalised more.'],
                [3, 'Why was AdamW introduced instead of adding an L2 term to the loss with Adam?', ['L2 makes Adam diverge', 'With adaptive learning rates, an L2 gradient term is rescaled per parameter, so it no longer acts as uniform weight decay', 'Adam has no learning rate', 'L2 and weight decay are identical in Adam'], 1, 'Decoupling weight decay from the adaptive gradient restores the intended uniform shrinkage.'],
            ],
            'explain' => [
                [2, 'Compare L1 and L2 regularisation. When would you choose each, and why does L1 produce sparse models?', [
                    ['point' => 'L2 shrinks weights smoothly; L1 drives some to exactly zero', 'keywords' => ['zero', 'sparse', 'shrink']],
                    ['point' => 'Geometric or prior explanation of sparsity (diamond corners or Laplace prior)', 'keywords' => ['diamond', 'corner', 'laplace', 'geometr', 'constraint']],
                    ['point' => 'L1 for feature selection, L2 for correlated features or stability', 'keywords' => ['feature selection', 'correlated', 'stable', 'stability']],
                    ['point' => 'Mentions tuning lambda with cross-validation or scaling features', 'keywords' => ['cross-validation', 'cross validation', 'lambda', 'scale', 'standardi']],
                ]],
            ],
        ],
        [
            'slug' => 'gradient-descent',
            'name' => 'Optimisation and gradient descent',
            'summary' => 'SGD, momentum, Adam, learning rates and why training diverges.',
            'lesson' => [
                'title' => 'Gradient descent and its variants',
                'intuition' => "Gradient descent walks downhill on the loss surface, one step of size η in the direction of the negative gradient. Stochastic gradient descent estimates that gradient from a mini-batch, which is noisier but far cheaper and often generalises better.\n\nMomentum smooths the path by remembering past gradients; Adam additionally scales each parameter's step by a running estimate of its gradient's magnitude.",
                'key_points' => [
                    'Update: w ← w − η ∇L(w). Too large η diverges or oscillates; too small crawls.',
                    'Mini-batch size trades gradient noise against hardware efficiency.',
                    'Momentum accumulates a velocity term, helping through ravines and small local bumps.',
                    'Adam = momentum + per-parameter adaptive scaling (RMSProp) with bias correction.',
                    'Learning-rate warmup and decay schedules are standard for large models.',
                ],
                'interview_angle' => 'Common follow-ups: "Your loss is NaN after 200 steps, what do you check?" (learning rate, gradient clipping, bad data, log of zero) and "SGD vs Adam, which generalises better?".',
            ],
            'mcq' => [
                [1, 'Training loss oscillates wildly and then becomes NaN. The first thing to try is:', ['Increase the learning rate', 'Lower the learning rate or add gradient clipping', 'Add more layers', 'Remove the validation set'], 1, 'Divergence is usually a step size that is too large or exploding gradients.'],
                [2, 'What does momentum add to plain SGD?', ['A per-parameter learning rate', 'An exponentially decaying average of past gradients used as the step direction', 'Second-order Hessian information', 'Random restarts'], 1, 'Momentum keeps a velocity term that smooths and accelerates updates.'],
                [3, 'Why does Adam apply bias correction to its moment estimates early in training?', ['To prevent overfitting', 'Because the moving averages start at zero and are biased toward zero in early steps', 'To make it equivalent to SGD', 'To normalise the inputs'], 1, 'Initialising moments at zero biases them low until enough steps have accumulated.'],
            ],
            'explain' => [
                [2, 'Walk me through how Adam works and when you might still prefer SGD with momentum.', [
                    ['point' => 'Describes first moment (momentum, running mean of gradients)', 'keywords' => ['momentum', 'first moment', 'mean of gradient', 'moving average']],
                    ['point' => 'Describes second moment scaling per parameter', 'keywords' => ['second moment', 'variance', 'squared gradient', 'per-parameter', 'per parameter', 'adaptive']],
                    ['point' => 'Mentions bias correction or hyperparameters beta1/beta2', 'keywords' => ['bias correction', 'beta']],
                    ['point' => 'Gives a reason to prefer SGD (generalisation, simplicity, vision benchmarks)', 'keywords' => ['generali', 'sgd']],
                ]],
            ],
        ],
    ],
];
