<?php

return [
    'slug' => 'ml-coding',
    'name' => 'ML coding',
    'description' => 'Implementing ML from scratch in NumPy and PyTorch under interview time pressure.',
    'skills' => [
        [
            'slug' => 'numpy-vectorization',
            'name' => 'NumPy and vectorisation',
            'summary' => 'Broadcasting, axis operations and replacing Python loops with array maths.',
            'lesson' => [
                'title' => 'Think in arrays',
                'intuition' => "Interviewers watch for Python loops over rows. Vectorised NumPy expresses the same maths as whole-array operations, which run in optimised C and read closer to the formula.\n\nBroadcasting stretches arrays with size-1 dimensions to match, so (n, d) − (1, d) subtracts a row from every row without copying.",
                'key_points' => [
                    'Broadcasting compares shapes from the right; dimensions must be equal or 1.',
                    'Pairwise squared distances: ‖a‖² + ‖b‖² − 2ab, computed with one matrix multiply.',
                    'Use keepdims=True on reductions to keep shapes broadcast-friendly.',
                    'Numerically stable softmax subtracts the row max before exp.',
                    'Prefer @ / np.einsum for matrix products; avoid np.vectorize (it is still a loop).',
                ],
                'interview_angle' => 'Expect "compute pairwise distances between two point sets without loops" or "implement a stable softmax". Say the shapes out loud as you go.',
            ],
            'mcq' => [
                [1, 'What is the shape of A + b where A is (5, 3) and b is (3,)?', ['(5, 3)', '(3, 5)', 'Error', '(5,)'], 0, 'b broadcasts across the 5 rows.'],
                [2, 'Why subtract the max logit before computing softmax?', ['It changes the probabilities', 'It prevents overflow in exp() without changing the result', 'It makes the output sum to 2', 'It is required for gradients'], 1, 'Softmax is invariant to adding a constant to all logits, and subtracting the max keeps exp() in range.'],
                [3, 'X is (n, d) and Y is (m, d). Which expression gives the (n, m) matrix of squared Euclidean distances?', ['(X - Y) ** 2', '(X**2).sum(1)[:, None] + (Y**2).sum(1)[None, :] - 2 * X @ Y.T', 'X @ Y.T', 'np.linalg.norm(X - Y)'], 1, 'Expand ‖x − y‖² = ‖x‖² + ‖y‖² − 2x·y and broadcast.'],
            ],
            'explain' => [
                [2, 'Talk me through how you would implement k-means clustering in NumPy without Python loops over data points.', [
                    ['point' => 'Initialise centroids (random points or k-means++)', 'keywords' => ['initiali', 'random', 'k-means++', 'kmeans++']],
                    ['point' => 'Vectorised distance matrix between points and centroids', 'keywords' => ['distance', 'broadcast', 'matrix']],
                    ['point' => 'Assign with argmin, update centroids as means', 'keywords' => ['argmin', 'mean', 'assign']],
                    ['point' => 'Stopping criterion and empty-cluster handling', 'keywords' => ['converge', 'stop', 'empty', 'iteration', 'tolerance']],
                ]],
            ],
        ],
        [
            'slug' => 'algorithms-from-scratch',
            'name' => 'Classic algorithms from scratch',
            'summary' => 'Linear and logistic regression, decision trees and k-NN implemented by hand.',
            'lesson' => [
                'title' => 'Logistic regression by hand',
                'intuition' => "Logistic regression is the most common from-scratch question because it touches everything: a linear model, a sigmoid, a loss (binary cross-entropy), a gradient and an optimisation loop.\n\nThe gradient has a beautifully simple form: Xᵀ(σ(Xw) − y) / n.",
                'key_points' => [
                    'Prediction: p = σ(Xw + b); loss = −mean(y log p + (1−y) log(1−p)).',
                    'Gradient: dw = Xᵀ(p − y)/n, db = mean(p − y).',
                    'Clip probabilities or use log-sum-exp tricks to avoid log(0).',
                    'Decision tree split: choose feature/threshold maximising information gain or Gini reduction.',
                    'k-NN has no training step; prediction cost is O(n·d) per query without an index.',
                ],
                'interview_angle' => 'You will be asked to code it, then extend it: add L2 regularisation, handle multi-class (softmax), or explain why MSE is a poor loss for classification.',
            ],
            'mcq' => [
                [1, 'Logistic regression outputs a probability by applying which function to a linear score?', ['ReLU', 'Sigmoid', 'Tanh', 'Softplus'], 1, 'σ(z) = 1 / (1 + e^(−z)) maps scores to (0, 1).'],
                [2, 'For logistic regression with binary cross-entropy, the gradient of the mean loss with respect to w is:', ['Xᵀ(y − p)', 'Xᵀ(p − y) / n', '(p − y)²', 'XXᵀw'], 1, 'The sigmoid and log-loss derivatives combine into Xᵀ(p − y)/n.'],
                [3, 'Why is mean squared error a poor loss for logistic regression?', ['It cannot be computed', 'Combined with a sigmoid it gives a non-convex objective with weak gradients when predictions are confidently wrong', 'It only works for multi-class', 'It ignores the bias term'], 1, 'Cross-entropy keeps the problem convex and penalises confident mistakes strongly.'],
            ],
            'explain' => [
                [2, 'How would you implement logistic regression from scratch, and how would you test that it is correct?', [
                    ['point' => 'Sigmoid over a linear score', 'keywords' => ['sigmoid', 'linear']],
                    ['point' => 'Binary cross-entropy loss', 'keywords' => ['cross-entropy', 'cross entropy', 'log loss', 'log-loss', 'likelihood']],
                    ['point' => 'Gradient descent update with the X^T(p - y) gradient', 'keywords' => ['gradient', 'learning rate', 'update']],
                    ['point' => 'Testing: gradient check, compare with a library, or synthetic separable data', 'keywords' => ['gradient check', 'sklearn', 'scikit', 'synthetic', 'compare', 'finite difference']],
                ]],
            ],
        ],
        [
            'slug' => 'pytorch-basics',
            'name' => 'PyTorch training loops',
            'summary' => 'Tensors, autograd, modules, the training loop and common bugs.',
            'lesson' => [
                'title' => 'The five-line training loop',
                'intuition' => "Almost every PyTorch training loop is the same: forward pass, compute loss, zero gradients, backward, optimiser step. Most interview bugs are in the details: forgetting zero_grad, leaving the model in train mode for evaluation, or mismatched devices and shapes.",
                'key_points' => [
                    'Loop: optimizer.zero_grad(); loss = criterion(model(x), y); loss.backward(); optimizer.step().',
                    'model.train() vs model.eval() changes dropout and BatchNorm behaviour.',
                    'Wrap evaluation in torch.no_grad() to save memory and time.',
                    'nn.CrossEntropyLoss expects raw logits and integer class labels (it applies log-softmax itself).',
                    'Move model and tensors to the same device; use DataLoader with shuffle for training.',
                ],
                'interview_angle' => 'You may get buggy code and be asked to find the issues. Check zero_grad, eval mode, no_grad, loss inputs (logits vs probabilities) and detach() when logging.',
            ],
            'mcq' => [
                [1, 'What happens if you forget optimizer.zero_grad() in a training loop?', ['Nothing', 'Gradients accumulate across steps, producing wrong updates', 'The model will not compile', 'The learning rate resets'], 1, 'PyTorch accumulates gradients into .grad by default.'],
                [2, 'nn.CrossEntropyLoss should be given:', ['Softmax probabilities and one-hot labels', 'Raw logits and integer class indices', 'Log probabilities and floats', 'Sigmoid outputs'], 1, 'It applies log-softmax internally, so passing probabilities double-applies softmax.'],
                [3, 'Validation accuracy fluctuates between runs on the same checkpoint. The most likely bug is:', ['Using Adam', 'Evaluating without model.eval(), so dropout is still active', 'Using torch.no_grad()', 'Shuffling the training set'], 1, 'Dropout in train mode makes predictions random.'],
            ],
            'explain' => [
                [1, 'Describe a standard PyTorch training and evaluation loop, and three bugs you would look for in a teammate\'s version.', [
                    ['point' => 'Forward, loss, backward, optimiser step', 'keywords' => ['forward', 'backward', 'step']],
                    ['point' => 'zero_grad to reset gradients', 'keywords' => ['zero_grad', 'zero grad', 'accumulat']],
                    ['point' => 'eval mode and no_grad for validation', 'keywords' => ['eval()', 'eval mode', 'no_grad', 'no grad']],
                    ['point' => 'Loss input or device mismatches', 'keywords' => ['logits', 'device', 'cuda', 'shape']],
                ]],
            ],
        ],
    ],
];
