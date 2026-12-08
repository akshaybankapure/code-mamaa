<?php

return [
    'numpy-vectorization' => [
        'mcq' => [
            [1, 'What is the shape of np.ones((4, 1)) + np.ones((1, 6))?', ['(4, 1)', '(1, 6)', '(4, 6)', 'It raises an error'], 2, 'Size-1 dimensions stretch to match the other array, giving (4, 6).'],
            [1, 'X has shape (n, d). What is the shape of X.sum(axis=0)?', ['(d,)', '(n,)', '(n, d)', '(1, n)'], 0, 'Summing over axis 0 collapses the rows and leaves one value per column, so the shape is (d,).'],
            [1, 'What happens with np.ones((3, 4)) + np.ones(3)?', ['The result has shape (3, 4)', 'The result has shape (3,)', 'The result has shape (4, 3)', 'A ValueError: shapes cannot be broadcast together'], 3, 'Broadcasting aligns shapes from the right, so 4 is compared with 3 and the shapes are incompatible. You would need b[:, None].'],
            [2, 'X has shape (n, d). Which expression subtracts each row\'s own mean from that row?', ['X - X.mean(axis=1)', 'X - X.mean(axis=1, keepdims=True)', 'X - X.mean(axis=0)', 'X - X.mean()'], 1, 'keepdims=True gives shape (n, 1) which broadcasts across columns. Without it, shape (n,) is aligned with the last axis (d) and is wrong or errors.'],
            [2, 'A teammate replaces a for loop with np.vectorize(f)(arr) and sees almost no speedup. Why?', ['NumPy cannot vectorise Python functions at all', 'It needs float32 arrays', 'It needs a GPU', 'np.vectorize is a convenience wrapper that still calls the Python function once per element'], 3, 'np.vectorize does not compile f. Real speedups need whole-array operations such as ufuncs, broadcasting or matmul.'],
            [2, 'A has shape (b, n, d) and B has shape (b, d, m). Which expression gives the batched product of shape (b, n, m)?', ['A @ B', 'np.dot(A, B)', 'A * B', 'A.T @ B'], 0, '@ treats leading dimensions as a batch. np.dot on N-d arrays sums over different axes and returns shape (b, n, b, m).'],
            [3, 'Which is a numerically stable logsumexp for a vector x?', ['np.log(np.exp(x).sum())', 'np.log(np.exp(x - x.min()).sum())', 'x.max() + np.log(np.exp(x - x.max()).sum())', 'np.log(np.exp(x - x.max()).sum())'], 2, 'Subtracting the max keeps exp in range, and the max must be added back. Option D forgets to add it back; option B can still overflow and also omits the shift.'],
            [3, 'You compute pairwise squared distances for X (50000, 128) and Y (50000, 128) with ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1) and the process is killed. What is the cause and fix?', ['Python recursion limit; rewrite with loops', 'A (n, m, d) intermediate is materialised; use ‖x‖² + ‖y‖² − 2x·y via matmul, or process in chunks', 'sum(-1) copies the data; use axis=0 instead', 'float64 is required; switch to int arrays'], 1, 'The broadcast difference has n*m*d elements, far too large for memory. The matmul expansion only needs an (n, m) result.'],
        ],
        'explain' => [
            [2, 'Implement scaled dot-product attention for a batch in NumPy with no Python loops. Walk through the shapes and any numerical concerns.', [
                ['point' => 'Scores are Q K^T scaled by 1/sqrt(d_k), using a batched matmul with shapes (b, n, d) x (b, d, m)', 'keywords' => ['sqrt', 'scale', 'matmul', 'batch', 'transpose']],
                ['point' => 'Apply a mask (padding or causal) by setting disallowed scores to a large negative value before softmax', 'keywords' => ['mask', 'causal', 'padding', 'negative', '-inf']],
                ['point' => 'Stable softmax over the key axis: subtract the row max, exponentiate, normalise with keepdims', 'keywords' => ['softmax', 'max', 'stable', 'keepdims', 'axis']],
                ['point' => 'Weighted sum of values: weights @ V gives output of shape (b, n, d_v)', 'keywords' => ['weights', 'value', 'output', 'shape', 'sum']],
            ]],
        ],
    ],
    'algorithms-from-scratch' => [
        'mcq' => [
            [1, 'What does k-NN do at training time?', ['Fits weights with gradient descent', 'It essentially just stores the training data', 'Minimises a loss function', 'Builds a decision tree and prunes it'], 1, 'k-NN is a lazy learner: the work happens at prediction time, when it finds neighbours.'],
            [1, 'Which formula is the closed-form least-squares solution for linear regression (X full column rank)?', ['w = Xᵀy', 'w = (XXᵀ)⁻¹y', 'w = X⁻¹yᵀ', 'w = (XᵀX)⁻¹Xᵀy'], 3, 'Setting the gradient of the squared error to zero gives the normal equations XᵀXw = Xᵀy.'],
            [1, 'What is the Gini impurity of a binary node with 50% of each class?', ['0.5', '1.0', '0', '0.25'], 0, 'Gini = 1 − (0.5² + 0.5²) = 0.5, the maximum for two classes.'],
            [2, 'Your from-scratch logistic regression loss becomes inf/NaN within a few steps because some predictions saturate to exactly 0 or 1. What is the standard fix?', ['Remove the bias term', 'Collect more data', 'Clip probabilities to [eps, 1 - eps] or compute the loss stably from logits', 'Switch to mean squared error'], 2, 'log(0) is -inf. Clipping or using a stable log-sigmoid formulation avoids it; switching to MSE sidesteps the problem but loses the right loss.'],
            [2, 'How do you add L2 regularisation with strength lambda to the logistic regression gradient?', ['Add lambda * w to dw, usually excluding the bias', 'Add the constant lambda to dw', 'Subtract lambda * w from the loss', 'Add lambda * sign(w) to dw'], 0, 'The penalty (lambda/2)‖w‖² has gradient lambda * w. The sign(w) form is the L1 penalty.'],
            [2, 'A decision tree grown to full depth gets 100% training accuracy and 70% validation accuracy. What is happening and what do you try?', ['Underfitting; make the tree deeper', 'Overfitting; limit depth, set min samples per leaf or prune', 'Vanishing gradients; lower the learning rate', 'Label noise is impossible; fix the metric'], 1, 'A large train/validation gap means overfitting. Trees have no learning rate, and more depth makes it worse.'],
            [3, 'k-NN on features age (0-100) and income (0-200000) performs poorly. What is the likely problem and fix?', ['Age is irrelevant by definition', 'k is too small; set k = n', 'Euclidean distance is dominated by income; switching to Manhattan distance fixes it', 'Distances are dominated by income; standardise or scale the features'], 3, 'Distance-based methods need comparable scales. Manhattan distance is still dominated by the larger-scale feature.'],
            [3, 'Softmax regression with X of shape (n, d), probabilities P and one-hot labels Y both (n, K). Which is the gradient of the mean cross-entropy w.r.t. the weights W of shape (d, K)?', ['X (P - Y) / n', '(P - Y)ᵀ Xᵀ / n', 'Xᵀ (P - Y) / n', 'Xᵀ (Y - P) / n'], 2, 'It generalises Xᵀ(p - y)/n and has shape (d, K). Options A and B have incompatible shapes, and D has the wrong sign for descent.'],
        ],
        'explain' => [
            [3, 'Implement a decision tree classifier from scratch. Describe the split search, the recursion and how you would control overfitting.', [
                ['point' => 'Impurity measure (Gini or entropy) and information gain to score a split', 'keywords' => ['gini', 'entropy', 'impurity', 'information gain', 'gain']],
                ['point' => 'Best split search: for each feature, sort values and evaluate candidate thresholds efficiently with running class counts', 'keywords' => ['threshold', 'sort', 'feature', 'candidate', 'best split']],
                ['point' => 'Recursive build with stopping rules: pure node, max depth, min samples, no gain', 'keywords' => ['recurs', 'stop', 'depth', 'leaf', 'pure', 'min samples']],
                ['point' => 'Prediction by traversal with majority class at leaves; control overfitting with pruning, depth limits or ensembles', 'keywords' => ['majority', 'traverse', 'predict', 'prun', 'overfit', 'forest']],
            ]],
        ],
    ],
    'pytorch-basics' => [
        'mcq' => [
            [1, 'Which call turns off dropout for evaluation?', ['model.train()', 'torch.no_grad()', 'optimizer.zero_grad()', 'model.eval()'], 3, 'model.eval() switches dropout and BatchNorm to inference behaviour. no_grad only disables gradient tracking.'],
            [1, 'What does loss.backward() do?', ['Updates the weights', 'Computes gradients of the loss and stores them in each parameter\'s .grad', 'Resets the gradients to zero', 'Moves the model to the GPU'], 1, 'backward() runs autograd. The optimiser step is what applies the update.'],
            [1, 'x = torch.zeros(4, 5). What is x.reshape(-1).shape?', ['(4,)', '(5,)', 'torch.Size([20])', '(4, 5, 1)'], 2, '-1 infers the size from the remaining elements: 4 * 5 = 20.'],
            [2, 'You accumulate total += loss over an epoch and GPU memory grows every iteration. What is the fix?', ['Use loss.item() (or loss.detach()) when accumulating', 'Call zero_grad twice', 'Switch to model.eval()', 'Only reduce the learning rate'], 0, 'Adding the loss tensor keeps each iteration\'s autograd graph alive. .item() gives a plain Python float.'],
            [2, 'RuntimeError: Expected all tensors to be on the same device. What is the usual cause?', ['Learning rate is too high', 'Batch size is too large', 'The model is on the GPU but the input batch is still on the CPU (or vice versa)', 'The wrong loss function'], 2, 'Move both model and each batch with .to(device).'],
            [2, 'You use nn.BCEWithLogitsLoss. What should the final layer of the model output?', ['Sigmoid probabilities', 'Softmax probabilities', 'ReLU activations', 'Raw logits, because the loss applies the sigmoid internally'], 3, 'BCEWithLogitsLoss fuses sigmoid and BCE for numerical stability; adding your own sigmoid would apply it twice.'],
            [3, 'You want an effective batch of 64 but only 16 samples fit in memory. Which gradient accumulation scheme is correct?', ['Scale loss by 1/4, call backward every micro-batch, and call optimizer.step() then zero_grad() every 4 micro-batches', 'Call optimizer.step() every micro-batch but zero_grad() only every 4', 'Call zero_grad() every micro-batch and step() every 4', 'Sum the 4 losses and call backward only on the last micro-batch'], 0, 'Gradients add up in .grad across backward calls, so scaling by 1/4 gives the average. Zeroing every micro-batch would discard them, and summing losses keeps all graphs in memory.'],
            [3, 'RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation. What does it mean?', ['The learning rate is too large', 'A tensor saved for the backward pass was changed in place (for example x += 1 or relu_) before backward ran', 'zero_grad was not called', 'DataLoader workers crashed'], 1, 'Autograd saves some tensors for backward; mutating them invalidates the saved values. Use out-of-place ops or clone.'],
        ],
        'explain' => [
            [3, 'Your PyTorch model\'s loss turns NaN after a few hundred steps. How do you debug it?', [
                ['point' => 'Check inputs and labels for NaN/inf, bad scaling or out-of-range class indices', 'keywords' => ['nan', 'input', 'data', 'label', 'inf', 'normali']],
                ['point' => 'Check the learning rate and use gradient clipping to prevent exploding gradients', 'keywords' => ['learning rate', 'lr', 'clip', 'explod', 'gradient norm']],
                ['point' => 'Look for numerically unstable operations such as log(0), division by zero, softmax then log; use fused stable losses and eps', 'keywords' => ['log', 'zero', 'stable', 'eps', 'logits', 'division']],
                ['point' => 'Use tools: torch.autograd.set_detect_anomaly, log per-layer gradient norms, bisect to the first bad step; for mixed precision check loss scaling', 'keywords' => ['anomaly', 'detect', 'norm', 'mixed precision', 'amp', 'loss scal', 'bisect']],
            ]],
        ],
    ],
];
