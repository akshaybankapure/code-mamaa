<?php

return [
    'slug' => 'deep-learning',
    'name' => 'Deep learning',
    'description' => 'Backpropagation, architectures and the tricks that make deep networks train.',
    'skills' => [
        [
            'slug' => 'backpropagation',
            'name' => 'Backpropagation',
            'summary' => 'The chain rule applied efficiently, plus vanishing and exploding gradients.',
            'lesson' => [
                'title' => 'Backprop without the fog',
                'intuition' => "A network is a chain of functions. Backpropagation applies the chain rule from the loss backwards, reusing each layer's local gradient so the whole gradient costs about as much as one forward pass.\n\nIf each layer multiplies the gradient by something smaller than 1, it vanishes over many layers; larger than 1, it explodes.",
                'key_points' => [
                    'Forward pass caches activations; backward pass multiplies upstream gradient by local Jacobians.',
                    'Cost of backward ≈ 2× forward, independent of the number of parameters being differentiated.',
                    'Sigmoid/tanh saturate and shrink gradients; ReLU keeps gradient 1 for positive inputs.',
                    'Remedies: good initialisation (He/Xavier), normalisation layers, residual connections, gradient clipping.',
                    'Autograd frameworks build the computation graph dynamically and run reverse-mode differentiation.',
                ],
                'interview_angle' => 'You may be asked to derive gradients for a two-layer network with softmax and cross-entropy on a whiteboard. Know that d(loss)/d(logits) = softmax − one_hot.',
            ],
            'mcq' => [
                [1, 'Backpropagation is an efficient application of:', ['The chain rule of calculus', 'Bayes\' theorem', 'The central limit theorem', 'Newton\'s method'], 0, 'It is reverse-mode automatic differentiation, i.e. the chain rule applied backwards.'],
                [2, 'For softmax followed by cross-entropy loss, the gradient with respect to the logits is:', ['softmax(z) × (1 − softmax(z))', 'softmax(z) − y (one-hot target)', 'y − log softmax(z)', 'Always zero at initialisation'], 1, 'The combined derivative simplifies to predicted probabilities minus the one-hot target.'],
                [3, 'Why do residual connections help very deep networks train?', ['They reduce the parameter count', 'They give gradients an identity path so they do not shrink multiplicatively through every layer', 'They remove the need for non-linearities', 'They act as dropout'], 1, 'The skip path adds an identity term to each block\'s Jacobian, keeping gradients flowing.'],
            ],
            'explain' => [
                [2, 'Explain vanishing gradients: why they happen and three ways modern networks avoid them.', [
                    ['point' => 'Gradients are products of many per-layer factors that shrink below 1', 'keywords' => ['product', 'multipl', 'chain rule', 'less than 1', 'smaller than 1']],
                    ['point' => 'Saturating activations (sigmoid/tanh) as a cause', 'keywords' => ['sigmoid', 'tanh', 'saturat']],
                    ['point' => 'ReLU-family activations or careful initialisation', 'keywords' => ['relu', 'initiali', 'xavier', 'he init']],
                    ['point' => 'Residual connections or normalisation layers', 'keywords' => ['residual', 'skip', 'batch norm', 'layer norm', 'normali']],
                ]],
            ],
        ],
        [
            'slug' => 'transformers-attention',
            'name' => 'Attention and transformers',
            'summary' => 'Self-attention, multi-head attention, positional information and scaling costs.',
            'lesson' => [
                'title' => 'Attention is a soft lookup',
                'intuition' => "Self-attention lets each token build its representation as a weighted average of every other token's value vector. The weights come from how well its query matches each token's key.\n\nMulti-head attention runs several of these lookups in parallel so different heads can track different relationships, such as syntax or coreference.",
                'key_points' => [
                    'Attention(Q, K, V) = softmax(QKᵀ / √d_k) V.',
                    'Dividing by √d_k keeps dot products from growing with dimension and saturating the softmax.',
                    'Self-attention is O(n²) in sequence length for time and memory; this drives long-context tricks.',
                    'Transformers have no recurrence, so positional encodings (sinusoidal, learned, RoPE) inject order.',
                    'Decoder-only LLMs use causal masking so a token cannot attend to future tokens.',
                ],
                'interview_angle' => 'Be ready to write scaled dot-product attention in NumPy, explain the √d_k, and discuss KV caching for fast generation.',
            ],
            'mcq' => [
                [1, 'In scaled dot-product attention, the attention weights are computed from:', ['Values only', 'Queries and keys', 'Keys and values', 'Positional encodings only'], 1, 'Weights = softmax(QKᵀ/√d_k); values are what get averaged.'],
                [2, 'Why are dot products divided by √d_k?', ['To make attention linear in sequence length', 'To keep logits from growing with dimension, which would push softmax into regions with tiny gradients', 'To normalise the values', 'To enforce causal masking'], 1, 'Large-magnitude logits saturate softmax; scaling keeps variance roughly constant.'],
                [3, 'During autoregressive generation, a KV cache speeds up inference because:', ['It compresses the model weights', 'Keys and values for previous tokens are stored so each new step only computes them for the newest token', 'It removes the softmax', 'It makes attention O(1) memory'], 1, 'Reusing past keys and values avoids recomputing the whole prefix at every step.'],
            ],
            'explain' => [
                [2, 'Explain how self-attention works in a transformer and what its main computational limitation is.', [
                    ['point' => 'Queries, keys and values projected from the input', 'keywords' => ['query', 'queries', 'key', 'value']],
                    ['point' => 'Softmax over scaled dot products gives weights for a weighted sum', 'keywords' => ['softmax', 'dot product', 'weighted', 'scaled']],
                    ['point' => 'Multi-head attention for different relationships', 'keywords' => ['multi-head', 'multiple heads', 'heads']],
                    ['point' => 'Quadratic cost in sequence length', 'keywords' => ['quadratic', 'n^2', 'n²', 'n squared', 'sequence length']],
                ]],
            ],
        ],
        [
            'slug' => 'training-stability',
            'name' => 'Normalisation and training tricks',
            'summary' => 'BatchNorm vs LayerNorm, dropout, initialisation and mixed precision.',
            'lesson' => [
                'title' => 'Making deep nets train reliably',
                'intuition' => "Normalisation layers keep activations in a healthy range so later layers see stable inputs. BatchNorm normalises each feature across the batch; LayerNorm normalises across features within one example, so it does not depend on batch size, which is why transformers use it.\n\nDropout randomly zeroes activations in training so the network cannot rely on any single path.",
                'key_points' => [
                    'BatchNorm uses running statistics at inference; small or non-i.i.d. batches hurt it.',
                    'LayerNorm/RMSNorm are batch-independent and standard in transformers (pre-norm placement is more stable).',
                    'Dropout is scaled at train time (inverted dropout) so inference needs no change.',
                    'Mixed precision (fp16/bf16) speeds training; fp16 needs loss scaling, bf16 usually does not.',
                    'Gradient clipping by global norm prevents rare huge updates.',
                ],
                'interview_angle' => 'A favourite: "Your model works in training but predictions are bad at inference with batch size 1, why?" (BatchNorm left in train mode or poor running stats).',
            ],
            'mcq' => [
                [1, 'Which normalisation is independent of batch size and standard in transformers?', ['BatchNorm', 'LayerNorm', 'Min-max scaling', 'Dropout'], 1, 'LayerNorm normalises over features of a single example.'],
                [2, 'A model with BatchNorm performs well in training but badly at inference. A likely cause is:', ['Using ReLU', 'The model was evaluated in training mode or running statistics were poorly estimated', 'Too much weight decay', 'Using LayerNorm'], 1, 'BatchNorm must switch to stored running statistics in eval mode.'],
                [3, 'Why does fp16 mixed-precision training typically need loss scaling while bf16 usually does not?', ['bf16 has more mantissa bits', 'bf16 keeps fp32\'s exponent range, so small gradients do not underflow', 'fp16 cannot represent negative numbers', 'Loss scaling is needed for both equally'], 1, 'bf16 trades mantissa precision for fp32-like range, avoiding gradient underflow.'],
            ],
            'explain' => [
                [2, 'Compare BatchNorm and LayerNorm. Why do transformers use LayerNorm?', [
                    ['point' => 'BatchNorm normalises across the batch per feature', 'keywords' => ['across the batch', 'batch dimension', 'per feature', 'batch statistic']],
                    ['point' => 'LayerNorm normalises across features per example', 'keywords' => ['per example', 'across features', 'single example', 'each token']],
                    ['point' => 'BatchNorm depends on batch size and running stats at inference', 'keywords' => ['batch size', 'running', 'inference']],
                    ['point' => 'Sequences of variable length / small batches make LayerNorm a better fit', 'keywords' => ['variable length', 'sequence', 'small batch', 'padding']],
                ]],
            ],
        ],
    ],
];
