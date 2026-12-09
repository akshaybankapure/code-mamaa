---
title: Dropout regularisation and usage
description: Understand dropout regularisation, its probability mechanics, inverted dropout, and interview relevance for neural network design and optimisation
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Dropout regularisation randomly disables a fraction of neurons during training to prevent co‑adaptation. At inference the full network is used, scaling activations to match expected output.  

## Explanation  
Dropout samples a binary mask `m` from a Bernoulli distribution with probability `p` of keeping a neuron: `m_i ~ Bernoulli(p)`. The forward pass during training becomes `y = (x ⊙ m) / p`, where `⊙` is element‑wise multiplication and division by `p` implements *inverted dropout*, keeping the expected activation unchanged. This technique reduces overfitting by forcing the network to learn redundant representations.  

The method can be seen as training an exponential number of thinned networks that share weights, effectively performing model averaging. It introduces stochasticity that acts as a regularizer reducing overfitting, but is not equivalent to an L2 penalty on the weights.  

## Example  
```python
import numpy as np
x = np.array([0.5, -1.2, 0.3])
p = 0.8  # keep probability
mask = np.random.binomial(1, p, size=x.shape)
y = (x * mask) / p
print(mask, y)
```
With `p=0.8`, a typical mask might be `[1, 0, 1]`, yielding `y = [0.625, 0.0, 0.375]`. During inference, the same `x` is passed through the full layer without masking.  

## Why it matters in interviews  
Interviewers often ask how dropout mitigates overfitting and why inverted dropout is preferred. Expect questions on the expected value of activations, the impact on gradient variance, and how dropout interacts with batch normalisation. Demonstrating a clear understanding of the mask sampling and scaling shows depth in neural network regularisation.  

## Related terms  
- **L1 vs L2 regularization** – weight decay penalties that shrink coefficients differently.  
- **Bias‑variance trade‑off** – balance between model complexity and generalisation.  
- **Ensemble methods** – bagging vs boosting, of which dropout is a stochastic ensemble.  
- **Gradient descent variants** – how learning rates affect dropout’s stochastic gradients.  
- **Regularisation techniques beyond L1/L2** – e.g., weight decay, early stopping, data augmentation.  

## Frequently asked questions  
### What is the difference between dropout and stochastic depth?  
Dropout disables individual neurons; stochastic depth disables entire layers during training, reducing depth variance.  

### Does dropout work with recurrent networks?  
Yes, but care is needed: recurrent dropout keeps the same mask across time steps to preserve temporal coherence.  

### How to choose the keep probability `p`?  
Typical values are 0.5 for hidden layers and 0.8–0.9 for input layers; tune via validation or use a schedule that decreases `p` during training.
