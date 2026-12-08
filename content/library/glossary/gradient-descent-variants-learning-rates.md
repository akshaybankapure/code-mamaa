---
title: Gradient descent variants and learning rates
description: Learn the differences between batch, mini‑batch, and stochastic gradient descent, how learning‑rate schedules work, and why these concepts matter in ML...
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Gradient descent variants and learning rates describe how model parameters are updated during optimisation.  
Batch gradient descent uses the full training set for each update, mini‑batch GD splits the data into small batches, and stochastic GD (SGD) updates after each sample. Learning‑rate schedules adjust the step size over epochs to improve convergence.  

## Explanation  
In batch GD the update rule is  
`w ← w – η * (1/N) Σ_i ∇L(w; x_i, y_i)`  
where `η` is the learning rate and `N` the dataset size. Mini‑batch GD replaces the full sum with a subset of size `B`:  
`w ← w – η * (1/B) Σ_{i∈batch} ∇L`.  
SGD uses `B=1`.  
Learning‑rate schedules can be constant, step decay (`η_t = η_0 * γ^{⌊t/k⌋}`), exponential (`η_t = η_0 * exp(-kt)`), or adaptive (Adam, RMSProp) where `η` changes per parameter.  

## Example  
```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

w = np.random.randn(3)
eta = 0.1
X = np.random.randn(100, 3)
y = np.random.randint(0, 2, 100)

# Mini‑batch GD with batch size 20
for epoch in range(5):
    for i in range(0, 100, 20):
        batch = X[i:i+20]
        yb = y[i:i+20]
        grad = np.mean((sigmoid(batch @ w) - yb)[:, None] * batch, axis=0)
        w -= eta * grad
```

## Why it matters in interviews  
Interviewers test understanding of convergence trade‑offs: batch GD is stable but slow, SGD is fast but noisy, mini‑batch balances both.  
Knowledge of learning‑rate schedules shows awareness of practical optimisation pitfalls and how to avoid exploding or vanishing gradients.  
Candidates should explain how to tune `η` and batch size for a given problem, linking to regularisation and bias‑variance considerations.  

## Related terms  
- **Momentum** – adds a velocity term to accelerate convergence.  
- **Nesterov accelerated gradient** – looks ahead before computing the gradient.  
- **Adam** – adaptive moment estimation, combines momentum and RMSProp.  
- **Learning‑rate decay** – systematic reduction of `η` over time.  
- **Batch normalisation** – normalises activations to stabilise training.  
- **Gradient clipping** – limits gradient magnitude to prevent explosion.  

## Frequently asked questions  
### What is the main difference between SGD and mini‑batch GD?  
SGD updates after each sample (`B=1`), leading to high variance but fast iterations. Mini‑batch GD uses a small subset (`B>1`), reducing variance while keeping computational efficiency.  

### When should I use a learning‑rate schedule instead of a fixed rate?  
Use a schedule when training deep nets or large datasets where a fixed `η` may cause divergence or slow convergence; schedules help escape plateaus and fine‑tune near minima.  

### How does batch size affect generalisation?  
Smaller batches introduce noise that can act as implicit regularisation, potentially improving generalisation, while very large batches may lead to sharper minima and overfitting.
