---
title: L1 vs L2 regularization
description: Compare L1 and L2 regularization by penalty shape, sparsity, and geometry. Learn when to use Lasso, Ridge, or Elastic Net, and how weight decay behaves in neural networks.
track: ml-fundamentals
updated: 2026-12-08
review: flagged
---
L1 regularization (Lasso) adds the sum of absolute weights to the loss function, promoting sparsity by driving coefficients to exactly zero. L2 regularization (Ridge) adds the sum of squared weights, shrinking coefficients toward zero but rarely eliminating them entirely. Choose L1 for feature selection in high-dimensional data with few relevant features; choose L2 when features are correlated or you want stable, non-sparse solutions.

## At a glance

| Dimension | L1 (Lasso) | L2 (Ridge) |
| :--- | :--- | :--- |
| **Penalty Term** | `lambda * sum(abs(w_i))` | `lambda * sum(w_i^2)` |
| **Sparsity** | Yes; sets weights to 0 | No; shrinks weights only |
| **Geometric Constraint** | Diamond (L1 ball) | Circle (L2 ball) |
| **Correlated Features** | Selects one arbitrarily | Splits weight among all |
| **Differentiability** | Non-differentiable at 0 | Smooth everywhere |
| **Optimization** | Subgradient methods | Closed-form solution (linear) |
| **Typical Use Case** | Feature selection, high-dim | Multicollinearity, stable prediction |

## L1 Regularization (Lasso)

L1 regularization, also known as Lasso (Least Absolute Shrinkage and Selection Operator), penalizes the model based on the absolute value of the weights. The objective function becomes:

```python
loss = data_loss + lambda * sum(abs(w_i) for w_i in weights)
```

The key property of L1 is its non-differentiability at zero. This creates a "corner" in the optimization landscape. When the contour lines of the data loss intersect the L1 constraint region (a diamond shape in 2D), the intersection point is more likely to occur at an axis, where one or more weights are exactly zero. This results in a sparse model, effectively performing feature selection.

**Strengths:**
*   **Interpretability:** Fewer non-zero weights mean simpler models.
*   **Dimensionality Reduction:** Automatically discards irrelevant features.
*   **Computational Efficiency:** Sparse models can be faster to predict if implemented correctly.

**Weaknesses:**
*   **Arbitrary Selection:** With highly correlated features, Lasso tends to pick one feature and ignore the others, which can be unstable.
*   **Non-Smooth Optimization:** Requires subgradient descent or coordinate descent, which can be slower than closed-form solutions for linear models.
*   **Bias:** The penalty is constant regardless of the weight magnitude, which can bias large weights more than small ones relative to their contribution.

## L2 Regularization (Ridge)

L2 regularization, or Ridge regression, penalizes the model based on the squared magnitude of the weights. The objective function is:

```python
loss = data_loss + lambda * sum(w_i**2 for w_i in weights)
```

The L2 penalty is smooth and differentiable everywhere. Geometrically, the constraint region is a circle (or hypersphere). The intersection of the loss contours and this circular region rarely occurs exactly at an axis, meaning weights are shrunk toward zero but rarely reach it. This produces a dense model where all features contribute, albeit with reduced influence.

**Strengths:**
*   **Stability:** Handles multicollinearity well by distributing weight among correlated features.
*   **Closed-Form Solution:** For linear regression, the solution can be derived analytically: `w = (X^T X + lambda * I)^-1 X^T y`.
*   **Smooth Optimization:** Gradient-based methods converge reliably.

**Weaknesses:**
*   **No Feature Selection:** All features remain in the model, which can be problematic if many are irrelevant.
*   **Shrinkage Bias:** Strong L2 penalties can shrink important weights too much, increasing bias.
*   **Computational Cost:** Inverting large matrices for the closed-form solution is expensive for high-dimensional data.

## When to choose which

**Choose L1 (Lasso) when:**
*   You suspect only a small subset of features is relevant.
*   Interpretability is critical, and you need to identify key drivers.
*   The dataset is high-dimensional (e.g., genomics, text data with bag-of-words).

**Choose L2 (Ridge) when:**
*   Features are highly correlated (multicollinearity).
*   You want to keep all features but reduce their impact.
*   You need a stable, reproducible model where small data changes shouldn't drastically alter coefficients.

**Choose Elastic Net when:**
*   You have correlated features but also want feature selection.
*   Elastic Net combines L1 and L2 penalties: `loss = data_loss + alpha * lambda * sum(abs(w_i)) + (1 - alpha) * lambda * sum(w_i^2)`.
*   It groups correlated features, selecting them together or not at all.

**In Neural Networks:**
*   L2 regularization is commonly called **weight decay**. It is standard practice in deep learning to prevent overfitting.
*   L1 is less common in deep networks because sparsity is harder to maintain during backpropagation and can lead to unstable training.
*   Dropout is often preferred over L1 for inducing sparsity in activations.

## How to answer this in an interview

> "L1 and L2 regularization both add a penalty term to the loss function to control model complexity, but they differ in how they penalize weights. L1 uses the absolute value, which is non-differentiable at zero, leading to sparse solutions where some weights become exactly zero. This makes Lasso ideal for feature selection when you have many irrelevant features. L2 uses the squared value, which is smooth, shrinking weights toward zero but not eliminating them. This is better for handling correlated features, as it distributes weight among them rather than picking one arbitrarily. In practice, I use L2 (weight decay) for neural networks because it stabilizes training, and L1 for linear models when I need to identify key features. If I have correlated features but still want sparsity, I’d use Elastic Net, which combines both penalties."

## Frequently asked questions

### Why does L1 produce sparse solutions?
The L1 penalty creates a constraint region with corners along the axes. The minimum of the loss function is more likely to occur at these corners, where one or more weights are zero. In contrast, the L2 constraint region is circular, so the minimum rarely lands exactly on an axis.

### Can L2 regularization ever set a weight to zero?
In theory, no, because the penalty `w^2` is zero only when `w` is zero, but the gradient `2w` is also zero at that point. In practice, due to floating-point precision, weights may become extremely small but not exactly zero. L1, however, has a non-zero gradient at zero, which pushes weights to exactly zero.

### How does L1 handle correlated features?
Lasso tends to select one feature from a group of correlated features and set the others to zero. This selection is arbitrary and can be unstable, meaning small changes in the data might lead to a different feature being selected. Ridge regression, in contrast, splits the weight among all correlated features.

### What is the difference between L2 regularization and weight decay?
In linear models, L2 regularization and weight decay are mathematically equivalent. In neural networks, weight decay specifically refers to subtracting a fraction of the weight from the gradient during updates. While similar, they are not always identical in deep learning contexts, especially with adaptive optimizers like Adam.

### Should I use L1 or L2 for deep learning?
L2 regularization (weight decay) is standard for deep learning because it stabilizes training and prevents overfitting without the instability associated with L1. L1 is rarely used in deep networks because maintaining sparsity is difficult and can lead to vanishing gradients or unstable convergence.

### How do I choose the regularization strength (lambda)?
Use cross-validation to select the optimal lambda. Start with a range of values (e.g., log-spaced from 1e-5 to 1e1) and pick the one that minimizes validation loss. A too-small lambda fails to regularize, while a too-large lambda over-regularizes, leading to high bias.
