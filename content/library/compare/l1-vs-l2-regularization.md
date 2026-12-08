---
title: L1 vs L2 regularization
description: Compare Lasso (L1) and Ridge (L2) regularization—penalty shape, sparsity, geometry, handling correlated features, elastic‑net hybrid, and weight decay in...
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Lasso and ridge are the two most common linear‑model regularisers. L1 (Lasso) adds the absolute value of the coefficients, encouraging exact zeros and thus feature selection. L2 (Ridge) adds the squared magnitude, shrinking coefficients uniformly and preserving all features. Lasso shines when you need a sparse model; ridge wins when many correlated predictors carry signal and you prefer stability.

## At a glance  

| Dimension | L1 (Lasso) | L2 (Ridge) |
|-----------|------------|------------|
| Penalty term | `λ * Σ|w_i|` | `λ * Σ w_i²` |
| Geometry of constraint | Diamond (ℓ₁ ball) | Circle (ℓ₂ ball) |
| Solution sparsity | Often exact zeros → feature selection | Typically dense (no exact zeros) |
| Effect on correlated features | Tends to pick one, discard others | Shrinks all together, shares load |
| Bias‑variance trade‑off | Higher bias, can reduce variance dramatically when true model is sparse | Lower bias, moderate variance reduction |
| Optimization | Can be solved by coordinate descent; sub‑gradient needed | Closed‑form for OLS, gradient‑based for general loss |
| Typical use case | High‑dimensional data, interpretability, when many features are irrelevant | Low‑dimensional or highly collinear data, when all features are believed useful |

## What each regulariser does  

### L1 regularisation (Lasso)  
Lasso adds `λ * Σ|w_i|` to the loss. The absolute value creates a kink at zero, so the optimisation surface has corners that align with axes. When the optimum lies on a corner, one or more coefficients become exactly zero. This yields an **intrinsic feature selector**.  

**Strengths**  
* Produces sparse models, useful for interpretability and storage.  
* Helpful when the true underlying signal is believed to involve only a subset of predictors.  
* Works well with high‑dimensional data (`p >> n`).  

**Weaknesses**  
* The solution can be unstable when predictors are highly correlated; small changes in data may flip which variable is selected.  
* Bias can be large because the penalty pulls even large coefficients toward zero.  
* No closed‑form solution for general loss; requires iterative algorithms (coordinate descent, proximal gradient).  

### L2 regularisation (Ridge)  
Ridge adds `λ * Σ w_i²`. The squared term is smooth and differentiable everywhere, leading to a circular ℓ₂ constraint. The optimum never lands on an axis, so coefficients are only **shrunk**, never eliminated.  

**Strengths**  
* Reduces variance without introducing sparsity, preserving information from all correlated predictors.  
* Closed‑form solution for linear regression: `ŵ = (XᵀX + λI)⁻¹ Xᵀy`.  
* Numerically stable; works well when `p` is comparable to `n` and multicollinearity is present.  

**Weaknesses**  
* Does not perform automatic feature selection; model size remains the same.  
* May retain noisy features that contribute little predictive power.  

### Elastic Net – the middle ground  
Elastic net combines both penalties: `λ₁ Σ|w_i| + λ₂ Σ w_i²`. It inherits sparsity from L1 while retaining ridge’s handling of correlated groups. When `λ₁` is small, the model behaves like ridge; when `λ₂` is small, it behaves like lasso. Elastic net is often the default when you are unsure about the correlation structure.  

### Weight decay in neural networks  
In deep learning, “weight decay” is the term used for L2 regularisation applied to network parameters. The loss becomes `L + λ Σ w_i²`. It discourages large weights, improving generalisation without forcing any weight to zero. Because optimisation is stochastic (SGD/Adam), the effect is a smooth shrinkage rather than a hard sparsity constraint. L1 can also be used as a regulariser for sparsity in neural nets, but it is less common due to optimisation difficulty and the fact that modern architectures rarely need exact zero weights.  

## When to choose which  

| Scenario | Recommended regulariser | Rationale |
|----------|------------------------|-----------|
| **Very high‑dimensional text or genomics data (`p >> n`)** | L1 (or Elastic Net) | Sparsity reduces over‑fitting and yields interpretable selected features. |
| **Many strongly correlated predictors (e.g., sensor arrays)** | L2 or Elastic Net with larger `λ₂` | Ridge shares weight across the group; elastic net prevents one variable from dominating. |
| **Need an interpretable model for regulatory reporting** | L1 | Exact zeros give a clear list of “used” variables. |
| **Training a deep net where all parameters are expected to contribute** | Weight decay (L2) | Keeps all weights small, stabilises training, no need for sparsity. |
| **Mixed situation: some groups of correlated features, some irrelevant ones** | Elastic Net | Balances selection and grouping; tune `α = λ₁/(λ₁+λ₂)` via cross‑validation. |
| **Linear regression with modest `p` and low multicollinearity** | Either, but L2 is simpler | Closed‑form ridge solution; L1 adds unnecessary sparsity. |

In practice, you would run a grid search over `λ` (and `α` for elastic net) using cross‑validation, monitoring validation error and, if relevant, model size. The [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/) provides the theoretical backdrop for why increasing `λ` reduces variance at the cost of bias.

## How to answer this in an interview  

> “L1 (Lasso) and L2 (Ridge) regularisation differ in the shape of their penalty: L1 uses the absolute value, creating a diamond‑shaped constraint that forces many coefficients to zero, so it performs feature selection. L2 uses the squared norm, giving a circular constraint that shrinks all coefficients uniformly without eliminating any. Lasso is preferred when you have many irrelevant features and need a sparse, interpretable model; ridge is better when predictors are highly correlated or you want a stable solution that keeps all variables. Elastic net blends the two, and in deep learning the term weight decay refers to L2 regularisation applied to network weights.”  

## Frequently asked questions  

### How does the geometry of the constraint affect sparsity?  
The ℓ₁ ball has corners aligned with the axes; the optimisation optimum often lands on a corner, setting the corresponding coefficient to zero. The ℓ₂ ball is smooth, so the optimum never lies on an axis, resulting in only shrinkage.

### Why does ridge handle correlated features better than lasso?  
Ridge’s penalty treats all coefficients equally, so when two features are collinear it distributes the weight between them. Lasso tends to select one and zero out the other, which can be unstable if the correlation structure changes.

### Can L1 regularisation be used with logistic regression?  
Yes. The same penalty term `λ Σ|w_i|` is added to the logistic loss, and optimisation is performed with algorithms such as coordinate descent or proximal gradient methods.

### When should I prefer elastic net over pure L1 or L2?  
When you suspect groups of correlated variables contain signal but also want to discard irrelevant features. Elastic net’s mixing parameter lets you tune the balance between sparsity and grouping.

### Does weight decay guarantee sparsity in neural networks?  
No. Weight decay is an L2 penalty; it only shrinks weights toward zero but never forces exact zeros. Sparsity in deep nets usually requires explicit L1 penalties, pruning, or structured sparsity techniques.
