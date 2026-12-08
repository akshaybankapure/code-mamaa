---
title: Regularisation: L1 vs L2 vs Elastic Net
description: Understand the mathematical differences between L1, L2 and Elastic Net regularisation, their impact on feature selection and interview expectations
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Regularisation is a technique that adds a penalty term to a model’s loss function to discourage large coefficient values and reduce over‑fitting. L1, L2 and Elastic Net are the most common forms, each imposing a different geometry on the coefficient space.  

## Explanation  
L1 regularisation adds the sum of absolute values of the coefficients to the loss:  
`loss = original_loss + λ * Σ|w_i|`.  
Because the L1 penalty is non‑differentiable at zero, optimisation favours sparse solutions where many `w_i` become exactly zero. This makes L1 useful for automatic feature selection.  

L2 regularisation adds the sum of squared coefficients:  
`loss = original_loss + λ * Σw_i^2`.  
The penalty is smooth and encourages small but non‑zero weights, shrinking coefficients towards zero without eliminating them. L2 is preferred when many correlated features contribute jointly to the prediction.  

Elastic Net combines both penalties:  
`loss = original_loss + λ1 * Σ|w_i| + λ2 * Σw_i^2`.  
The mixing parameter `α = λ1 / (λ1 + λ2)` controls the balance; `α=1` gives pure L1, `α=0` gives pure L2. Elastic Net mitigates the instability of L1 on highly correlated features while retaining sparsity.  

## Example  
Suppose a linear regression with two correlated features `x1` and `x2`.  
```python
import numpy as np
from sklearn.linear_model import Lasso, Ridge, ElasticNet

X = np.array([[1, 1.1], [2, 2.1], [3, 3.0], [4, 4.2]])
y = np.array([2, 4, 6, 8])

lasso = Lasso(alpha=0.1).fit(X, y)
ridge = Ridge(alpha=0.1).fit(X, y)
enet  = ElasticNet(alpha=0.1, l1_ratio=0.7).fit(X, y)

print(lasso.coef_, ridge.coef_, enet.coef_)
```
With `α=0.7`, Elastic Net keeps both coefficients non‑zero but smaller than Ridge, while Lasso may set one coefficient to zero due to the correlation.  

## Why it matters in interviews  
Interviewers often ask to explain the geometric intuition behind L1 vs L2, how Elastic Net balances bias and variance, and to discuss scenarios where one regulariser is preferable. They may request a quick derivation of the penalty terms or a comparison of computational cost. Demonstrating an understanding of sparsity, feature selection and the impact on model interpretability signals strong ML fundamentals.  

## Related terms  
- **Bias‑variance trade‑off** – the balance between model complexity and generalisation error.  
- **Feature engineering fundamentals** – techniques to create informative predictors before regularisation.  
- **Gradient descent variants and convergence** – optimisation algorithms that handle non‑smooth L1 penalties.  
- **Regularisation techniques beyond L1/L2** – e.g., dropout, early stopping.  
- **Ensemble methods: bagging vs boosting** – ways to reduce variance without explicit regularisation.  
- **Hyperparameter optimisation techniques** – strategies to tune λ and α.  

### Frequently asked questions  
#### What happens to the solution path as λ increases?  
Both L1 and L2 shrink coefficients towards zero; for L1 the path is piecewise linear and many coefficients become exactly zero at higher λ, whereas L2 coefficients asymptotically approach zero but never reach it.  

#### How does Elastic Net handle multicollinearity?  
By combining L1’s sparsity and L2’s grouping effect, Elastic Net tends to keep correlated features together rather than arbitrarily dropping one, unlike pure L1.  

#### Can I use L1 regularisation on a non‑linear model?  
Yes, by applying L1 to the weights of a linearised representation (e.g., kernel ridge regression) or to the parameters of a neural network, though optimisation may require specialised solvers such as coordinate descent.
