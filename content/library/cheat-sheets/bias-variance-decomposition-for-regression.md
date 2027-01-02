---
title: Bias‑variance decomposition for regression
description: Derive the bias‑variance‑noise decomposition for regression, see a linear‑model example, and learn Python code to estimate bias, variance and irreducible error.
track: ml-fundamentals
updated: 2027-01-02
review: passed
---
The sheet derives the classic bias‑variance‑noise split, works through a simple ordinary‑least‑squares (OLS) regression, and shows how to compute each term from repeated train‑test splits.

## Derivation of the bias‑variance‑noise split  

*Goal*: Decompose the expected squared error of a predictor `f_hat` at a fixed input `x`.

`MSE(x) = E_{D,ε}[(y - f_hat(x))^2]`

where `y = f(x) + ε`, `ε ~ N(0, σ^2)` is irreducible noise, and the expectation is over training data `D` and `ε`.

Steps:

1. Expand the square  

   `(y - f_hat)^2 = (f(x) + ε - f_hat)^2 = (f(x) - f_hat)^2 + 2 ε (f(x) - f_hat) + ε^2`

2. Take expectation over `ε` (zero‑mean, independent of `f_hat`)  

   `E_ε[(y - f_hat)^2] = (f(x) - f_hat)^2 + σ^2`

3. Take expectation over training sets `D`  

   `E_D[(f(x) - f_hat)^2] = (E_D[f_hat] - f(x))^2   +   E_D[(f_hat - E_D[f_hat])^2]`

Resulting decomposition  

`MSE(x) = Bias^2(x) + Variance(x) + σ^2`

*Rule of thumb*: High‑capacity models → low bias, high variance; strong regularisation → opposite.

## Linear regression example  

Consider a 1‑D dataset `x_i ~ Uniform[-1,1]` with true relationship `y_i = 2*x_i + 1 + ε_i`. Fit OLS on a random sample of size `n`.

| Quantity | Formula | Interpretation |
|----------|---------|----------------|
| Expected predictor | `E[β̂] = β` | OLS is unbiased → **Bias** = 0 |
| Variance of slope | `Var(β̂) = σ^2 / Σ (x_i - x̄)^2` | Decreases with `n` and spread of `x` |
| Prediction variance at `x` | `Var(f̂(x)) = σ^2 * ( 1/n + (x - x̄)^2 / Σ (x_i - x̄)^2 )` | Grows with distance from the training mean; includes a constant term from estimating the intercept |

Thus for this simple model  

`Bias^2(x) = 0`  
`Variance(x) = σ^2 * ( 1/n + (x - x̄)^2 / Σ (x_i - x̄)^2 )`  
`σ^2 = noise variance`.

*Use this when*: you need a closed‑form illustration of how data geometry influences variance.

## Estimating the three terms from data  

Repeated‑split (Monte‑Carlo) procedure:

1. Choose a fixed test point `x*` (or a grid).  
2. For `R` repetitions:  
   * Sample a training set `D^{(r)}`.  
   * Fit model → `f̂^{(r)}`.  
   * Record prediction `ŷ^{(r)} = f̂^{(r)}(x*)`.  
3. Compute  

   * `bias2 = (np.mean(preds) - true_mean)**2`  
   * `variance = np.mean((preds - np.mean(preds))**2)`  
   * `noise = σ**2` (or estimate with `np.var(y_test)`)

### Minimal Python snippet

```python
import numpy as np
from sklearn.linear_model import LinearRegression

def estimate_bv_noise(n=30, R=500, sigma=0.5, x_star=0.7):
    preds = []
    true_mean = 2 * x_star + 1          # f(x*) without noise
    for _ in range(R):
        X = np.random.uniform(-1, 1, size=(n, 1))
        eps = np.random.normal(0, sigma, size=n)
        y = 2 * X.ravel() + 1 + eps
        model = LinearRegression().fit(X, y)
        preds.append(model.predict([[x_star]])[0])
    preds = np.array(preds)
    bias2 = (preds.mean() - true_mean) ** 2
    variance = ((preds - preds.mean()) ** 2).mean()
    noise = sigma ** 2
    return bias2, variance, noise

bias2, var, noise = estimate_bv_noise()
print(f"Bias^2={bias2:.4f}, Variance={var:.4f}, Noise={noise:.4f}")
```

*Rule of thumb*: Use at least `R=200` for stable estimates; increase when variance dominates.

## Practical guidelines  

| Situation | Recommended action |
|-----------|--------------------|
| Model shows **high training error & high test error** | Increase capacity (reduce bias). |
| Training error low, test error high | Add regularisation or more data (reduce variance). |
| Irreducible error dominates (noise ≈ MSE) | Stop model‑tuning; focus on data quality. |
| Want a low‑bias, low‑variance trade‑off quickly | Use bagging (see [Ensemble methods](/library/concepts/ensemble-methods-bagging-vs-boosting/)). |
| Need analytical insight | Choose linear or kernel ridge models where variance has closed form. |

*Use X when …*  
- **L2 regularisation** – you need to shrink variance without introducing sparsity.  
- **Bagging** – you have a high‑variance learner (e.g., decision trees).  
- **Cross‑validation** – you must estimate MSE reliably before decomposing bias/variance (see [Cross‑validation strategies](/library/concepts/cross-validation-strategies/)).

## Quick self-test
- **Q1**: What three components sum to the expected squared error?  
  *A*: Bias², variance, and irreducible noise (σ²).  
- **Q2**: In OLS with correctly specified linear model, bias is …  
  *A*: Zero (the estimator is unbiased).  
- **Q3**: How does prediction variance scale with distance from the training mean?  
  *A*: It follows `σ² * (1/n + (x - x̄)² / Σ (x_i - x̄)²)`, i.e., a constant term plus a term proportional to `(x - x̄)²`.  
- **Q4**: Which technique reduces variance without changing bias?  
  *A*: Bagging or increasing training set size.  
- **Q5**: When estimating bias‑variance by Monte‑Carlo, why keep the test point fixed?  
  *A*: To isolate variability due to training data only.

## Frequently asked questions

### How does regularisation affect the bias‑variance trade‑off?  
L2 (ridge) adds a penalty `λ||w||_2^2` that shrinks coefficients, increasing bias but typically lowering variance because the model becomes less sensitive to fluctuations in the training set. L1 (lasso) also adds bias but can set coefficients to zero, trading variance for sparsity. See [L1 vs L2 regularization](/library/compare/l1-vs-l2-regularization/).

### Can bias‑variance be negative?  
No. Bias² and variance are defined as expectations of squared quantities, so they are non‑negative. A negative estimate usually indicates sampling error or an implementation bug.

### Does the decomposition hold for classification?  
The classic bias‑variance‑noise split is exact for squared‑error loss. For classification, analogous decompositions exist (e.g., 0‑1 loss) but they involve additional terms and are not as clean. Refer to the [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/) page for details.

### Why is the noise term sometimes called “irreducible error”?  
Noise `σ^2` originates from randomness in the target that no model can capture (measurement error, stochastic processes). Even a perfect predictor of `f(x)` would still incur this error, so it cannot be reduced by algorithmic changes.
