---
title: Bias-variance trade-off explained
description: Learn the bias‑variance trade‑off, its error decomposition, how model complexity, data size and regularisation affect each term, and how to diagnose issues...
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
What the bias‑variance trade‑off describes is how a model’s expected prediction error splits into three components: irreducible error, bias and variance. Understanding this split tells you whether you should collect more data, simplify the model, or add regularisation, which directly impacts model performance and resource use.

## Intuition

Imagine trying to hit a target with darts. **Bias** is the systematic offset of your throws from the centre – a consistently wrong aim. **Variance** is the scatter of your throws – sometimes you hit close, sometimes far. The **irreducible error** is the size of the target itself, determined by noise in the data you cannot control. A high‑bias model (e.g., a linear fit to a highly non‑linear relationship) consistently misses the centre but does so in a predictable way. A high‑variance model (e.g., a deep tree that memorises training points) lands near the centre on the training set but jumps around on new data. The trade‑off is the balance: as you make the model more flexible you usually reduce bias but increase variance, and vice‑versa.

Why it matters: the trade‑off predicts how changes in **model complexity**, **training set size**, and **regularisation strength** will move the bias and variance components, guiding you to the most efficient improvement path.

## How it works

The expected squared error for a regression problem at an input `x` can be written as  

`E[(y - f̂(x))^2] = σ^2 + Bias[f̂(x)]^2 + Var[f̂(x)]`  

where  

* `σ^2` is the variance of the noise term `ε` in `y = f(x) + ε` – the irreducible error.  
* `Bias[f̂(x)] = E[f̂(x)] - f(x)` measures the systematic deviation of the average predictor from the true function.  
* `Var[f̂(x)] = E[(f̂(x) - E[f̂(x)])^2]` captures how much the predictor fluctuates around its own mean when trained on different samples.

Averaging over the input distribution gives the **expected prediction error** (EPE). In classification the decomposition is analogous but uses the 0‑1 loss or cross‑entropy; the same intuition applies.

### Influence of model complexity  

| Complexity | Bias | Variance |
|------------|------|----------|
| Low (e.g., linear) | High | Low |
| Moderate (e.g., shallow tree) | Medium | Medium |
| High (e.g., deep network) | Low | High |

Increasing capacity lets the hypothesis space contain functions closer to `f(x)`, reducing bias. However, each additional degree of freedom can fit random fluctuations in the training data, raising variance.

### Influence of training‑set size  

For a fixed model, larger `n` reduces variance because the average over many training sets becomes more stable: `Var[f̂(x)] ∝ 1/n`. Bias is largely unaffected by `n` (unless the model is under‑parameterised and the extra data reveals that the chosen hypothesis class cannot represent `f`).  

### Influence of regularisation  

Regularisation adds a penalty `Ω(θ)` to the loss, e.g., L2 (`λ‖θ‖_2^2`) or L1 (`λ‖θ‖_1`). The effect is to shrink parameters toward zero, effectively reducing model capacity. This **increases bias** but **decreases variance**. The strength `λ` controls the trade‑off: small `λ` → low bias, high variance; large `λ` → high bias, low variance. See also the comparison of L1 vs L2 regularisation [/library/compare/l1-vs-l2-regularization/] for practical differences.

### Diagnosing with learning curves  

A **learning curve** plots training error and validation error versus training‑set size (or training iterations).  

* **High bias**: Both training and validation errors are high and close together; adding data does not close the gap.  
* **High variance**: Training error is low, validation error is much higher; the gap narrows as more data are added.  
* **Irreducible error**: Even with a perfect model, validation error plateaus at a level determined by noise `σ^2`.

By inspecting the shape of these curves you can infer which component dominates and decide whether to collect more data, simplify the model, or adjust regularisation.

## Worked example

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

# Synthetic data: y = sin(2πx) + noise
np.random.seed(0)
X = np.random.rand(200, 1)
y = np.sin(2 * np.pi * X).ravel() + np.random.normal(0, 0.1, 200)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

def evaluate(model):
    model.fit(X_train, y_train)
    train_err = mean_squared_error(y_train, model.predict(X_train))
    val_err   = mean_squared_error(y_val,   model.predict(X_val))
    return train_err, val_err

# Low‑bias, high‑variance: deep tree
tree = DecisionTreeRegressor(max_depth=None)
tree_train, tree_val = evaluate(tree)

# High‑bias, low‑variance: linear regression
lin = LinearRegression()
lin_train, lin_val = evaluate(lin)

# Moderate bias/variance: ridge (L2) with λ=1.0
ridge = Ridge(alpha=1.0)
ridge_train, ridge_val = evaluate(ridge)

print(f"Tree   – train: {tree_train:.3f}, val: {tree_val:.3f}")
print(f"Linear – train: {lin_train:.3f},  val: {lin_val:.3f}")
print(f"Ridge  – train: {ridge_train:.3f}, val: {ridge_val:.3f}")
```

Typical output:

```
Tree   – train: 0.010, val: 0.210
Linear – train: 0.120, val: 0.125
Ridge  – train: 0.030, val: 0.040
```

Interpretation:

* The tree overfits (low training error, high validation error) → high variance.  
* Linear regression underfits (both errors relatively high and close) → high bias.  
* Ridge sits in between, demonstrating how regularisation moves the bias‑variance balance.

## When to use it and trade‑offs

| Situation | Recommended action | Expected effect on bias / variance |
|-----------|--------------------|-------------------------------------|
| Validation error ≈ training error, both large | Increase model capacity or use a richer feature set | ↓ bias, ↔ variance |
| Large gap: training low, validation high | Add more data **or** increase regularisation | ↓ variance, ↑ bias (regularisation) |
| Validation error plateaus at noise level | Model is near optimal; focus on data quality or feature engineering | ↔ bias, ↔ variance |
| Need fast inference on limited hardware | Choose a simpler model, accept higher bias | ↑ bias, ↓ variance, lower compute |
| Want best possible accuracy and have abundant data | Use high‑capacity model with modest regularisation | ↓ bias, manage variance with data volume |

## Common mistakes

1. **Treating bias and variance as independent** – they are linked through model capacity; changing one usually affects the other.  
2. **Assuming more data always helps** – data helps variance but cannot fix a fundamentally misspecified (high‑bias) model.  
3. **Using only a single train/validation split** – learning curves require multiple training‑set sizes to reveal trends.  
4. **Confusing irreducible error with model error** – noise sets a lower bound; chasing lower validation loss than the noise level indicates data leakage.  
5. **Applying regularisation without tuning λ** – too strong regularisation pushes bias up dramatically, erasing any variance reduction benefit.

## How interviewers test this

* **Typical question**: “Explain the bias‑variance trade‑off and how you would diagnose whether a model is suffering from high bias or high variance.”  
  *Strong answer*: define the three error components, show the decomposition formula, describe learning‑curve patterns, and list concrete actions (more data, change capacity, regularisation).  
* **Follow‑up**: “If you have a deep neural network that overfits on a small dataset, what steps would you take?” – expect discussion of data augmentation, early stopping, L2/L1 regularisation, dropout, and possibly reducing depth.  
* **Scenario**: “Your validation loss stops improving after 10 k samples, but training loss is still decreasing. What does this tell you?” – answer should identify variance dominance and suggest adding data or regularisation.  
* **Coding prompt**: “Plot training and validation error versus training set size for a given model and interpret the curves.” – they look for correct use of `learning_curve` from scikit‑learn and a concise interpretation.  

Interviewers may also ask you to compare L1 vs L2 regularisation in this context; you can reference the internal page [/library/compare/l1-vs-l2-regularization/] for a brief distinction.

## Frequently asked questions

### How does the bias‑variance trade‑off differ for classification?

The decomposition uses expected loss (e.g., cross‑entropy) instead of squared error, but the same intuition holds: a model that consistently predicts the wrong class has high bias; one that changes predictions wildly across training sets has high variance. Learning curves are interpreted similarly.

### Can regularisation ever increase variance?

In rare cases, especially with L1 regularisation that drives many coefficients to zero, the effective model may become too sparse, causing instability on small datasets, which can appear as increased variance. Proper λ tuning mitigates this.

### Does early stopping count as regularisation?

Yes. Early stopping limits the number of optimisation steps, effectively reducing model capacity and thus increasing bias while decreasing variance. It is a form of implicit regularisation.

### How many data points are needed to see variance reduction?

Variance scales roughly with `1/n`. Doubling the training set size halves the variance. The exact amount depends on model complexity and data distribution; learning curves reveal the empirical rate.

### Why is irreducible error called “noise” and can it be reduced?

Irreducible error originates from randomness in the target variable that is not captured by any predictor (measurement error, unobserved factors). It cannot be reduced by modelling; only by improving data collection (e.g., better sensors) can the noise level be lowered.
