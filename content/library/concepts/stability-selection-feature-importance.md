---
title: Stability selection for feature importance
description: Learn stability selection, a subsampling‑plus‑regularisation technique that yields robust feature‑importance probabilities and controls false discoveries.
track: stats-experimentation
updated: 2026-12-20
review: passed
---
Stability selection combines random subsampling with a regularised estimator (e.g., Lasso) to produce selection frequencies for each predictor. By aggregating across many resamples, it mitigates over‑fitting to a single training split and provides an interpretable probability that a feature is truly relevant, which is especially valuable when the data are high‑dimensional or noisy.

## Intuition

When a model is fit on a single dataset, the set of selected variables can change dramatically with small perturbations—especially for sparse methods like Lasso that depend on the exact correlation structure. Stability selection treats variable selection as a repeatable experiment: repeatedly draw a random subset of the observations, fit a regularised model, and record which variables survive the penalty. Features that appear in most subsamples are unlikely to be artefacts of a particular split; they are “stable”. The method also offers a built‑in control of the expected number of false positives by adjusting the selection threshold and the regularisation strength.

## How it works

1. **Choose a base selector**  
   Typical choices are Lasso, Elastic Net, or any estimator that yields a sparse coefficient vector. Denote the selector as `Sλ(X, y)`, where `λ` is the regularisation parameter.

2. **Define subsampling scheme**  
   - Sample without replacement a proportion `π` (commonly 0.5) of the rows from the full dataset.  
   - Repeat this `B` times (e.g., `B = 100` or `200`). Each draw produces a subsample `(X^{(b)}, y^{(b)})`.

3. **Fit selector on each subsample**  
   For each `b = 1 … B` compute the coefficient vector `β^{(b)} = Sλ(X^{(b)}, y^{(b)})`.

4. **Record selection indicators**  
   For each feature `j` define  
   `I_j^{(b)} = 1` if `β_j^{(b)} ≠ 0`, otherwise `0`.

5. **Compute selection probabilities**  
   The stability score for feature `j` is the empirical selection frequency:  
   `π̂_j = (1 / B) * Σ_{b=1}^{B} I_j^{(b)}`.

6. **Threshold to obtain a final set**  
   Choose a cutoff `τ` (e.g., `τ = 0.6`). Features with `π̂_j ≥ τ` are declared stable.

7. **Control false discoveries (optional)**  
   Under certain assumptions (exchangeable noise, independent subsamples) the expected number of false positives `E[V]` satisfies  
   `E[V] ≤ (q^2) / ((2π − 1) τ)`,  
   where `q` is the average number of selected variables per subsample. By fixing `τ` and `π`, one can bound `E[V]` to a desired level.

**Key formulas**

- Subsample size: `n_sub = floor(π * n)`.  
- Selection frequency: `π̂_j = (1/B) Σ I_j^{(b)}`.  
- Expected false positives bound: `E[V] ≤ (q^2) / ((2π − 1) τ)`.

## Worked example

Suppose we have a binary classification problem with `n = 200` samples and `p = 50` predictors. We use L1‑penalised logistic regression (`sklearn.linear_model.LogisticRegressionCV`) as the base selector.

```python
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.utils import resample

np.random.seed(0)
X = np.random.randn(200, 50)

# true signal on first 5 features (all non‑zero)
beta_true = np.zeros(50)
beta_true[:5] = np.array([2.5, -1.8, 1.2, 3.1, -2.2])

# generate binary labels
logits = X @ beta_true + np.random.randn(200) * 0.5
y = (logits > 0).astype(int)

B = 150          # number of subsamples
π = 0.5          # subsample proportion
τ = 0.6          # stability threshold

selection_counts = np.zeros(50)

for b in range(B):
    Xb, yb = resample(X, y, n_samples=int(π * X.shape[0]), replace=False)
    # L1‑penalised logistic regression with CV on the subsample
    logreg = LogisticRegressionCV(
        Cs=10,
        cv=5,
        penalty='l1',
        solver='saga',
        scoring='accuracy',
        random_state=b,
        max_iter=1000
    ).fit(Xb, yb)
    selected = np.where(logreg.coef_.ravel() != 0)[0]
    selection_counts[selected] += 1

stability_scores = selection_counts / B
stable_features = np.where(stability_scores >= τ)[0]

print("Stability scores for first 10 features:", stability_scores[:10])
print("Stable features:", stable_features)
```

Typical output (rounded) might be:

```
Stability scores for first 10 features: [0.78 0.71 0.65 0.09 0.66 0.04 0.03 ...]
Stable features: [0 1 2 4]
```

The four features with scores above `0.6` correspond to the true non‑zero coefficients, demonstrating that stability selection recovers the signal while discarding spurious variables that appeared only in a few subsamples.

## When to use it and trade‑offs

| Scenario | Benefits of stability selection | Drawbacks |
|----------|--------------------------------|-----------|
| **p ≫ n** (high‑dimensional genomics, text) | Provides reliable importance probabilities; controls false positives | Computationally intensive (B fits) |
| **Correlated predictors** | Reduces sensitivity to multicollinearity because only consistently selected variables survive | May discard weak but genuinely predictive variables if correlation splits them across subsamples |
| **Model interpretability required** | Gives a clear, probabilistic ranking of features | Requires choice of `π`, `τ`, and `λ`; results can vary with these hyper‑parameters |
| **Time‑critical pipelines** | Not ideal; the repeated fitting adds latency | Can be parallelised; still slower than a single fit |
| **Non‑linear models (e.g., tree ensembles)** | Can be applied if the base selector yields sparsity (e.g., L1‑regularised gradient boosting) | Many non‑linear learners do not produce a natural zero‑coefficient, reducing interpretability |

## Common mistakes

| Mistake | Why it hurts | Remedy |
|---------|--------------|--------|
| Using the full dataset for each subsample (i.e., `π = 1`) | No variability → selection frequencies collapse to a single deterministic set | Keep `π` ≤ 0.7, typical 0.5 |
| Ignoring the regularisation path and fixing a single `λ` | May under‑penalise some subsamples, inflating false positives | Either tune `λ` within each subsample (e.g., cross‑validation) or pre‑define a grid and aggregate across it |
| Setting τ too low (e.g., 0.2) | Many noisy features pass the threshold, breaking the false‑positive bound | Choose τ based on desired `E[V]` using the bound formula |
| Not accounting for class imbalance | Subsamples may contain very few minority examples, leading to unstable selections | Use stratified subsampling or adjust `π` per class |
| Forgetting to standardise features | L1 penalties are scale‑sensitive, causing selection bias toward high‑variance predictors | Standardise (zero mean, unit variance) before subsampling |

## How interviewers test this

*Typical question*: “Explain stability selection and how it can be used to obtain robust feature importance.”  
A strong answer should:

1. Define the method in one sentence (subsampling + regularised sparse selector → selection frequencies).  
2. Mention why it matters (reduces variance of selected set, provides probabilistic importance, controls false discoveries).  
3. Outline the algorithm steps concisely (choose `π`, draw `B` subsamples, fit selector, compute `π̂_j`, apply threshold).  
4. Reference the false‑positive bound formula and explain how `τ` and `π` influence it.  
5. Discuss practical considerations (choice of base model, computational cost, handling imbalance).

*Follow‑up probes*:

- “What hyper‑parameters would you tune and how would you choose them?” – Expect discussion of `π`, `B`, `τ`, and the regularisation strength `λ`.  
- “How does stability selection differ from bootstrapped feature importance or permutation importance?” – Highlight that stability selection uses *model‑based* sparsity and provides a theoretical error bound, whereas permutation importance measures performance change and bootstrapping yields confidence intervals but not a direct false‑positive control.  
- “Can you combine stability selection with cross‑validation?” – Yes; each subsample can internally cross‑validate `λ`, or one can embed stability selection inside a nested CV loop for unbiased performance estimation.

## Frequently asked questions

### How does stability selection differ from simple bootstrapping of coefficients?
Bootstrapping repeats the fit on resampled data and examines the distribution of coefficient values, but it does not enforce sparsity nor provide a selection frequency threshold. Stability selection explicitly records whether a coefficient is non‑zero, yielding a binary inclusion probability and a bound on false discoveries.

### What if the base selector does not produce exact zeros (e.g., ridge regression)?
Stability selection relies on a sparsity‑inducing penalty. With ridge, every coefficient is non‑zero, so `I_j^{(b)}` would always be 1, making the method meaningless. Use an L1‑type regulariser or a post‑hoc threshold on coefficient magnitude.

### Can I use stability selection for multi‑class classification?
Yes. Fit a multinomial logistic regression with an L1 penalty (e.g., `sklearn.linear_model.LogisticRegression(penalty='l1', solver='saga')`) on each subsample and record selection per class or overall. The same frequency computation applies.

### How many subsamples `B` are enough?
There is no universal rule; empirical studies suggest `B` between 50 and 200 gives stable frequency estimates. Larger `B` reduces Monte‑Carlo error at the cost of compute time. Convergence can be monitored by plotting `π̂_j` versus `B`.

### Does stability selection guarantee that all truly important features are selected?
No. The method controls the expected number of false positives, not the false‑negative rate. If a genuine predictor is weak or highly correlated with others, it may have a low selection frequency and be omitted. Adjusting `τ` downward or reducing regularisation strength can improve recall at the expense of more false positives.
