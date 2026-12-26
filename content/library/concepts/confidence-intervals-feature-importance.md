---
title: Confidence intervals for feature importance rankings
description: Learn how to use bootstrap methods to create confidence intervals for feature‑importance rankings, understand the intuition, implementation steps, pitfalls...
track: stats-experimentation
updated: 2026-12-22
review: passed
---
What are confidence intervals for feature‑importance rankings? They are statistical ranges that express how much uncertainty surrounds the order of features deemed most predictive by a model. Quantifying this uncertainty matters because decisions—feature selection, business insight, or regulatory reporting—should not rely on a single noisy ranking.

## Intuition

Feature importance scores (e.g., mean decrease impurity, permutation loss, SHAP values) are computed from a finite training set. If we could observe the entire data‑generating distribution, the ranking would be fixed. In practice the scores fluctuate with each sample of data, so the observed ranking is only an estimate. Bootstrap resampling mimics drawing many alternative datasets from the same underlying distribution, allowing us to see how often each feature occupies each rank. By aggregating these ranks we obtain a distribution for each feature’s position and can construct a confidence interval (CI) for the rank or for the difference between ranks.

Think of the ranking as a noisy measurement similar to estimating a mean. Just as a 95 % CI for a mean tells us the range where the true mean lies with 95 % probability, a 95 % CI for a rank tells us that, over repeated sampling, the true rank will fall inside that interval 95 % of the time. If two features have overlapping rank CIs, we cannot claim one is definitively more important than the other.

## How it works

1. **Choose an importance metric** – permutation importance, mean decrease impurity, SHAP mean absolute value, etc. The metric must be recomputable on any dataset.

2. **Fit the base model** on the full training data and record the original importance scores `I_orig`.

3. **Bootstrap resampling**  
   * For `b = 1 … B` (typical `B = 1000`):  
     * Sample `n` rows with replacement from the original training set to create bootstrap dataset `D_b`.  
     * Fit the same model architecture on `D_b`.  
     * Compute importance scores `I_b` on the out‑of‑bag (OOB) portion or on a held‑out validation set to avoid optimistic bias.  
     * Rank the features based on `I_b`; store the rank vector `R_b`.

4. **Aggregate ranks**  
   * For each feature `j`, collect its ranks across all bootstraps: `{R_b[j] | b = 1…B}`.  
   * Compute the empirical percentile interval, e.g. the 2.5th and 97.5th percentiles for a 95 % CI:  
     `CI_j = (percentile( ranks_j , 2.5 ), percentile( ranks_j , 97.5 ))`.

5. **Optional: rank‑difference CIs**  
   * To test whether feature `a` outranks feature `b`, compute the bootstrap distribution of `Δ_{ab} = R_b[a] - R_b[b]`.  
   * A CI for `Δ_{ab}` that excludes zero indicates a statistically significant ordering.

6. **Multiple‑comparison correction** (optional) – when evaluating many pairwise rank differences, control the family‑wise error rate using methods such as Bonferroni or Holm. See [Multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/).

Key formulas (plain text):

- Bootstrap sample: `D_b = { (x_i, y_i) }_{i=1..n}` drawn with replacement from original data.
- Rank of feature `j` in bootstrap `b`: `R_b[j] = 1 + sum_{k≠j} I( I_b[k] > I_b[j] )`.
- Percentile CI for rank `j`: `CI_j = ( q_{0.025}(R_{·}[j]), q_{0.975}(R_{·}[j]) )`.

## Worked example

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

# 1. Load a toy dataset
X, y = pd.read_csv('https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv').iloc[:, :4].values, \
       pd.read_csv('https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv').species.map({'setosa':0,'versicolor':1,'virginica':2}).values
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

B = 500          # number of bootstraps
ranks = np.zeros((B, X.shape[1]), dtype=int)

for b in range(B):
    # 2. Bootstrap sample
    idx = np.random.choice(len(X_train), size=len(X_train), replace=True)
    X_boot, y_boot = X_train[idx], y_train[idx]

    # 3. Fit model on bootstrap
    model = RandomForestClassifier(n_estimators=200, random_state=b)
    model.fit(X_boot, y_boot)

    # 4. Permutation importance on validation set
    result = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=b)
    imp = result.importances_mean

    # 5. Store rank (1 = most important)
    ranks[b] = np.argsort(-imp).argsort() + 1   # convert to 1‑based rank

# 6. Compute 95% CI for each feature's rank
ci_lower = np.percentile(ranks, 2.5, axis=0)
ci_upper = np.percentile(ranks, 97.5, axis=0)

for i, (l, u) in enumerate(zip(ci_lower, ci_upper)):
    print(f'Feature {i}: rank CI [{int(l)}, {int(u)}]')
```

Sample output (values will vary):

```
Feature 0: rank CI [1, 2]
Feature 1: rank CI [2, 4]
Feature 2: rank CI [3, 5]
Feature 3: rank CI [4, 5]
```

Interpretation: Feature 0 is almost certainly the top predictor, while Features 2 and 3 could be tied for the last positions. If we wanted to test whether Feature 1 outranks Feature 2, we could compute the bootstrap differences `ranks[:,1] - ranks[:,2]` and check whether its 95 % CI excludes zero.

## When to use it and trade‑offs

| Situation | Benefits | Drawbacks |
|-----------|----------|-----------|
| Small‑to‑moderate datasets (n < 10 000) | Provides empirical uncertainty without strong distributional assumptions; works with any importance metric. | Computationally expensive – requires refitting the model `B` times. |
| Highly correlated features | Rank CIs reveal instability caused by multicollinearity; can guide grouping or dimensionality reduction. | Correlation can inflate variance of ranks, leading to very wide CIs that are hard to interpret. |
| Real‑time or production pipelines | Once CIs are computed offline, they can be stored and consulted without extra cost at inference time. | Not suitable for models that are expensive to train (deep nets) unless you use cheaper surrogates or subsampling. |
| Need for formal hypothesis testing of rank order | Pairwise Δ rank CIs give a clear decision rule; can be combined with multiple‑comparison correction. | Multiple testing inflates Type I error; correction reduces power, especially with many features. |

## Common mistakes

* **Using the same data for fitting and importance calculation** – leads to optimistic importance scores and overly narrow CIs. Always evaluate importance on OOB or a held‑out set.
* **Too few bootstrap replicates** – with `B < 200` the percentile estimates become noisy; confidence limits may jump erratically.
* **Ignoring feature correlation** – bootstrap CIs reflect sampling variability but not the structural ambiguity caused by interchangeable features. Consider stability selection or grouping correlated variables.
* **Reporting only the point‑estimate ranking** – the whole purpose of the method is to convey uncertainty; omitting CIs defeats the goal.
* **Applying parametric CI formulas** (e.g., normal approximation) to rank distributions, which are discrete and often skewed. Use empirical percentiles instead.

## How interviewers test this

* **Typical question**: “Explain how you would quantify uncertainty in a feature‑importance ranking.”  
  *Strong answer*: Define bootstrap resampling, describe fitting on each resample, computing importance, extracting ranks, and building percentile CIs. Mention OOB evaluation and optional pairwise rank‑difference testing with multiple‑comparison correction.
* **Follow‑up**: “What are the computational implications, and how would you mitigate them?” – discuss parallelisation, reducing `B`, using cheaper surrogate models, or subsampling features.
* **Scenario question**: “Your top two features have overlapping rank CIs. What do you do?” – answer could include reporting the overlap, performing a pairwise rank‑difference test, or aggregating correlated features.
* **Depth probe**: “Why not use a normal approximation for the rank CI?” – explain the discrete, often skewed nature of rank distributions and the advantage of the non‑parametric bootstrap.
* **Link‑based prompt**: “How does this relate to permutation tests for performance evaluation?” – reference the similarity in resampling logic and point to [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/).

## Frequently asked questions

### How many bootstrap samples are enough?
A rule of thumb is `B ≥ 1000` for stable percentile estimates; fewer (e.g., 200) may be acceptable for quick checks but can produce noisy CIs.

### Should I use the training set or a validation set for importance calculation?
Use data not used to fit the bootstrap model (OOB or a separate validation split). This avoids optimistic bias in importance scores.

### Can I apply this to SHAP values?
Yes. Compute mean absolute SHAP values for each feature on the OOB data for every bootstrap, then rank and build CIs exactly as with any other metric.

### What if my model is a deep neural network that is expensive to train?
Consider using a cheaper proxy (e.g., a shallow tree or linear model) to estimate importance variability, or employ Monte‑Carlo dropout as a Bayesian approximation to obtain importance samples without full retraining.

### How do I adjust for testing many pairwise rank differences?
Apply a family‑wise error correction such as Bonferroni (`α / m`) or Holm’s step‑down method. See [Multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/).
