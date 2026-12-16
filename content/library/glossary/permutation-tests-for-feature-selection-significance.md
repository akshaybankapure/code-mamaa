---
title: Permutation tests for feature selection significance
description: Learn how to use label‑shuffling permutation tests to assess feature importance significance, with formulas, code, and interview relevance
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Permutation tests for feature selection significance evaluate whether a feature’s observed importance exceeds what would be expected by chance. By repeatedly shuffling the target labels and recomputing the importance metric, we build an empirical null distribution and compute a p‑value for the feature.

## Explanation  
The core idea is to treat the feature importance score `I_j` as a test statistic. For a dataset `(X, y)`, we fit a model and compute `I_j`. Then we generate `B` permutations of `y`, each time refitting the model and recomputing the importance metric `I_j^{(b)}`. The empirical p‑value is  

```
p_j = (1 + sum_{b=1}^B 1{I_j^{(b)} >= I_j}) / (B + 1)
```

If `p_j` is below a chosen significance level `α` (e.g., 0.05), the feature is considered statistically significant. This procedure is non‑parametric and makes no assumptions about the distribution of `I_j`.  

Permutation tests are closely related to the permutation‑based performance evaluation used for model comparison; see /library/concepts/permutation-tests-performance-evaluation/. They can be combined with multiple‑comparison correction (e.g., Bonferroni or Benjamini‑Hochberg) when testing many features simultaneously.

## Example  
Suppose a logistic regression model is trained on 100 samples with 5 features. The coefficient magnitude for feature 3 is 0.8. We run 1 000 label permutations, each time refitting the model and recording the coefficient for feature 3. The resulting null distribution has a mean of 0.1 and a standard deviation of 0.2. The empirical p‑value is  

```python
import numpy as np
np.random.seed(0)
B = 1000
coeffs = []

# X is the feature matrix (100 samples × 5 features)
# y is the target vector (length 100)
# model is a fitted logistic regression instance
for _ in range(B):
    y_perm = np.random.permutation(y)   # permute labels
    model.fit(X, y_perm)                # refit model on permuted data
    coeffs.append(abs(model.coef_[0, 2]))  # absolute coefficient for feature 3

p_val = (np.sum(np.array(coeffs) >= 0.8) + 1) / (B + 1)
print(p_val)  # e.g., 0.003
```

A p‑value of 0.003 indicates that feature 3’s importance is unlikely under the null hypothesis of no association.

## Why it matters in interviews  
Interviewers often ask how to validate that a feature truly contributes to a model. Demonstrating knowledge of permutation tests shows understanding of non‑parametric inference and the ability to assess feature importance beyond heuristic rankings. It also signals familiarity with multiple‑comparison correction and the practical limits of computational resources.

## Related terms  
- **Permutation feature importance** – importance measured by shuffling a feature’s values, not labels.  
- **Stability selection** – repeats subsampling and regularised training to estimate feature selection probability.  
- **Multiple‑comparison correction** – adjusts p‑values when testing many features.  
- **Effect size metrics for classification** – quantitative measures (e.g., odds ratio) of feature impact.  
- **Bootstrapping confidence intervals for AUC** – resampling to estimate uncertainty in performance metrics.  
- **Power analysis for regression models** – determining sample size needed to detect a given effect.

## Frequently asked questions  

### What if the model is non‑linear?  
The permutation test remains valid; you simply refit the non‑linear model for each permutation. The computational cost increases, but the logic of the null distribution stays the same.

### How many permutations are enough?  
A common rule is 1 000–10 000 permutations for a rough estimate. For precise p‑values near the significance threshold, increase `B` or use adaptive stopping rules.

### Can I use this for time‑series data?  
No, because shuffling labels breaks temporal dependence. Instead, use block permutations or other time‑series‑specific resampling methods.
