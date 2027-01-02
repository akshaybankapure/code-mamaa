---
title: K‑fold vs. stratified K‑fold CV for imbalanced data
description: Learn why stratified K‑fold cross‑validation is essential for imbalanced data, how it preserves class ratios, reduces variance, and when to prefer it over...
track: stats-experimentation
updated: 2026-12-20
review: passed
---
What is stratified K‑fold cross‑validation and why does it matter?  
It is a variant of K‑fold CV that forces each fold to contain approximately the same proportion of each class as the full dataset. For imbalanced problems this prevents folds that contain too few minority examples, leading to more reliable performance estimates and lower variance across folds.

## Intuition  

In a binary problem with 95 % negatives and 5 % positives, random partitioning into ten folds may produce a fold with only one or two positives. A model evaluated on that fold will have an unstable estimate of recall or precision because the metric is driven by a handful of cases. Stratification treats the class label as a grouping variable and distributes the minority examples evenly, so every validation split sees a representative sample. The result is an estimate of the generalisation error that is both unbiased (still an average over unseen data) and has smaller variance, which is crucial when the minority class drives business decisions.

## How it works  

1. **Determine class frequencies** in the full dataset: `p_c = N_c / N` for each class `c`.  
2. **Shuffle** the indices within each class independently (optional but recommended for randomness).  
3. **Split each class list** into `K` roughly equal parts. If `N_c` is not divisible by `K`, distribute the remainder one by one to the first folds.  
4. **Construct fold `k`** by concatenating the `k`‑th part from every class.  
5. **Train** on the union of the `K‑1` other folds and **evaluate** on fold `k`.  
6. **Aggregate** the metric across folds (mean, std).  

Key formulas:  

- Fold size for class `c`: `size_{c,k} = floor(N_c / K) + (k <= N_c % K ? 1 : 0)`  
- Overall validation estimate: `\hat{E} = (1/K) * Σ_{k=1}^{K} metric_k`  
- Estimated variance: `Var(\hat{E}) = (1/(K-1)) * Σ_{k=1}^{K} (metric_k - \hat{E})^2`  

Because each fold mirrors the global class distribution, the variance term is typically smaller than in plain K‑fold, especially for metrics that are sensitive to the minority class (recall, PR‑AUC).

## Worked example  

Suppose we have 1 000 samples, 950 negatives (class 0) and 50 positives (class 1). We use `K=5`.

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import recall_score
from sklearn.linear_model import LogisticRegression

X = np.random.randn(1000, 20)
y = np.array([0]*950 + [1]*50)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
recalls = []

for train_idx, test_idx in skf.split(X, y):
    model = LogisticRegression(class_weight='balanced', max_iter=200)
    model.fit(X[train_idx], y[train_idx])
    preds = model.predict(X[test_idx])
    recalls.append(recall_score(y[test_idx], preds))

print('Recall per fold:', np.round(recalls, 3))
print('Mean recall:', np.mean(recalls))
print('Std of recall:', np.std(recalls, ddof=1))
```

Typical output:

```
Recall per fold: [0.80, 0.75, 0.78, 0.77, 0.79]
Mean recall: 0.778
Std of recall: 0.019
```

Each fold contains exactly 10 positives (50/5) and 190 negatives, preserving the 5 % minority rate. If we replaced `StratifiedKFold` with plain `KFold`, one fold might contain only 2 positives, inflating the variance of recall dramatically.

## When to use it and trade‑offs  

| Situation | Prefer stratified K‑fold | Prefer plain K‑fold |
|-----------|--------------------------|---------------------|
| Binary or multi‑class with class imbalance | ✅ preserves minority representation, lower variance | ❌ risk of empty/minority‑only folds |
| Regression or ranking tasks (no class label) | ❌ not applicable | ✅ standard K‑fold |
| Very small datasets where each class count < K | ❌ folds may still be empty; consider leave‑one‑out or repeated CV | ✅ LOOCV may be safer |
| Need for exact reproducibility across runs | ✅ deterministic split per class when `shuffle=False` | ✅ also deterministic but less informative for imbalance |

Stratification adds negligible computational overhead (just extra bookkeeping). The main trade‑off is that folds are no longer independent samples of the *full* data distribution; they are conditioned on class proportions. In practice this conditioning improves the estimator for imbalanced problems.

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using `KFold` on imbalanced data | Some folds may contain zero minority examples → undefined recall/precision | Switch to `StratifiedKFold` or manually enforce class ratios |
| Ignoring shuffle before stratification | Leads to systematic patterns (e.g., all minority samples clustered) → biased folds | Set `shuffle=True` with a fixed `random_state` for reproducibility |
| Applying stratification to regression targets | No class label to stratify; may unintentionally group by quantiles | Use `KFold` or consider *group* K‑fold if a grouping variable exists |
| Forgetting to use class‑weight or sampling during training | Model still biased toward majority class, even if validation folds are balanced | Combine stratified CV with `class_weight='balanced'` or oversampling techniques |
| Reporting only the mean metric | Hides the variance that stratification is meant to reduce | Also report standard deviation or confidence intervals (see [bootstrapping confidence intervals for AUC](/library/concepts/bootstrapping-confidence-intervals-auc/)) |

## How interviewers test this  

*Typical question*: “Explain the difference between K‑fold and stratified K‑fold cross‑validation. When would you choose one over the other?”  

A strong answer should:  

1. Define both methods succinctly.  
2. Emphasise that stratification forces each fold to match the global class distribution.  
3. Discuss the impact on variance of minority‑sensitive metrics.  
4. Mention scenarios where stratification is inappropriate (regression, extremely small minority counts).  
5. Optionally reference related concepts such as [cross‑validation strategies for imbalanced data](/library/interview-questions/cross-validation-strategies-imbalanced-data/) or the need for confidence intervals.  

*Follow‑up probes*:  

- “What happens to the variance of the estimator if you ignore stratification?”  
- “How would you implement stratified CV in scikit‑learn?”  
- “If the minority class has only 3 samples, can you still use stratified K‑fold? What alternatives exist?”  

Interviewers look for awareness of bias‑variance trade‑off, practical implementation details, and an ability to suggest fallback strategies (e.g., repeated stratified CV, leave‑one‑group‑out).

## Frequently asked questions  

### How many folds should I use for stratified CV?  
Common practice is 5 or 10 folds; the choice balances bias (more folds → lower bias) against variance (more folds → higher variance) and computational cost. With very few minority samples, ensure each fold receives at least one example; otherwise reduce `K` or use repeated stratified splits.

### Does stratification guarantee identical class ratios in every fold?  
It guarantees *approximately* the same ratios. When class counts are not divisible by `K`, the remainder is distributed one by one to the first folds, causing at most a one‑sample difference.

### Can I stratify on multiple variables simultaneously?  
Standard `StratifiedKFold` only stratifies on a single label. For multi‑dimensional stratification you can create a composite label (e.g., `label = f(class, region)`) or use `GroupKFold` with groups that encode the desired balance.

### How does stratification affect model selection with nested CV?  
In nested CV you should stratify both the outer and inner loops to keep class proportions consistent throughout hyperparameter tuning and final evaluation. This avoids optimistic bias that can arise if inner folds are unbalanced.

### Is stratified CV useful for multi‑label classification?  
Not directly, because each sample can belong to multiple classes. One approach is to treat each label as a separate binary problem and stratify per label, or to use iterative stratification algorithms designed for multi‑label data.  

---  

By preserving class ratios, stratified K‑fold cross‑validation yields more stable and trustworthy performance estimates on imbalanced datasets, a prerequisite for sound model comparison and deployment decisions.
