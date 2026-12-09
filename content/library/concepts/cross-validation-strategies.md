---
title: Cross‑validation strategies
description: Learn when and how to use k‑fold, stratified, time‑series, and nested cross‑validation, with intuition, formulas, code, trade‑offs, and interview tips.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Cross‑validation estimates a model’s out‑of‑sample performance by repeatedly training on subsets of the data and testing on held‑out folds. It reduces variance of the estimate compared with a single train‑test split and helps guard against over‑fitting when selecting models or hyper‑parameters.

## Intuition  

Imagine you have a limited dataset and you want to know how well a model will generalise. If you train once on 80 % and test on the remaining 20 %, the result depends heavily on which 20 % you happened to pick. Cross‑validation mitigates this randomness by rotating the test portion through the whole dataset, so every observation is used for both training and validation exactly once (or more, in nested schemes).  

* **k‑fold CV** treats all observations equally, assuming they are i.i.d.  
* **Stratified CV** preserves the class distribution in each fold, which matters for imbalanced classification.  
* **Time‑series CV** respects temporal ordering; future data must never appear in a training fold.  
* **Nested CV** adds an outer loop for unbiased performance estimation while an inner loop handles hyper‑parameter tuning, preventing “leakage” of validation information into the model selection step.

These strategies are tools for the **bias‑variance trade‑off**: increasing the number of folds generally reduces bias because each training set is closer in size to the full dataset, but it can increase the variance of the performance estimate and raises computational cost.  

## How it works  

1. **Choose the number of folds** `k` (commonly 5 or 10).  
2. **Split the index set** `{1,…,n}` into `k` disjoint subsets `F_1,…,F_k` of (approximately) equal size.  
   * For stratified CV, each `F_i` is constructed so that the proportion of each class `c` matches the overall proportion: `|F_i ∩ class_c| / |F_i| ≈ |class_c| / n`.  
   * For time‑series CV, folds are contiguous blocks ordered by time; fold `i` contains indices `t_i … t_{i+len-1}` and training data are all indices `< t_i`.  
3. **Iterate** over folds:  
   * Train the model on `D_train = D \ F_i`.  
   * Evaluate on `D_val = F_i` using a metric `M` (e.g., accuracy, RMSE).  
   * Record `M_i`.  
4. **Aggregate** the results: `M_cv = (1/k) Σ_i M_i`.  
5. **Nested CV** adds an inner loop: for each outer training set `D_train_outer`, perform a full k‑fold (or other) CV to select hyper‑parameters, then train on the whole outer training set with the chosen hyper‑parameters and evaluate on the outer validation fold. The outer average provides an unbiased estimate.  

Key formulas (plain text):  

* Fold size `s = floor(n / k)`.  
* Validation metric per fold `M_i = metric( model_i(D_train), D_val )`.  
* Overall estimate `M_cv = (1/k) * Σ_i M_i`.  

For time‑series expanding window CV, the training set grows with each iteration: `D_train_i = {1,…,t_i-1}` and `D_val_i = {t_i,…,t_i+v-1}` where `v` is the validation horizon.

## Worked example  

```python
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# synthetic binary classification data
rng = np.random.RandomState(0)
X = rng.randn(100, 5)
y = rng.binomial(1, 0.2, size=100)          # 20% positive class (imbalanced)

def cv_score(splitter):
    scores = []
    for train_idx, val_idx in splitter.split(X, y):
        model = RandomForestClassifier(n_estimators=50, random_state=1)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        scores.append(accuracy_score(y[val_idx], preds))
    return np.mean(scores)

# 5‑fold CV (plain)
kf = KFold(n_splits=5, shuffle=True, random_state=1)
print('k‑fold acc:', cv_score(kf))

# 5‑fold stratified CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
print('stratified acc:', cv_score(skf))

# Time‑series CV with expanding window, 5 splits, test size 10
tscv = TimeSeriesSplit(n_splits=5, test_size=10)
print('time‑series acc:', cv_score(tscv))
```

Typical output (values will vary slightly due to randomness):  

```
k‑fold acc: 0.78
stratified acc: 0.81
time‑series acc: 0.74
```

The stratified estimate is higher because each fold respects the 20 % minority class, reducing variance caused by occasional folds with no positives. The time‑series estimate is lower, reflecting the difficulty of predicting future points with only past data.

### Nested CV snippet (sklearn)

```python
from sklearn.model_selection import GridSearchCV, cross_val_score

param_grid = {'max_depth': [3, 5, None], 'min_samples_leaf': [1, 2, 4]}
inner_cv = KFold(n_splits=3, shuffle=True, random_state=1)
outer_cv = KFold(n_splits=4, shuffle=True, random_state=1)

clf = RandomForestClassifier(n_estimators=100, random_state=1)
grid = GridSearchCV(clf, param_grid, cv=inner_cv, scoring='accuracy')
nested_scores = cross_val_score(grid, X, y, cv=outer_cv, scoring='accuracy')
print('nested CV accuracy:', nested_scores.mean())
```

The outer average is an unbiased estimate of the best‑tuned model’s performance.

## When to use it and trade‑offs  

| Strategy            | Ideal data situation                              | Main advantage                              | Main drawback                               |
|---------------------|---------------------------------------------------|---------------------------------------------|---------------------------------------------|
| k‑fold              | i.i.d. observations, moderate size                | Simple, low bias, works for most tasks      | May give misleading variance on imbalanced data |
| Stratified k‑fold   | Classification with class imbalance              | Preserves class ratios, lower variance      | Slightly more complex splitting logic       |
| Time‑series CV      | Ordered data, forecasting, any temporal dependence| Prevents look‑ahead bias, respects causality| Fewer effective training points per fold; higher variance |
| Nested CV           | Hyper‑parameter tuning + need for unbiased estimate| Eliminates selection bias, robust estimate  | Computationally expensive (outer × inner folds) |

Choose the simplest method that respects the data’s assumptions. If you need to tune hyper‑parameters, wrap the tuning in an inner CV and use an outer CV for final evaluation.

## Common mistakes  

* **Mixing temporal order** – applying standard k‑fold to time‑series data leaks future information into training folds.  
* **Ignoring class imbalance** – plain k‑fold can produce validation folds without minority examples, inflating variance of classification metrics.  
* **Re‑using the same validation set for model selection** – leads to optimistic performance; nested CV or a separate hold‑out set is required.  
* **Too few folds** – 2‑fold CV yields a high‑variance estimate; 5‑10 folds are typical unless data are very scarce.  
* **Not fixing random seeds** – results become non‑reproducible, which is problematic for interview reproducibility questions.  
* **Evaluating on the wrong metric** – for imbalanced problems, accuracy is misleading; use metrics from the [classification metrics cheat sheet](/library/cheat-sheets/classification-metrics/).

## How interviewers test this  

* **Direct question**: “Explain k‑fold cross‑validation and when you would prefer stratified or time‑series CV.”  
  *Strong answer*: defines the process, mentions i.i.d. assumption, describes stratification for class balance, and explains temporal ordering for time‑series.  
* **Scenario question**: “You have a 1‑year daily sales series and need to compare two forecasting models. Which CV scheme do you use and why?”  
  *Strong answer*: chooses expanding‑window time‑series CV, discusses look‑ahead bias, and may reference [time‑series forecasting basics](/library/concepts/time-series-forecasting-basics/).  
* **Coding prompt**: “Implement stratified 5‑fold CV for a binary classifier without using scikit‑learn.”  
  *Strong answer*: outlines grouping indices by class, shuffling within each class, then distributing to folds to preserve ratios.  
* **Follow‑up**: “How would you estimate the performance after hyper‑parameter tuning?” – expects nested CV explanation.  
* **Complexity question**: “What is the computational cost of nested CV compared with plain k‑fold?” – answer should note O(k_outer × k_inner) model fits and discuss trade‑off versus unbiasedness.

## Frequently asked questions  

### How many folds should I use?  
Five or ten folds are standard; more folds reduce bias but increase computation and can raise variance of the estimate. With very small datasets, leave‑one‑out (k = n) maximises training data but can be overly optimistic and computationally heavy.

### Does stratified CV work for regression?  
Stratification is defined on discrete labels, so it isn’t directly applicable to continuous targets. A common workaround is to bin the target into quantiles and stratify on those bins.

### Can I combine time‑series CV with stratification?  
Only if the target is categorical and the temporal ordering is still respected. You would first create contiguous time blocks, then within each block ensure class proportions match the overall distribution.

### Is nested CV always necessary?  
It is required when you tune hyper‑parameters or perform feature selection on the same data you later evaluate. If you have a separate untouched test set, a single CV loop for tuning and a final test evaluation may suffice.

### How does cross‑validation relate to the bias‑variance trade‑off?  
Increasing `k` reduces the bias of the performance estimate because each training set is larger and more similar to the full dataset, but it can increase the variance of the estimate and, of course, raises computational cost. This mirrors the classic bias‑variance trade‑off described in the [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/).  

---  

Understanding the nuances of each cross‑validation strategy enables you to choose the right tool for the data at hand, avoid common pitfalls, and communicate a rigorous evaluation plan in interviews.
