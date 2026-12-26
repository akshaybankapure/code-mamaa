---
title: Nested cross‑validation for hyperparameter tuning
description: Learn why nested cross‑validation is essential for unbiased hyper‑parameter selection, how it works, practical code, pitfalls and interview tips.
track: stats-experimentation
updated: 2026-12-20
review: passed
---
What is nested cross‑validation and why does it matter? It is a two‑loop resampling scheme that separates model‑selection (hyper‑parameter tuning) from model‑assessment, preventing the optimistic bias that arises when the same data drive both steps. Using it ensures that reported performance estimates are realistic for unseen data, a requirement for trustworthy ML pipelines and for interview credibility.  

## Intuition  

Imagine you are choosing the best regularisation strength for a ridge regression. If you tune the parameter on the whole training set and then evaluate on a held‑out test set, the test set has indirectly influenced the choice of the parameter, inflating the measured score. Nested CV mimics the real‑world workflow: for each outer split you pretend the outer‑fold is the future unseen data, and you only use the inner folds to decide which hyper‑parameter would have been chosen *if* you only had that inner data. The outer‑fold then provides an unbiased estimate of the performance you would obtain after the same tuning process on new data.  

## How it works  

1. **Define outer and inner CV schemes**  
   - Choose the number of outer folds `K_out` (commonly 5 or 10).  
   - Choose the number of inner folds `K_in` for hyper‑parameter search (also 5 or 3).  
2. **Outer loop** – for each outer fold `k = 1 … K_out`  
   - Split data into `train_outer_k` and `test_outer_k`.  
   - **Inner loop** – on `train_outer_k` only:  
     - For each hyper‑parameter configuration `θ` in the search space:  
       * Perform `K_in`‑fold CV, compute the mean validation score `s_θ`.  
     - Select the configuration `θ*_k = argmax_θ s_θ` (or argmin for loss).  
   - Retrain the model on the full `train_outer_k` using `θ*_k`.  
   - Evaluate on `test_outer_k` and store the outer test score `e_k`.  
3. **Aggregate** the outer scores:  
   - Overall estimate `E = (1/K_out) Σ_k e_k`.  
   - Standard error `SE = sqrt( Var(e_k) / K_out )`.  
4. **Optional**: compute a confidence interval `E ± 1.96·SE`.  

Key formulas (plain text):  

- Validation score for a configuration: `s_θ = (1/K_in) Σ_{i=1}^{K_in} metric(model_θ trained on inner‑train_i, inner‑val_i)`.  
- Outer‑fold estimate: `e_k = metric(model_{θ*_k} trained on train_outer_k, test_outer_k)`.  
- Final estimate: `E = (1/K_out) Σ_k e_k`.  

The outer estimate is unbiased under the assumption that folds are i.i.d. and that the inner search does not peek at the outer test data.  

## Worked example  

Suppose we have a binary classification dataset with 1 000 samples, 20 features, and we want to tune the `C` parameter of a linear SVM.  

```python
import numpy as np
from sklearn import datasets, svm, model_selection, metrics

X, y = datasets.make_classification(
    n_samples=1000, n_features=20, n_informative=15, n_redundant=5,
    n_clusters_per_class=2, random_state=42
)

outer_cv = model_selection.StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
inner_cv = model_selection.StratifiedKFold(n_splits=3, shuffle=True, random_state=2)

param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
outer_scores = []

for train_idx, test_idx in outer_cv.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # inner grid search
    best_score = -np.inf
    best_C = None
    for C in param_grid['C']:
        inner_scores = []
        for inner_train, inner_val in inner_cv.split(X_train, y_train):
            clf = svm.LinearSVC(C=C, max_iter=5000)
            clf.fit(X_train[inner_train], y_train[inner_train])
            # Use decision_function for AUC (confidence scores)
            inner_decision = clf.decision_function(X_train[inner_val])
            inner_scores.append(metrics.roc_auc_score(y_train[inner_val], inner_decision))
        mean_inner = np.mean(inner_scores)
        if mean_inner > best_score:
            best_score, best_C = mean_inner, C

    # retrain on full outer training set with best C
    final_clf = svm.LinearSVC(C=best_C, max_iter=5000)
    final_clf.fit(X_train, y_train)
    outer_decision = final_clf.decision_function(X_test)
    outer_auc = metrics.roc_auc_score(y_test, outer_decision)
    outer_scores.append(outer_auc)

print(f'Nested CV AUC: {np.mean(outer_scores):.3f} ± {np.std(outer_scores)/np.sqrt(len(outer_scores)):.3f}')
```

The script performs a 5‑fold outer CV, a 3‑fold inner CV for each of five `C` values, and finally reports the mean AUC and its standard error. The outer estimate will be lower (or equal) to the best‑inner CV score, illustrating the bias correction.  

## When to use it and trade‑offs  

| Situation | Use nested CV? | Reason / trade‑off |
|-----------|----------------|--------------------|
| Small to medium data (≤ 10 000 rows) | ✅ | Extra computation is affordable; bias reduction matters. |
| Large‑scale data (≥ 1 M rows) | ❌ (or approximate) | Inner CV on a subsample or use a hold‑out validation set to keep runtime reasonable. |
| Hyper‑parameter space is huge (e.g., deep nets) | ❌ (or use Bayesian optimisation with early stopping) | Nested CV multiplies cost; consider random search on a single validation split. |
| Model comparison across many algorithms | ✅ | Guarantees fair comparison because each algorithm undergoes its own inner search. |
| Time‑series or grouped data | ✅ with appropriate CV (e.g., rolling window) | Must preserve temporal or group structure in both loops. |

The main cost is runtime: `K_out × K_in` model fits per hyper‑parameter configuration. Memory overhead is modest because only one fold is active at a time.  

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Re‑using the same outer test fold for hyper‑parameter tuning | Re‑introduces optimistic bias | Keep outer test data completely unseen; only inner folds may be used for tuning. |
| Forgetting to stratify folds for imbalanced classes | Validation scores become noisy, leading to poor hyper‑parameter choice | Use `StratifiedKFold` or `StratifiedShuffleSplit`. |
| Selecting hyper‑parameters on the *full* training set before outer CV | Same as first mistake; bias is maximal | Perform inner CV *inside* each outer training split. |
| Reporting only the inner‑CV mean as final performance | Overestimates generalisation ability | Always report the outer‑fold aggregated metric. |
| Using a single random seed for all folds, causing identical splits | Reduces variance estimation, may hide overfitting | Shuffle with different seeds or rely on scikit‑learn’s default randomness. |

## How interviewers test this  

*Typical question*: “Explain nested cross‑validation and why you would use it instead of a simple train/validation split.”  
A strong answer should:  

1. Define the two loops and their purpose (inner = model selection, outer = performance estimation).  
2. Mention the optimistic bias that occurs when the same data drive both steps.  
3. State the key formula for the outer estimate (`E = mean outer scores`).  
4. Discuss computational cost and when a simpler scheme is acceptable.  

*Follow‑up probes*:  

- “How would you implement it for a multi‑class problem?” – Mention using stratified folds or one‑vs‑rest scoring.  
- “What if the data are time‑ordered?” – Explain rolling‑origin or blocked CV in both loops.  
- “Can you give a concrete code snippet?” – Expect a short scikit‑learn example similar to the worked example.  

Interviewers may also ask you to compare nested CV with other model‑selection strategies (e.g., hold‑out validation, Bayesian optimisation) or to reason about the impact of `K_out` and `K_in` on bias‑variance trade‑off.  

## Frequently asked questions  

### How many outer folds are typical?  
Five or ten folds are common; five gives a reasonable bias‑variance balance while keeping runtime manageable.  

### Does nested CV eliminate all overfitting?  
It removes the *selection* bias from the performance estimate, but the model can still overfit the training data within each outer fold if the hypothesis space is too flexible.  

### Can I use random search inside the inner loop?  
Yes. The inner loop can employ any hyper‑parameter optimisation method—grid, random, Bayesian—provided it only accesses the inner training data.  

### What metric should I aggregate across outer folds?  
Use the same metric you will report to stakeholders (e.g., AUC, accuracy, log‑loss). For probabilistic scores, average the raw scores before computing the metric to avoid bias.  

### How does nested CV relate to statistical significance testing?  
After obtaining outer scores for two models, you can apply a paired test (e.g., a Wilcoxon signed‑rank test) or a permutation test to assess whether the difference is significant. See [Statistical significance testing in model comparison](/library/concepts/statistical-significance-testing-model-comparison/).
