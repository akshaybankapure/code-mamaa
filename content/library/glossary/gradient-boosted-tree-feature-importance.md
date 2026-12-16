---
title: Gradient‑boosted tree feature importance metrics
description: Understand SHAP, Gini, and permutation importance for gradient‑boosted trees, how they are calculated, and why they matter in interviews
track: ml-fundamentals
updated: 2026-12-15
review: flagged
---
Gradient‑boosted tree feature importance metrics quantify how much each predictor contributes to a model’s predictive power. SHAP assigns a Shapley value to each feature per instance, Gini importance sums impurity reductions across splits, and permutation importance measures performance loss when a feature is shuffled.  

## Explanation  
SHAP values are derived from cooperative game theory. For a model `f` and instance `x`, the SHAP value for feature `i` is  
`φ_i = Σ_{S⊆F\{i}} (|S|!(|F|-|S|-1)!/|F|!) * (f_S∪{i}(x_S∪{i}) - f_S(x_S))`  
where `F` is the feature set and `S` a subset. In tree ensembles this reduces to a tractable algorithm that aggregates contributions over all tree paths.  

Gini importance, also called mean decrease in impurity, is computed as  
`GI_j = Σ_{t∈trees} Σ_{n∈nodes_t} ΔI(n) * 1_{feature(n)=j}`  
where `ΔI(n)` is the impurity decrease at node `n`. It reflects how often a feature is used to split and how much it reduces impurity.  

Permutation importance estimates the drop in a chosen metric (e.g., accuracy, AUC) after randomly permuting a feature’s values across the validation set. The importance of feature `j` is  
`PI_j = metric_full - metric_permuted(j)`.  
It captures the feature’s effect on model output irrespective of tree structure.  

## Example  
```python
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

X, y = load_breast_cancer(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(n_estimators=100, max_depth=3, objective='binary:logistic')
model.fit(X_train, y_train)

# Gini importance
gini = model.get_booster().get_score(importance_type='gain')
print('Gini:', gini)

# Permutation importance
perm = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=0)
print('Permutation:', dict(zip(X.columns, perm.importances_mean)))
```
The output shows the top features by Gini and by permutation loss.  

## Why it matters in interviews  
Interviewers often ask how to explain feature relevance in a black‑box model. SHAP offers instance‑level explanations that align with causal reasoning. Gini importance is fast but biased toward high‑cardinality features; recognising this bias demonstrates depth. Permutation importance is model‑agnostic and highlights interaction effects, showing an understanding of evaluation metrics.  

## Related terms  
- **Feature importance** – generic term for any metric that ranks predictors.  
- **Partial dependence plots** – visualise marginal effect of a feature.  
- **SHAP interaction values** – decompose SHAP into pairwise interactions.  
- **Model calibration** – adjusting predicted probabilities to match observed frequencies.  
- **Ensemble methods: bagging vs boosting** – different ways to combine weak learners.  

## Frequently asked questions  
### What is the difference between SHAP and Gini importance?  
SHAP assigns a contribution to each feature per prediction based on cooperative game theory, while Gini importance counts impurity reductions across tree splits, ignoring feature interactions.  

### Why can Gini importance be misleading?  
It favours categorical features with many levels or continuous features with many splits, leading to inflated importance for high‑cardinality variables.  

### When should I use permutation importance?  
Use it when you need a model‑agnostic estimate of feature impact on a chosen metric, especially to detect non‑linear interactions or when Gini bias is a concern.
