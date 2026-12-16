---
title: Permutation feature importance vs SHAP values
description: Learn how permutation feature importance and SHAP values differ in use, cost, and interpretation for model explainability and interview readiness.
track: stats-experimentation
updated: 2026-12-13
review: passed
---
Permutation feature importance measures the drop in model performance when a feature is randomly shuffled, indicating its contribution to predictive accuracy. SHAP values attribute a model’s output to each feature using cooperative game theory, providing local, additive explanations.  

## Explanation  
Permutation importance is computed by shuffling a feature column in the validation set, re‑evaluating the model, and recording the change in a chosen metric, e.g.  
`Δperf = perf(original) – perf(permuted)`.  
A large Δperf signals that the feature is informative.  
SHAP values use the Shapley value concept: for each instance, the contribution of feature *i* is the average marginal gain across all subsets of features that include *i*. The sum of SHAP values across features equals the model output minus the base value.  

## Example  
```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from shap import TreeExplainer

X, y = np.random.rand(100, 3), np.random.randint(0, 2, 100)
model = RandomForestClassifier().fit(X, y)

# Permutation importance
res = permutation_importance(model, X, y, n_repeats=10)
print(res.importances_mean)  # e.g. [0.12, 0.03, 0.05]

# SHAP values
explainer = TreeExplainer(model)
shap_vals = explainer.shap_values(X)[0]
print(shap_vals.mean(axis=0))  # e.g. [0.15, -0.02, 0.04]
```
The first column is more important by both methods, but SHAP also shows directionality.  

## Why it matters in interviews  
Interviewers ask about feature importance to gauge your understanding of model interpretability. Knowing the trade‑off between the fast, global view of permutation importance and the detailed, local SHAP explanations demonstrates depth. Mentioning computational cost (permutation: O(n*m) where n=instances, m=features; SHAP: often O(n*m) for tree models but higher for deep nets) shows practical awareness.  

## Related terms  
- **Global vs. local explainability** – overall feature impact versus instance‑specific attribution.  
- **Model‑agnostic vs. model‑specific methods** – permutation works with any model; SHAP has efficient implementations for trees.  
- **Feature selection** – using importance scores to drop irrelevant features.  
- **Bias‑variance trade‑off** – understanding how feature importance relates to model complexity.  
- **Calibration curves** – assessing probability estimates, complementary to feature importance.  

### Frequently asked questions  
#### What if a feature is correlated with others?  
Permutation importance can underestimate importance because shuffling one feature may not break the predictive signal carried by its correlated partner. SHAP values, by considering all feature subsets, can distribute attribution among correlated features but may still be ambiguous.  

#### Can SHAP be used for linear models?  
Yes. For linear models, SHAP values reduce to the product of feature values and model coefficients, offering a quick analytic explanation.  

#### Is permutation importance suitable for time‑series data?  
No. Shuffling breaks temporal dependencies, leading to misleading importance estimates. Use time‑shuffling or block permutation instead.
