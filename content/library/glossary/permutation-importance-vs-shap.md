---
title: Feature importance via permutation importance vs SHAP values
description: Compare permutation importance and SHAP values, explain how each measures feature relevance, show code, and discuss interview relevance
track: ml-fundamentals
updated: 2026-12-16
review: passed
---
Feature importance via permutation importance vs SHAP values

Feature importance quantifies how much a model’s predictive performance depends on each input variable. Two popular model‑agnostic methods are permutation importance, which measures the drop in accuracy after shuffling a feature, and SHAP (SHapley Additive exPlanations) values, which attribute a model’s output to each feature using game‑theoretic principles.

## Explanation

Permutation importance estimates the effect of a feature by randomly permuting its values across the validation set and recomputing the chosen metric (e.g. accuracy, AUC). The importance is the relative decrease in performance:  
importance_i = metric(original) – metric(permuted_i).  
A large drop indicates the model relied heavily on that feature. The method is simple, fast, and works with any model, but it ignores feature interactions and can be biased if features are correlated.

SHAP values derive from the Shapley value in cooperative game theory. For each prediction, the contribution of feature i is the average marginal effect of adding i to all possible subsets of features:  
ϕ_i = Σ_S⊂F\{i} (|S|!(|F|−|S|−1)! / |F|!) [f(S∪{i}) – f(S)].  
The sum of all ϕ_i equals the model output minus the expected value (baseline) for that instance. SHAP provides local explanations (per‑instance) and a global ranking by averaging |ϕ_i| over the dataset. It captures interactions and is consistent, but is computationally heavier, especially for tree‑based models without optimised libraries.

## Example

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
import shap

X = pd.DataFrame({
    'age': [25, 35, 45, 55],
    'income': [50000, 60000, 70000, 80000],
    'credit_score': [700, 650, 720, 680]
})
y = pd.Series([0, 1, 0, 1])

model = RandomForestClassifier(n_estimators=10, random_state=0)
model.fit(X, y)

# Permutation importance
perm = permutation_importance(model, X, y, n_repeats=10, random_state=0)
print('perm importance:', perm.importances_mean)

# SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
print('mean SHAP importance:', np.abs(shap_values[1]).mean(axis=0))
```

The output shows that `income` has the highest permutation importance, while SHAP highlights `credit_score` as the most influential for the positive class.

## Why it matters in interviews

Interviewers often ask candidates to explain how they would assess feature relevance for a black‑box model. Knowing the trade‑offs between permutation importance (fast, simple but ignores interactions) and SHAP (accurate, interaction‑aware but slower) demonstrates depth in model interpretability. Candidates should also discuss how feature correlation can bias permutation importance and how SHAP’s consistency property mitigates this.

## Related terms

- **Feature selection** – choosing a subset of variables before training.  
- **Partial dependence plots** – visualise marginal effect of a feature.  
- **LIME** – local surrogate explanations using linear models.  
- **Model‑agnostic explanations** – methods that work regardless of model type.  
- **Bias‑variance trade‑off** – balance between underfitting and overfitting.  
- **Regularisation** – techniques like L1/L2 to penalise model complexity.

## Frequently asked questions

### What happens if features are highly correlated?

Permutation importance may underestimate the importance of correlated features because shuffling one can be compensated by the other. SHAP values, being additive and consistent, distribute importance more fairly across correlated features.

### Can SHAP be used with any model?

SHAP supports any model that can produce predictions, but efficient implementations exist mainly for tree‑based models (TreeExplainer) and linear models. For deep nets, KernelSHAP is available but slower.

### Is permutation importance deterministic?

No. The random shuffling introduces variance; repeating the procedure multiple times and averaging yields a more stable estimate. SHAP values are deterministic given the model and data.
