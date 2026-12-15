---
title: Model‑agnostic feature importance for tabular data
description: Learn how permutation importance and SHAP quantify feature impact in tabular models, compare their assumptions, and why they surface in ML interviews.
track: mlops
updated: 2026-12-15
review: passed
---
Model‑agnostic feature importance for tabular data  
Permutation importance measures the drop in model performance when a feature’s values are randomly shuffled, while SHAP assigns each feature a contribution based on cooperative game theory, averaging over all feature subsets. Both are model‑agnostic and provide a ranked list of feature relevance for any tabular predictor.  

## Explanation  
Permutation importance estimates the importance of feature \(j\) as  
`Δ_j = performance(original) – performance(shuffled_j)`.  
A large drop indicates that the model relied heavily on that feature.  
SHAP values are computed from the Shapley value formula:  
`φ_j = Σ_{S⊆F\{j}} |S|!(|F|-|S|-1)! / |F|! * (f(S∪{j}) – f(S))`.  
The expectation over all subsets yields a fair attribution for each feature.  

## Example  
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
import shap
import numpy as np

X = np.random.rand(100, 3)
y = X[:,0]*2 + np.random.randn(100)*0.1
model = RandomForestRegressor().fit(X, y)

perm = permutation_importance(model, X, y, n_repeats=10, random_state=0)
print(perm.importances_mean)  # e.g. [0.85, 0.05, 0.10]

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
print(np.mean(np.abs(shap_values), axis=0))  # e.g. [0.79, 0.07, 0.12]
```  
Both methods rank feature 0 highest, but SHAP also reveals interaction effects.  

## Why it matters in interviews  
Interviewers ask about feature importance to assess a candidate’s understanding of model interpretability and bias detection. Knowing the trade‑offs—permutation’s simplicity versus SHAP’s theoretical soundness—shows depth. It also signals readiness to explain decisions in production, linking to concepts like [Explainability in Production Systems](/library/concepts/explainability-in-production-systems/) and [Model Deployment Strategies for Production](/library/concepts/model-deployment-strategies-for-production/).  

## Related terms  
- **Feature importance** – generic ranking of feature influence.  
- **Partial dependence plots** – visualise marginal effect of a feature.  
- **LIME** – local surrogate explanations for individual predictions.  
- **Counterfactual explanations** – suggest minimal changes to alter predictions.  
- **Model‑specific importance** – e.g., tree feature importance.  

## Frequently asked questions  
### What is the main difference between permutation importance and SHAP?  
Permutation importance is a performance‑based, model‑agnostic metric that shuffles features, while SHAP provides additive, theoretically grounded attributions based on cooperative game theory.  

### When should I prefer SHAP over permutation importance?  
Use SHAP when you need consistent, local explanations and interaction insights; permutation is quicker for a global ranking when computational budget is tight.  

### Can permutation importance be used with deep learning models?  
Yes, as long as you can evaluate the model’s performance metric; however, the computational cost grows with model size and dataset size.
