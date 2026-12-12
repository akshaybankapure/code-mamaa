---
title: Explainability methods: SHAP vs LIME
description: Learn how SHAP and LIME provide local and global model explanations, with code, interview relevance, and key related concepts.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model‑agnostic Explanations) are model‑agnostic techniques that explain individual predictions by attributing feature importance. SHAP derives contributions from cooperative game theory, guaranteeing consistency and local accuracy, while LIME approximates the model locally with a simple surrogate, trading exactness for speed.  

## Explanation  
SHAP assigns each feature a value φᵢ that satisfies the Shapley axioms:  
`prediction = base_value + Σ φᵢ`.  
The base_value is the mean model output over the training data.  
LIME perturbs the instance x to generate synthetic samples, fits a weighted linear model `g(z) = w₀ + Σ wᵢ zᵢ`, and uses the coefficients wᵢ as local importance scores.  

Both methods can be aggregated across many instances to produce a global view: SHAP values can be plotted as a summary plot, while LIME explanations can be averaged or visualised as a feature importance histogram.  

## Example  
```python
import shap, lime
import xgboost as xgb
import numpy as np

X = np.random.rand(100, 3)
y = (X[:,0] + 2*X[:,1] > 1.5).astype(int)
model = xgb.XGBClassifier().fit(X, y)

# SHAP
explainer = shap.TreeExplainer(model, model_output='probability')
shap_values = explainer.shap_values(X[0:1])
print('SHAP:', shap_values)

# LIME
from lime.lime_tabular import LimeTabularExplainer
lime_exp = LimeTabularExplainer(X, feature_names=['f1','f2','f3'], class_names=['0','1'])
exp = lime_exp.explain_instance(X[0], model.predict_proba, num_features=3)
print('LIME:', exp.as_list())
```

The SHAP output shows additive contributions that sum to the model’s predicted probability, while the LIME output lists weighted feature effects for the same instance.  

## Why it matters in interviews  
Interviewers often ask to explain how you would interpret a black‑box model. Demonstrating SHAP or LIME shows you can provide transparent, instance‑level insights and understand the trade‑offs between exactness and efficiency. Mentioning global aggregation signals awareness of model‑wide behaviour.  

## Related terms  
- **Model‑agnostic explanation** – methods that work with any predictive model.  
- **Feature importance** – aggregate measure of a feature’s influence on predictions.  
- **Local surrogate model** – a simple model fitted to approximate a complex model around a point.  
- **Additive feature attribution** – explanations that sum to the prediction.  
- **Counterfactual explanation** – hypothetical changes that would alter the prediction.  

### Frequently asked questions  
#### What is the main difference between SHAP and LIME?  
SHAP guarantees consistency and local accuracy by computing Shapley values, whereas LIME approximates the model locally with a weighted linear surrogate, prioritising speed over exactness.  

#### Can SHAP be used with deep learning models?  
Yes, SHAP provides kernels and gradient‑based methods (e.g., DeepSHAP) that can explain neural networks, but computation can be expensive for large models.  

#### When would you prefer LIME over SHAP?  
Use LIME when you need rapid explanations for many instances or when model size makes SHAP computation prohibitive; SHAP is preferable when exactness and consistency are critical.
