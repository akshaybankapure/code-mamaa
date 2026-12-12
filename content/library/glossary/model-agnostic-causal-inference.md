---
title: Model‑agnostic causal inference for feature importance
description: Learn how model‑agnostic methods quantify causal effects of features in ML models, with formulas, examples, interview relevance and related concepts.
track: ml-system-design
updated: 2026-12-12
review: passed
---
Feature importance via model‑agnostic causal inference quantifies the expected change in a model’s output when a feature is intervened on, independent of the model’s internal representation. It treats the model as a black box and estimates the causal effect of each feature on the target variable.  

## Explanation  
Causal feature importance is defined as the average treatment effect (ATE) of a feature \(X_j\) on the prediction \(f(X)\):  
```
CausalImp_j = E[ f(X_{-j}, X_j = x_j^1) - f(X_{-j}, X_j = x_j^0) ]
```  
where \(x_j^1\) and \(x_j^0\) are two values (often the observed value and a counterfactual baseline). The expectation is taken over the joint distribution of the remaining features \(X_{-j}\).  
Because the model is treated as a black box, the estimation relies on sampling or perturbation strategies such as counterfactual sampling, propensity‑score weighting, or instrumental variable techniques. The result is a scalar that reflects how much the model’s prediction would shift if the feature were set to a different value, holding other factors constant.  

## Example  
Suppose a logistic regression model predicts loan approval probability \(p = \sigma(\beta_0 + \beta_1 \text{age} + \beta_2 \text{income})\).  
With \(\beta_0 = -5\), \(\beta_1 = 0.02\) and \(\beta_2 = 0.0001\), the causal importance of age is computed by setting age to 30 and 40 while keeping income fixed:  
```python
import numpy as np
def predict(age, income):
    return 1/(1+np.exp(-(-5 + 0.02*age + 0.0001*income)))

age_low, age_high = 30, 40
income = 50000
imp_age = predict(age_high, income) - predict(age_low, income)
print(imp_age)  # ≈ 0.04
```
The result 0.04 indicates that increasing age from 30 to 40 raises the approval probability by 4 percentage points, ceteris paribus.  

## Why it matters in interviews  
Interviewers test candidates’ understanding of causal reasoning beyond correlation, especially for production systems where feature manipulation must be safe and fair. Demonstrating how to compute model‑agnostic causal importance shows mastery of counterfactual thinking, propensity weighting, and interpretation of black‑box models.  

## Related terms  
- **Feature attribution** – local explanation of a single prediction (e.g., SHAP, LIME).  
- **Causal effect estimation** – general framework for estimating treatment effects, often using randomized experiments.  
- **Counterfactual explanation** – description of how a prediction would change under a hypothetical feature change.  
- **Propensity score weighting** – reweighting samples to approximate a randomized experiment.  
- **Instrumental variable** – variable used to isolate causal effect when confounding exists.  

### Frequently asked questions  
#### What is the difference between causal feature importance and SHAP values?  
SHAP values attribute a single prediction to features based on cooperative game theory; they do not explicitly model interventions or causal assumptions. Causal feature importance estimates the expected change in predictions under an intervention, reflecting a causal relationship.  

#### Can causal importance be applied to deep neural networks?  
Yes, any black‑box model can be used. Techniques such as counterfactual sampling, integrated gradients with causal perturbations, or causal mediation analysis can be applied to neural nets, though computational cost increases.  

#### How do you choose the counterfactual baseline \(x_j^0\)?  
Common choices include the feature’s mean, median, or a domain‑specific reference value. The choice should reflect a realistic intervention that preserves the joint distribution of other features, often guided by domain knowledge or domain‑specific constraints.
