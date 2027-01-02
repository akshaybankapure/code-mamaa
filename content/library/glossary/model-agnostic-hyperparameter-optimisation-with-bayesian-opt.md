---
title: Model‑agnostic hyperparameter optimisation with Bayesian optimisation
description: Learn how Bayesian optimisation tunes any model’s hyperparameters without gradients, with formulas, code, interview relevance and related terms
track: mlops
updated: 2026-12-16
review: passed
---
Model‑agnostic hyperparameter optimisation with Bayesian optimisation is a sequential decision‑making process that searches a model’s hyperparameter space using probabilistic surrogate models, enabling efficient tuning without gradient information.  

## Explanation  
Bayesian optimisation treats the objective function \(f(\theta)\) (e.g. validation error) as a black‑box and builds a surrogate \(p(f|\theta)\), commonly a Gaussian process (GP). The GP predicts a mean \(\mu(\theta)\) and variance \(\sigma^2(\theta)\) for unseen \(\theta\). An acquisition function \(a(\theta)\) – such as Expected Improvement (EI) – balances exploration and exploitation:  
`EI(θ) = (f_best - μ(θ)) * Φ(Z) + σ(θ) * φ(Z)` where `Z = (f_best - μ(θ))/σ(θ)` and Φ, φ are normal CDF and PDF.  
The optimiser selects the next \(\theta\) that maximises \(a(\theta)\), evaluates the true objective, updates the GP, and repeats until a budget is exhausted.  

Because the surrogate is independent of the model’s internals, any algorithm that can be evaluated on a validation set (e.g. XGBoost, neural nets, SVMs) can be tuned. No gradients or differentiability are required, making it suitable for models with discrete or conditional hyperparameters.  

## Example  
Suppose we tune an XGBoost classifier’s `max_depth` (3–10) and `learning_rate` (0.01–0.3).  
```python
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import xgboost as xgb
from skopt import gp_minimize

def objective(params):
    depth, lr = params
    model = xgb.XGBClassifier(max_depth=int(depth), learning_rate=lr, n_estimators=100,
                              objective='binary:logistic', use_label_encoder=False,
                              eval_metric='logloss')
    scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
    return -scores.mean()  # minimise negative accuracy

res = gp_minimize(objective, dimensions=[(3,10), (0.01,0.3)], n_calls=20, random_state=42)
print(f"Best depth: {int(res.x[0])}, lr: {res.x[1]:.3f}")
```
After 20 evaluations, the optimiser might return `max_depth=6` and `learning_rate=0.12`, achieving 0.87 accuracy versus 0.82 with default settings.  

## Why it matters in interviews  
Interviewers often ask how to optimise hyperparameters for non‑differentiable models. Demonstrating Bayesian optimisation shows you understand surrogate modelling, acquisition functions, and budget‑aware search. It also signals familiarity with reproducible pipelines, as the optimisation process can be logged and versioned ([Reproducible Machine Learning Workflows](/library/concepts/reproducible-machine-learning-workflows/)).  

## Related terms  
- **Grid Search** – exhaustive, fixed‑grid search; no probabilistic guidance.  
- **Random Search** – uniform random sampling; simpler but less efficient than Bayesian.  
- **Hyperparameter Optimization with Bayesian Methods** – the broader topic covering acquisition, kernels, and multi‑objective extensions.  
- **Model Deployment Strategies for Production** – how tuned models are packaged and served.  
- **Feature Store Architecture and Best Practices** – ensuring consistent features during optimisation.  

## Frequently asked questions  
### What is the role of the surrogate model in Bayesian optimisation?  
The surrogate approximates the expensive objective function, providing predictions of mean and uncertainty for unseen hyperparameter settings, which the acquisition function uses to decide where to sample next.  

### How does Bayesian optimisation handle discrete hyperparameters?  
Discrete values can be encoded as categorical inputs in the surrogate (e.g. using one‑hot encoding) or the acquisition can be evaluated over a finite set of discrete candidates, selecting the best according to the surrogate’s predictions.  

### Why is Bayesian optimisation preferred over grid search for large spaces?  
Because it focuses evaluations on promising regions, it typically finds good hyperparameters with far fewer function calls, which is critical when each evaluation is costly (e.g. training deep nets).
