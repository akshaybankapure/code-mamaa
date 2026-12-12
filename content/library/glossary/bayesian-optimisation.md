---
title: Bayesian optimisation for hyperparameter tuning
description: Learn how Bayesian optimisation uses surrogate models and acquisition functions to efficiently tune hyperparameters, with practical examples and interview...
track: ml-system-design
updated: 2026-12-12
review: flagged
---
Bayesian optimisation (BO) is a sequential model‑based optimisation technique that treats the objective function as a black‑box and builds a probabilistic surrogate (often a Gaussian process) to guide sampling of hyperparameter settings. The surrogate predicts both mean performance and uncertainty, which an acquisition function uses to decide the next evaluation point, balancing exploration and exploitation.  

## Explanation  
BO iteratively updates a surrogate model p(f|D) where f is the unknown objective and D the observed evaluations. A common surrogate is a Gaussian process with mean μ(x) and covariance k(x,x'). The acquisition function a(x) maps the surrogate’s predictions to an acquisition score; the next point is chosen by x_{t+1} = argmax_x a(x).  

Typical acquisition functions include:  
- Expected Improvement (EI): a_EI(x) = E[max(0, f_best - f(x))].  
- Upper Confidence Bound (UCB): a_UCB(x) = μ(x) + κ σ(x).  
- Probability of Improvement (PI): a_PI(x) = Φ((f_best - μ(x))/σ(x)).  

Surrogate choice matters: Gaussian processes scale as O(n^3) in data points n; for high‑dimensional or large‑budget problems, tree‑based models like random forests or Bayesian neural networks are used.  

## Example  
Suppose we tune a transformer’s learning rate λ and weight‑decay α over a validation set.  

```python
import numpy as np
from skopt import gp_minimize

def objective(params):
    lr, wd = params
    # train model and return validation loss (mock)
    return 0.5 + 0.1*np.sin(lr*10) + 0.05*np.log(wd+1)

res = gp_minimize(objective, dimensions=[(1e-5,1e-1),(1e-6,1e-2)],
                  acq_func="EI", n_calls=15, random_state=42)
print(res.x, res.fun)
```

The Gaussian process surrogate predicts mean and variance over the 2‑D space; EI selects points that are likely to improve the current best loss.  

## Why it matters in interviews  
Interviewers probe understanding of sample‑efficient optimisation, surrogate modelling, and acquisition trade‑offs. Demonstrating knowledge of when to use Gaussian processes versus tree‑based surrogates, and how acquisition functions influence exploration, shows depth in ML system design.  

## Related terms  
- **Gaussian Process** – non‑parametric Bayesian model for continuous functions.  
- **Expected Improvement** – acquisition that favours points with high expected gain over current best.  
- **Upper Confidence Bound** – acquisition that trades mean and uncertainty via a scaling factor.  
- **Bayesian Neural Network** – neural network with weight distributions, used as a surrogate in high‑dimensional BO.  
- **Hyperparameter Search Space** – the domain over which BO explores, often log‑scaled.  
- **Sequential Model‑Based Optimisation** – umbrella term including BO, SMAC, and TPE.  

## Frequently asked questions  
### What is the role of the surrogate model in Bayesian optimisation?  
The surrogate approximates the expensive objective function, providing predictions of mean performance and uncertainty that guide the acquisition function.  

### How does Expected Improvement differ from Probability of Improvement?  
EI integrates the magnitude of improvement, weighting large gains more heavily, whereas PI only considers the chance of any improvement, regardless of size.  

### When should I choose a Gaussian process over a random forest as a surrogate?  
Use a Gaussian process for low‑dimensional, smooth problems where uncertainty estimates are reliable; switch to a random forest or Bayesian neural network when dimensionality is high or the objective is noisy.
