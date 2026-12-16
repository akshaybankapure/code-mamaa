---
title: Bayesian model averaging for ensemble uncertainty
description: Learn how Bayesian model averaging weights models by posterior probabilities, improving ensemble uncertainty estimation over simple voting
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Bayesian model averaging (BMA) assigns each candidate model a weight equal to its posterior probability given the data, then averages predictions using those weights. This yields a predictive distribution that reflects model uncertainty rather than treating all models equally.  

## Explanation  
BMA starts from Bayes’ theorem:  
posterior_k = prior_k * likelihood_k / evidence  
where `likelihood_k` is the probability of the data under model k and `evidence` normalises across all models. The predictive distribution for a new input x is  
P(y|x, D) = Σ_k posterior_k * P_k(y|x).  
Thus models that explain the data better receive higher influence. Unlike majority voting, which ignores model confidence, BMA integrates over model space, providing calibrated uncertainty estimates.  

## Example  
Suppose two classifiers predict a binary outcome.  
| Model | Prior | Likelihood | Posterior | Prediction (prob of class 1) |
|-------|-------|------------|-----------|------------------------------|
| A | 0.5 | 0.8 | 0.571 | 0.7 |
| B | 0.5 | 0.6 | 0.429 | 0.4 |  

Posterior weights: A≈0.571, B≈0.429 (normalised to sum 1).  
BMA prediction: 0.571*0.7 + 0.429*0.4 ≈ 0.571.  
A simple majority vote would pick class 1 if both predict it, ignoring the weaker evidence from B.  

```python
import numpy as np
weights = np.array([0.5714, 0.4286])
probs = np.array([0.7, 0.4])
bma_pred = np.dot(weights, probs)
print(bma_pred)  # 0.5714
```  

## Why it matters in interviews  
Interviewers test understanding of uncertainty quantification; BMA demonstrates a principled way to combine models. Knowing how to compute posterior weights and interpret the resulting predictive distribution shows depth in Bayesian reasoning and practical ensemble design.  

## Related terms  
- **Posterior probability** – probability of a model given the data.  
- **Likelihood** – probability of the data under a specific model.  
- **Evidence** – marginal likelihood, normalising constant across models.  
- **Ensemble voting** – simple majority or weighted vote without Bayesian weighting.  
- **Calibration** – alignment of predicted probabilities with observed frequencies.  
- **Model uncertainty** – variability in predictions due to model choice.  

## Frequently asked questions  
### How does BMA differ from stacking?  
Stacking trains a meta‑learner on model outputs, whereas BMA averages predictions using Bayesian posteriors, requiring no additional training.  

### What priors are typically used?  
Uniform priors are common when no prior preference exists; domain knowledge can inform informative priors.  

### Can BMA handle many models efficiently?  
Exact BMA scales poorly with model count; approximations like variational inference or Monte‑Carlo sampling are used in practice.
