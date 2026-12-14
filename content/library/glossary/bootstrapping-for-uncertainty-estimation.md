---
title: Bootstrapping for uncertainty estimation
description: Learn how to use bootstrap resampling of model predictions to construct prediction intervals for regression, with formulas, code, and interview relevance
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Bootstrapping for uncertainty estimation is a non‑parametric technique that repeatedly resamples a model’s predictions to estimate the variability of the prediction, producing prediction intervals that reflect model uncertainty.  

## Explanation  
The core idea is to draw, with replacement, a new set of training‑data pairs from the training set, retrain the model on each resample, and record the resulting predictions for a test point. Repeating this B times yields a distribution of predictions \(\{\hat{y}_b\}_{b=1}^B\). The 2.5th and 97.5th percentiles of this distribution form a 95 % prediction interval:  
\(PI_{95} = [\text{quantile}_{0.025}(\hat{y}), \text{quantile}_{0.975}(\hat{y})]\).  
If the model is deterministic (e.g., linear regression), the bootstrap can be applied directly to the residuals instead of retraining: \(\hat{y}^*_b = \hat{y} + r^*_b\), where \(r^*_b\) is a resampled residual.  

The bootstrap assumes that the training data is representative of the population; it does not rely on asymptotic normality or parametric error distributions, making it suitable for complex models like random forests or neural nets.  

## Example  
Suppose a linear regression model predicts house price from square footage. On a validation set of 100 houses, the model outputs predictions \(\hat{y}\).  
```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

X_val, y_val = ...  # validation features and targets
model = LinearRegression().fit(X_val, y_val)

B = 1000
preds = np.zeros(B)
for b in range(B):
    X_b, y_b = resample(X_val, y_val, replace=True)
    model_b = LinearRegression().fit(X_b, y_b)
    preds[b] = model_b.predict([[2000]])  # test house of 2000 sqft

lower, upper = np.percentile(preds, [2.5, 97.5])
print(f"95% PI: {lower:.2f} – {upper:.2f}")
```
The interval reflects both model variance and data noise.  

## Why it matters in interviews  
Interviewers often ask how to quantify predictive uncertainty for regression tasks. Demonstrating bootstrap intervals shows mastery of non‑parametric inference and an understanding that prediction intervals differ from confidence intervals on parameters. It also signals awareness of model validation best practices, linking to concepts like [A/B testing interview questions and answers](/library/interview-questions/ab-testing-interview-questions/) and [Statistical significance testing in model comparison](/library/concepts/statistical-significance-testing-model-comparison/).  

## Related terms  
- **Prediction interval** – range in which future observations are expected to fall.  
- **Confidence interval** – range for a model parameter estimate.  
- **Residual bootstrap** – resampling residuals instead of data points.  
- **Cross‑validation** – alternative resampling for model selection.  
- **Monte‑Carlo simulation** – explicit sampling of model outputs.  

## Frequently asked questions  
### What is the difference between a bootstrap prediction interval and a parametric one?  
A bootstrap interval relies only on the empirical distribution of predictions, making no distributional assumptions, whereas a parametric interval assumes, for example, normality of errors and uses analytic formulas.  

### How many bootstrap iterations are sufficient?  
Typical practice uses 1 000–10 000 resamples; convergence can be checked by monitoring the interval width or percentile stability.  

### Can bootstrapping be used with deep neural nets?  
Yes, but retraining the network for each resample is computationally expensive. Alternatives include resampling the training data and using dropout at inference time to approximate a Bayesian posterior distribution.
