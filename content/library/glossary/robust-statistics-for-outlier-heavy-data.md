---
title: Robust statistics for outlier‑heavy data
description: Learn how median absolute deviation and Huber loss mitigate outliers in training, with formulas, examples, and interview relevance.
track: stats-experimentation
updated: 2026-12-15
review: passed
---
Robust statistics provide tools that reduce the influence of extreme observations on model estimates. Two common techniques are the median absolute deviation (MAD), a scale estimator, and Huber loss, a hybrid loss function that blends squared and absolute errors.

## Explanation  
The median absolute deviation is defined as  
mad = median(|x_i – median(x)|)  
for a sample x_1,…,x_n. It is a robust estimate of scale; multiplying by 1.4826 gives an asymptotically unbiased estimate of the standard deviation for normal data. MAD ignores the tails, so a few large outliers do not inflate the spread.

Huber loss introduces a threshold δ that controls the transition from quadratic to linear behaviour:  
L_δ(r) = { 0.5*r^2          if |r| ≤ δ  
           δ*(|r| - 0.5*δ) if |r| > δ }  
where r = y - ŷ. For small residuals the loss is least‑squares, preserving efficiency; for large residuals it becomes linear, limiting the impact of outliers on gradients.

## Example  
```python
import numpy as np
from sklearn.linear_model import HuberRegressor

# Data with an outlier
X = np.arange(10).reshape(-1,1)
y = np.array([1,2,3,4,5,6,7,8,9,100])  # 100 is an outlier

# Ordinary least squares
from sklearn.linear_model import LinearRegression
ols = LinearRegression().fit(X, y)
print("OLS coef:", ols.coef_[0])  # ≈ 5.9

# Huber regression
huber = HuberRegressor(epsilon=1.35).fit(X, y)
print("Huber coef:", huber.coef_[0])  # ≈ 1.0
```
The OLS coefficient is skewed by the outlier, whereas Huber regression remains close to the true slope.

## Why it matters in interviews  
Interviewers often ask how to handle noisy data or outliers. Demonstrating knowledge of MAD shows understanding of robust scale estimation, while Huber loss illustrates a practical, differentiable approach to reduce outlier influence during optimisation. Both concepts connect to model diagnostics and loss function choice, key topics in ML engineering interviews.

## Related terms  
- **Trimmed mean** – average after removing extreme percentiles.  
- **Quantile regression** – estimates conditional quantiles, robust to outliers.  
- **RANSAC** – iterative fitting that rejects outliers.  
- **M‑estimator** – general class of robust estimators, of which Huber is a member.  
- **Leverage points** – observations with extreme predictor values that can unduly influence fits.  
- **Influence function** – measures sensitivity of an estimator to infinitesimal contamination.

## Frequently asked questions  
### What is the advantage of MAD over standard deviation?  
MAD is less sensitive to extreme values because it uses the median, not the mean. It provides a more reliable scale estimate when the data contain outliers or are heavy‑tailed.  

### How do you choose the delta parameter in Huber loss?  
Delta is typically set to a multiple of an estimate of the residual scale (e.g., 1.35 × MAD). A smaller delta makes the loss more robust but less efficient for Gaussian noise; a larger delta approaches ordinary least squares.  

### Can Huber loss be used for classification?  
Huber loss is primarily for regression. For classification, robust alternatives include logistic loss with label smoothing or hinge loss variants, but the concept of limiting the influence of extreme residuals remains applicable.
