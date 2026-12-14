---
title: Instrumental variable regression in ML
description: Learn how instrumental variable regression addresses endogeneity in predictive models, its assumptions, and interview relevance.
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Instrumental variable (IV) regression estimates causal effects when a predictor is correlated with the error term, violating ordinary least squares (OLS) assumptions. An IV is a variable that influences the endogenous predictor but has no direct effect on the outcome except through that predictor.  

## Explanation  
IV regression proceeds in two stages. First, the endogenous variable \(X\) is regressed on the instrument \(Z\) and exogenous covariates \(W\):  
\[
X = \beta_0 + \beta_1 Z + \gamma W + v.
\]  
Second, the outcome \(Y\) is regressed on the predicted values \(\hat{X}\) and \(W\):  
\[
Y = \alpha_0 + \alpha_1 \hat{X} + \delta W + u.
\]  
The key assumptions are:  
1. **Relevance** – \(Z\) is correlated with \(X\) (\(\beta_1 \neq 0\)).  
2. **Exclusion** – \(Z\) affects \(Y\) only through \(X\) (no direct path).  
3. **Independence** – \(Z\) is independent of the error term \(u\).  

When these hold, the two‑stage least squares (2SLS) estimator of \(\alpha_1\) is consistent, unlike OLS which would be biased.  

## Example  
Suppose we want to estimate the effect of hours studied (\(X\)) on exam score (\(Y\)). Attendance (\(Z\)) is a good instrument: it influences study hours but does not directly affect the score except via studying.  

```python
import numpy as np
import statsmodels.api as sm

# synthetic data
np.random.seed(0)
n = 200
Z = np.random.binomial(1, 0.5, n)          # attendance indicator
X = 2*Z + np.random.normal(0, 1, n)        # study hours
Y = 3*X + np.random.normal(0, 1, n)        # exam score

# 2SLS
model_stage1 = sm.OLS(X, sm.add_constant(Z)).fit()
X_hat = model_stage1.fittedvalues
model_stage2 = sm.OLS(Y, sm.add_constant(X_hat)).fit()
print(model_stage2.params)
```

The coefficient on \(\hat{X}\) approximates the causal effect of study hours on score.  

## Why it matters in interviews  
Interviewers often ask how to handle endogeneity or omitted variable bias in predictive models. Demonstrating knowledge of IV regression shows understanding of causal inference beyond correlation. It also signals familiarity with two‑stage estimation, instrument selection, and the importance of the relevance and exclusion restrictions.  

## Related terms  
- **Endogeneity** – correlation between a predictor and the error term.  
- **Two‑Stage Least Squares (2SLS)** – the standard estimation method for IV models.  
- **Exclusion restriction** – the assumption that the instrument affects the outcome only through the endogenous variable.  
- **Relevance** – the instrument must be correlated with the endogenous predictor.  
- **Causal inference** – the broader field that uses IVs to estimate causal effects.  
- **Instrument strength** – measured by the F‑statistic of the first‑stage regression; weak instruments bias 2SLS.  

### Frequently asked questions  
#### What if the instrument is weak?  
A weak instrument yields a high variance estimator and can be biased towards OLS. Check the first‑stage F‑statistic; values below 10 suggest weakness.  

#### Can IV be used with non‑linear models?  
Yes, extensions like control‑function approaches or non‑parametric IV exist, but the basic two‑stage logic remains.  

#### How does IV relate to propensity score matching?  
Both aim to reduce bias from confounding. IV uses an external variable to isolate exogenous variation, whereas propensity matching balances covariates across treatment groups.
