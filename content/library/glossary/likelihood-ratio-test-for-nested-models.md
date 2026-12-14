---
title: Likelihood‑ratio test for nested models
description: Learn how to compare nested GLMs with deviance differences, chi‑square tests, and practical code for model selection in interviews.
track: stats-experimentation
updated: 2026-12-14
review: passed
---
A likelihood‑ratio test (LRT) compares a full model that includes all candidate predictors with a reduced model that omits one or more of them. The test statistic is twice the difference in log‑likelihoods, which follows a chi‑square distribution with degrees of freedom equal to the number of omitted parameters.  

## Explanation  
The deviance of a GLM is defined as `D = -2 * (loglik_full - loglik_saturated)`. For nested models, the difference in deviance is  
`ΔD = 2 * (loglik_full - loglik_reduced)`.  
This `ΔD` is asymptotically chi‑square distributed: `ΔD ~ χ²(df)` where `df` is the difference in the number of estimated parameters. A small p‑value indicates that the reduced model fits significantly worse than the full model, justifying the inclusion of the omitted predictors.  

The LRT is equivalent to testing the null hypothesis that the coefficients of the omitted variables are zero. Because the models are nested, the likelihood ratio is monotonic in the deviance, so the test is straightforward to compute from standard GLM outputs.  

## Example  
```python
import statsmodels.api as sm
import numpy as np

X_full = sm.add_constant(np.column_stack([np.random.randn(100), np.random.randn(100)]))
X_red = sm.add_constant(X_full[:, :2])  # drop second predictor
y = np.random.binomial(1, 0.5, 100)

full = sm.Logit(y, X_full).fit(disp=False)
red  = sm.Logit(y, X_red).fit(disp=False)

deviance_diff = 2 * (full.llf - red.llf)
p_value = sm.stats.chisqprob(deviance_diff, df=1)
print(f'Deviance diff: {deviance_diff:.2f}, p‑value: {p_value:.3f}')
```
If `p_value < 0.05`, the second predictor significantly improves the model.  

## Why it matters in interviews  
Interviewers expect candidates to explain how to formally test feature importance and justify model complexity. Demonstrating knowledge of deviance, chi‑square asymptotics, and practical implementation shows mastery of statistical inference in GLMs.  

## Related terms  
- **Deviance** – twice the log‑likelihood difference between a saturated and a fitted model.  
- **Likelihood ratio** – the ratio of maximised likelihoods of two models.  
- **Chi‑square test** – assesses goodness‑of‑fit or independence, used here for nested model comparison.  
- **Nested cross‑validation** – a procedure for unbiased hyperparameter tuning; see /library/concepts/nested-cross-validation-hyperparameter-tuning/.  
- **Multiple‑comparison correction** – adjusts p‑values when many features are tested; see /library/concepts/multiple-comparison-correction-model-selection/.  

## Frequently asked questions  
### What assumptions underlie the chi‑square approximation?  
The LRT relies on large‑sample asymptotics; the sample size should be sufficient for the chi‑square distribution to approximate the exact distribution of the deviance.  

### Can I use the LRT for non‑GLM models?  
The test is specific to likelihood‑based models. For non‑likelihood models, alternative criteria such as AIC or BIC are more appropriate.  

### How does the LRT differ from AIC comparison?  
AIC penalises model complexity directly (2k), whereas the LRT tests whether the added parameters significantly improve fit; AIC may select a simpler model even if the LRT is significant.
