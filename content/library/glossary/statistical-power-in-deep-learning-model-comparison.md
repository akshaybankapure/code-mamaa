---
title: Statistical power in deep learning model comparison
description: Learn how to compute the sample size needed to detect a 1 % accuracy gain in deep‑learning models across GPUs, including formulas, examples, and interview...
track: stats-experimentation
updated: 2026-12-14
review: flagged
---
Statistical power in deep learning model comparison is the probability that a hypothesis test will correctly reject the null hypothesis when a true 1 % accuracy improvement exists between two GPU‑trained models.  

## Explanation  
The required sample size n for a two‑sided test with significance level α and desired power 1‑β can be approximated by  

n = ((z_{1‑α/2} + z_{1‑β})^2 * σ^2) / δ^2  

where δ is the expected accuracy difference (0.01 for 1 %), σ^2 is the variance of the accuracy estimator, and z_p is the p‑quantile of the standard normal distribution.  
For binary classification, σ^2 can be estimated as p(1‑p) with p the baseline accuracy.  

Because deep‑learning experiments often use cross‑validation or bootstrap estimates, the effective variance may be larger; a common practice is to inflate σ^2 by a factor of 1.5–2 to account for model‑selection bias.  

## Example  
Suppose a baseline model achieves 90 % accuracy (p = 0.90).  
σ^2 = 0.9 * 0.1 = 0.09.  
For α = 0.05 (z_{0.975} = 1.96) and power 0.8 (z_{0.8} = 0.84),  

n = ((1.96 + 0.84)^2 * 0.09) / 0.01^2  
  ≈ (7.84 * 0.09) / 0.0001  
  = 7056  

Thus about 7 000 validation samples are needed per GPU to detect a 1 % gain with 80 % power.  
A quick Python check:

```python
import math
z_alpha = 1.96
z_beta  = 0.84
sigma2  = 0.9 * 0.1
delta   = 0.01
n = ((z_alpha + z_beta)**2 * sigma2) / delta**2
print(int(n))
```

## Why it matters in interviews  
Interviewers often ask how you would design a fair comparison between GPU‑accelerated models. Demonstrating knowledge of power analysis shows you understand the trade‑off between statistical confidence and experiment cost. It also signals awareness of over‑optimisation pitfalls and the need for proper sample‑size planning.  

## Related terms  
- Effect size – the magnitude of the difference being tested; here 1 % accuracy.  
- Statistical significance testing in model comparison – hypothesis tests that assess whether observed differences are unlikely under the null.  
- Permutation tests for performance evaluation – non‑parametric alternatives that shuffle labels to build a null distribution.  
- Bootstrapping confidence intervals for AUC – resampling technique to estimate uncertainty of area‑under‑curve metrics.  
- Multiple‑comparison correction in model selection – adjustments (e.g., Bonferroni) when testing several models simultaneously.  

## Frequently asked questions  
### How does cross‑validation affect the required sample size?  
Cross‑validation reduces variance but introduces dependence between folds. A conservative approach inflates the variance estimate or uses nested CV, which effectively increases the required n.  

### Can I use a one‑sided test to save samples?  
If you have a strong prior that the new GPU will only improve performance, a one‑sided test halves the critical value z_{1‑α}, reducing n modestly. However, this assumption must be justified.  

### What if the baseline accuracy is much higher than 90 %?  
Higher accuracy reduces σ^2, which lowers the required sample size. For example, with p = 0.98, σ^2 = 0.0196, yielding n ≈ 1540 for the same parameters.
