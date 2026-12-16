---
title: Statistical significance vs practical significance
description: Understand how a low p‑value can still mean a negligible effect size, why this matters in ML interviews, and how to interpret both metrics
track: stats-experimentation
updated: 2026-12-14
review: passed
---
A p‑value measures the probability of observing data at least as extreme as the sample if the null hypothesis is true. Effect size quantifies the magnitude of the difference or association, independent of sample size.  
## Explanation  
A small p‑value (e.g., <0.05) indicates that the observed difference is unlikely under the null, but it does not convey how large the difference is. Effect size metrics such as Cohen’s d, odds ratio, or risk difference provide a measure of practical impact; however, risk difference is not scale‑free. For two means, Cohen’s d = (mean₁ – mean₂) / pooled_std.  
In hypothesis testing, the null hypothesis often states “no effect” (Δ=0). A statistically significant result (p<0.05) rejects this null, but the estimated Δ may still be tiny relative to business or scientific relevance.  
## Example  
Suppose an A/B test compares click‑through rates: control 2.00 % vs variant 2.0653 %. With 1 000 000 users per group, the p‑value is 0.001, but the risk difference is only 0.0653 %. Cohen’s h ≈ 0.02, a negligible effect.  
```python
import numpy as np
from scipy.stats import norm

# synthetic data
n = 1_000_000
p0, p1 = 0.02, 0.020653
diff = p1 - p0
se = np.sqrt(p0*(1-p0)/n + p1*(1-p1)/n)
z = diff / se
p_value = 2 * (1 - norm.cdf(abs(z)))
print(p_value)  # ~0.001
```
## Why it matters in interviews  
Interviewers often ask for p‑values to gauge statistical rigor. A candidate who only reports a p‑value may miss the practical relevance of the finding. Demonstrating awareness of effect size shows a deeper understanding of statistical inference and its application to real‑world ML problems.  
## Related terms  
- **Statistical significance** – Rejection of the null hypothesis based on p‑value.  
- **Practical significance** – Magnitude of effect that matters in context.  
- **Confidence interval** – Range of plausible values for an estimate.  
- **Power** – Probability of correctly rejecting a false null.  
- **Multiple‑comparison correction** – Adjusting p‑values when testing many hypotheses.  
- **Bootstrap confidence intervals** – Non‑parametric estimation of variability.  
## Frequently asked questions  
### What is the difference between a p‑value and a confidence interval?  
A p‑value tests a null hypothesis; a confidence interval estimates the parameter’s range. Both convey uncertainty but in different ways.  
### Can a large effect size still have a high p‑value?  
Yes, if the sample size is very small or data are noisy, the estimate may be imprecise, yielding a non‑significant p‑value despite a large true effect.  
### How should I report both metrics in a model comparison?  
Present the p‑value for hypothesis testing and an effect size (e.g., Cohen’s d or odds ratio) with its confidence interval to convey both statistical and practical significance.
