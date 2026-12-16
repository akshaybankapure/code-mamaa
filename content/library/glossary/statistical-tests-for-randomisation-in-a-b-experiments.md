---
title: Statistical tests for randomisation in A/B experiments
description: Learn how to use chi‑square tests on demographic buckets to confirm random assignment in A/B experiments, with formulas, examples and interview relevance.
track: stats-experimentation
updated: 2026-12-14
review: passed
---
A chi‑square test checks whether observed counts in categorical buckets differ from counts expected under a null hypothesis of equal probability. In A/B experiments it validates that treatment and control groups are balanced across demographics.  

## Explanation  
The test statistic is  
chi2 = Σ (O_i – E_i)^2 / E_i,  
where O_i is the observed count in bucket *i* and E_i = n * p_i is the expected count under random assignment (p_i = 1 / number of buckets). The statistic follows a chi‑square distribution with  
**df = (r – 1) × (c – 1)**  
where *r* is the number of rows (groups) and *c* is the number of columns (categories). For a 2 × 2 table this gives 1 degree of freedom, as used in the example. A small p‑value indicates that the assignment is unlikely to be random.  

Chi‑square is appropriate when counts are ≥5 in each bucket; otherwise Fisher’s exact test or permutation tests may be preferable. It is a frequentist approach; Bayesian alternatives exist but are less common in industry A/B pipelines.  

## Example  
Suppose an experiment splits users into two groups (A and B) and records gender (Male, Female).  
| Gender | A | B | Total |
|--------|---|---|-------|
| Male   | 480 | 520 | 1000 |
| Female | 520 | 480 | 1000 |  
Total users = 2000, expected counts per group per gender = 500.  

Chi‑square = (480‑500)^2/500 + (520‑500)^2/500 + (520‑500)^2/500 + (480‑500)^2/500 = 4.  
With **1 degree of freedom** (because it is a 2 × 2 table), p ≈ 0.045, suggesting a marginal imbalance.  

```python
import numpy as np
from scipy.stats import chi2

observed = np.array([[480, 520], [520, 480]])
expected = np.full_like(observed, 500)
chi2_stat = ((observed - expected)**2 / expected).sum()
p_val = 1 - chi2.cdf(chi2_stat, df=1)
print(chi2_stat, p_val)
```  

## Why it matters in interviews  
Interviewers assess whether you understand the assumptions of A/B testing and can detect hidden biases. Demonstrating chi‑square usage shows you can validate randomisation, a prerequisite for credible causal inference. It also signals familiarity with statistical testing fundamentals that underpin many ML evaluation pipelines.  

## Related terms  
- **Permutation test** – non‑parametric alternative for small sample sizes.  
- **Multiple‑comparison correction** – adjusting p‑values when testing many buckets.  
- **Effect size** – quantifies practical significance beyond p‑values.  
- **Sample‑size calculation** – determines required users for adequate power.  
- **Power analysis** – evaluates probability of detecting a true imbalance.  
- **Propensity score matching** – balances covariates in observational studies.  

### Frequently asked questions  
#### What if bucket counts are below 5?  
Use Fisher’s exact test or a Monte‑Carlo simulation to approximate the null distribution.  

#### Can I test multiple demographics simultaneously?  
Yes, but apply a multiple‑comparison correction such as Bonferroni or Benjamini‑Hochberg to control the family‑wise error rate.  

#### Is chi‑square sensitive to sample size?  
Large samples can produce statistically significant but practically negligible differences; complement with effect size metrics.
