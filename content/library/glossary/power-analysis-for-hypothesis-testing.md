---
title: Power analysis for hypothesis testing
description: Learn how statistical power, effect size, and sample size calculations underpin A/B test design, with formulas, examples, and interview relevance
track: stats-experimentation
updated: 2026-12-13
review: flagged
---
Statistical power is the probability that a hypothesis test will correctly reject a false null hypothesis. Effect size quantifies the magnitude of a treatment effect, while sample size determines how many observations are needed to achieve a desired power at a given significance level.  

## Explanation  
Power depends on the chosen significance level α, the effect size δ, and the sample size n. For a two‑sided z‑test, the formula is  
`power = Φ( (|δ|√n / σ) - z_(1-α/2) ) + Φ( -( |δ|√n / σ) - z_(1-α/2) )`,  
where Φ is the standard normal CDF, σ is the population standard deviation, and z_(1-α/2) is the critical value.  
In practice, power is often estimated via simulation or lookup tables. Effect size can be expressed as Cohen’s d for continuous outcomes or as odds ratios for binary outcomes.  

## Example  
Suppose an A/B test compares two conversion rates: 5% vs. 5.5%.  
- Effect size (Cohen’s d) ≈ 0.5% / √(0.05·0.95) ≈ 0.054.  
- Desired power = 0.8, α = 0.05.  
Using a standard sample‑size calculator for proportions, we find n ≈ 15,000 users per variant.  
```python
from statsmodels.stats.power import NormalIndPower, GofChisquarePower
effect_size = 0.054
analysis = NormalIndPower()
sample_size = analysis.solve_power(effect_size=effect_size, power=0.8, alpha=0.05, ratio=1)
print(sample_size)  # ≈ 15000
```  

## Why it matters in interviews  
Interviewers often ask how you determine the size of an experiment or interpret a non‑significant result. Demonstrating a solid grasp of power, effect size, and sample‑size calculations shows you can design statistically robust A/B tests and avoid costly under‑powered studies.  

## Related terms  
- **Statistical significance** – the p‑value threshold for rejecting the null hypothesis.  
- **Type I error** – false positive rate, controlled by α.  
- **Type II error** – false negative rate, inversely related to power.  
- **Confidence interval** – range that likely contains the true effect size.  
- **Multiple‑comparison correction** – adjustments like Bonferroni to control family‑wise error.  

## Frequently asked questions  
### What is the difference between effect size and statistical significance?  
Effect size measures the practical magnitude of a difference; statistical significance indicates whether that difference is unlikely to have arisen by chance given the sample size.  

### How do I choose an effect size for power calculations?  
Use domain knowledge or prior studies to estimate a minimally interesting difference; for A/B tests, business impact often guides this choice.  

### Can I increase power by lowering α?  
No, lowering α reduces power for a fixed sample size. To increase power, increase n or accept a larger effect size.
