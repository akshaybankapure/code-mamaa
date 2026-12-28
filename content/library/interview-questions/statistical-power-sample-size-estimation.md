---
title: Statistical Power and Sample Size Estimation
description: Learn how to compute statistical power and required sample size, answer interview questions, spot red flags, and apply formulas in real ML experiments.
track: stats-experimentation
updated: 2026-12-28
review: flagged
---
Statistical power and sample‑size estimation appear in interviews for data scientists, ML engineers, and senior experiment leads. Junior roles may need to state the basic formula, while senior candidates are expected to design power analyses for complex models and critique assumptions. Use this page to rehearse concise answers, understand what interviewers probe, and recognise common pitfalls.

## What interviewers are looking for
- Clear definition of statistical power and its relationship to Type II error.  
- Ability to write and manipulate the generic power‑sample‑size formula for z‑tests, t‑tests, proportion tests, and regression.  
- Understanding of effect size, variance, significance level (α), and how each influences required N.  
- Practical skill in using analytical approximations or simulation (e.g., Monte‑Carlo) to verify calculations.  
- Awareness of design considerations: multiple testing, sequential looks, and real‑world constraints (cost, data availability).  

## Interview questions and answers

### 1. What is statistical power and why does it matter in A/B testing?
**Answer:** Statistical power is the probability of rejecting the null hypothesis when the true effect equals a specified alternative, i.e., `1 – β` where β is the Type II error rate. In A/B testing it quantifies the chance of detecting a meaningful lift (e.g., a 2 % conversion increase) given the sample size, α, and variance. High power reduces the risk of deploying a change that actually improves the metric but is missed due to insufficient data.  
**Follow‑up:** How would you choose an appropriate power level for a production experiment?

### 2. Write the sample‑size formula for a two‑sided z‑test of a difference in proportions.
**Answer:** For proportions p₁ and p₂, with pooled estimate p̄ = (p₁ + p₂)/2, the required N per group is  
`N = [ (z_{1‑α/2} * sqrt(2 p̄ (1‑p̄)) + z_{1‑β} * sqrt(p₁ (1‑p₁) + p₂ (1‑p₂)) )² ] / (p₁ – p₂)²`.  
The formula combines the critical value for the significance level (α) and the desired power (β).  
**Follow‑up:** How does the formula change if you use a continuity correction?

### 3. Explain the role of effect size in power calculations and give an example for a regression coefficient.
**Answer:** Effect size quantifies the magnitude of the true effect independent of sample size; it determines how far the alternative hypothesis lies from the null. In linear regression, a common effect size is `f² = R² / (1‑R²)`. For testing a single coefficient β, the non‑centrality parameter is `λ = (β / SE(β))²`. If we expect β = 0.05 and the residual variance yields SE = 0.02, then λ = (0.05/0.02)² = 6.25, which feeds into the non‑central t distribution to compute power. Larger β or smaller SE (i.e., larger effect size) reduces the required N.  
**Follow‑up:** Where can you find a concise reference for power analysis in regression?  

### 4. How would you estimate the sample size needed to achieve 80 % power for detecting a 0.1 AUC improvement in a binary classifier?
**Answer:** First translate the AUC difference into a standardized effect size, such as Cohen’s d for the Mann‑Whitney statistic: `d = (ΔAUC) * sqrt(12)`. With ΔAUC = 0.1, d ≈ 0.346. Then use the two‑sample t‑test formula with `z_{1‑α/2}` for α = 0.05 and `z_{1‑β}` for β = 0.2, yielding `N ≈ 2 * ( (z_{1‑α/2}+z_{1‑β}) / d )²`. Plugging numbers gives roughly 2 * (1.96+0.84)² / 0.346² ≈ 2 * 7.84 / 0.119 ≈ 132 per class. See also [Sample‑size calculation for binary classification](/library/concepts/sample-size-binary-classification/).  
**Follow‑up:** How would you adjust the calculation for a highly imbalanced dataset?

### 5. A colleague reports a power of 0.6 for a planned experiment but the effect size was estimated from a pilot with only 30 samples. What concerns would you raise?
**Answer:** The pilot’s small N yields a noisy effect‑size estimate, inflating uncertainty. Power computed from a point estimate may be overly optimistic; a confidence interval around the effect size should be propagated to obtain a range of plausible power values. Additionally, the pilot may suffer from selection bias or different variance structure, violating the assumption that the pilot reflects the full experiment. A safer approach is to perform a sensitivity analysis across plausible effect sizes or use a Bayesian power calculation that incorporates prior uncertainty.  
**Follow‑up:** How could you use Monte‑Carlo simulation to assess robustness of the power estimate?

### 6. Describe how multiple‑comparison correction impacts required sample size in a factorial experiment with three factors.
**Answer:** Testing multiple hypotheses inflates the family‑wise error rate. Controlling it with a Bonferroni correction divides α by the number of tests (k). Since the critical z value `z_{1‑α/(2k)}` grows, the term `z_{1‑α/(2k)}` in the sample‑size formula increases, leading to a larger N. For three factors with main effects and interactions (k ≈ 7 tests), α_eff = 0.05/7 ≈ 0.0071, so `z_{1‑α/2}` rises from 1.96 to about 2.70, roughly a 30 % increase in required N. See [Multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/).  
**Follow‑up:** What alternative correction methods could reduce the sample‑size penalty?

### 7. You are designing a sequential A/B test with interim looks after 25 %, 50 %, and 75 % of the data. How does this affect power calculations?
**Answer:** Interim analyses introduce a “spending” of α across looks, which reduces the α allocated to the final test. Using an α‑spending function (e.g., O’Brien‑Fleming), the critical boundaries are stricter early on and approach the conventional `z_{1‑α/2}` at the final look. To maintain overall power, the total sample size must be increased slightly (often 5‑10 % depending on the number of looks). The calculation can be performed with group‑sequential design formulas or software that solves for N given the desired overall power and spending schedule.  
**Follow‑up:** Which glossary entry explains the underlying theory?  

### 8. Provide a Python snippet that estimates required N for a two‑sample t‑test using the `statsmodels.stats.power` module.
**Answer:** 
```python
from statsmodels.stats.power import TTestIndPower

effect = 0.5          # Cohen's d
alpha = 0.05
power = 0.8
analysis = TTestIndPower()
n_per_group = analysis.solve_power(effect_size=effect,
                                   alpha=alpha,
                                   power=power,
                                   alternative='two-sided')
print(f"Samples per group: {int(n_per_group)}")
```
The function internally computes the non‑central t distribution and returns the smallest integer N that satisfies the power requirement.  
**Follow‑up:** How would you modify the code for an unequal‑variance (Welch) test?

### 9. In a regression setting with many correlated predictors, why might a naïve power analysis underestimate required N, and what remedy would you suggest?
**Answer:** Correlation among predictors inflates the variance of coefficient estimates (variance inflation factor). A naïve analysis that assumes orthogonal predictors uses the residual variance alone, leading to an optimistic SE and thus lower N. To correct, compute the design matrix’s eigenvalues or VIFs and adjust the non‑centrality parameter: `λ = (β / (SE * sqrt(VIF)))²`. Alternatively, perform a simulation that draws correlated X from a multivariate normal with the observed covariance, fits the model repeatedly, and records the empirical power. See [Power analysis for regression models](/library/concepts/power-analysis-regression-models/).  
**Follow‑up:** How does ridge regularisation affect the power calculation?

### 10. A product team wants to detect a 5 % lift in click‑through rate (CTR) with 90 % power, but the baseline CTR is 0.2 %. Explain why the required sample size is huge and propose a practical alternative.
**Answer:** With a low baseline, the variance of the proportion is `p(1‑p) ≈ 0.2 % * 99.8 % ≈ 0.0016`. The absolute lift (0.05 * 0.2 % = 0.01 %) is tiny relative to the standard error, so the effect size `d = Δ / sqrt(p(1‑p))` is about 0.01 / sqrt(0.0016) ≈ 0.25, a small Cohen’s h. Plugging into the proportion sample‑size formula with `z_{1‑α/2}=1.96` and `z_{1‑β}=1.28` yields N on the order of millions per arm. A practical alternative is to aggregate over a longer time window, use a more sensitive metric (e.g., revenue per impression), or employ a Bayesian A/B test that can stop early when the posterior probability of a lift exceeds a threshold.  
**Follow‑up:** How would you incorporate a Bayesian stopping rule into the experiment design?

### 11. How do you perform a power analysis for a non‑parametric Mann‑Whitney test when the underlying distribution is unknown?
**Answer:** Approximate the Mann‑Whitney test by a two‑sample t‑test on the rank‑transformed data, using the same effect‑size definition `d = (μ₁‑μ₂) / σ`. Alternatively, use Monte‑Carlo simulation: generate synthetic data from plausible distributions (e.g., normal, log‑normal), compute the Mann‑Whitney statistic for many replicates, and estimate the proportion of replicates where the p‑value < α. Adjust N until the empirical power reaches the target. This approach avoids reliance on asymptotic normality, which may be inaccurate for small samples.  
**Follow‑up:** Which glossary entry covers the theory behind non‑parametric power analysis?

### 12. A senior engineer suggests using the same sample size for all variants in a multi‑armed bandit experiment. Critique this recommendation.
**Answer:** In a bandit setting, allocation is adaptive; early rounds allocate more traffic to promising arms, reducing the effective sample size for under‑explored arms. Using a fixed N ignores the sequential nature and may waste budget on poor arms or under‑power the detection of small differences. A proper design specifies a minimum exploration budget (e.g., ε‑greedy or Thompson sampling with a prior) and computes the expected number of pulls needed to achieve a given posterior probability of superiority. Power analysis must therefore be framed in terms of posterior credible intervals rather than fixed‑sample hypothesis tests.  
**Follow‑up:** Which interview question page discusses Bayesian A/B testing vs frequentist?  

### 13. Explain how bootstrapping can be used to validate a sample‑size calculation for a classification metric such as AUC.
**Answer:** After estimating the required N analytically, draw B bootstrap samples of size N from a large historical dataset, compute the AUC for each, and then perform a two‑sample test (e.g., paired t) between the baseline and the hypothesised improvement. The proportion of bootstrap replicates where the test rejects H₀ approximates empirical power. This validates the analytical assumption about variance and distribution of the AUC estimator. See [Bootstrapping confidence intervals for AUC](/library/concepts/bootstrapping-confidence-intervals-auc/).  
**Follow‑up:** What are the limitations of bootstrap‑based power estimates in highly imbalanced data?

## Red flags in answers
- Stating that “power = 0.8 is always good” without linking to effect size, cost, or domain relevance.  
- Ignoring the impact of multiple testing or sequential looks, leading to under‑estimated sample sizes.  
- Providing the formula for a one‑sample test when the question concerns two independent groups.  
- Claiming that a larger α always reduces required N without noting the trade‑off with Type I error.  
- Suggesting to increase power by “collecting more data” without discussing feasibility, diminishing returns, or alternative metrics.  
- Mixing up Cohen’s d, h, and f² without clarifying which applies to proportions, means, or regression.  
- Over‑reliance on software defaults (e.g., `statsmodels`) without understanding the underlying assumptions (normality, equal variance).  
- Failing to mention that effect‑size estimates from pilots are noisy and should be treated probabilistically.
