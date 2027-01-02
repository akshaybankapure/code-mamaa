---
title: Bayesian A/B Testing vs Frequentist A/B Testing
description: Learn how to compare Bayesian and frequentist A/B testing in interviews, with key concepts, sample questions, model answers, and red‑flags to watch for.
track: stats-experimentation
updated: 2026-12-29
review: flagged
---
Bayesian and frequentist A/B testing questions appear for senior data scientists, ML engineers and experimentation leads. Interview depth ranges from basic definitions to designing adaptive experiments and debugging posterior updates. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.  

## What interviewers are looking for  

- Clear distinction between probability of a hypothesis (Bayesian) and long‑run error rates (frequentist).  
- Ability to write and update a posterior for conversion‑rate differences using conjugate priors.  
- Understanding of decision thresholds: credible intervals vs p‑values, and how business risk maps to each.  
- Practical experience with sequential monitoring, stopping rules, and controlling false‑positive inflation.  
- Awareness of interpretability concerns and how to communicate results to non‑technical stakeholders.  

## Interview questions and answers  

### 1. What is the fundamental philosophical difference between Bayesian and frequentist A/B testing?  
**Answer:** A Bayesian test treats the conversion rate of each variant as a random variable with a prior distribution; inference is the posterior probability that one variant outperforms the other. A frequentist test treats the rates as fixed but unknown, and evaluates the probability of observing data as extreme as ours under the null hypothesis, yielding a p‑value. The Bayesian result is directly interpretable as “there is a X % chance variant B is better,” whereas the frequentist result is “if the null were true, we would see data this extreme only Y % of the time.”  
**Follow-up:** How does this difference affect the way you set success criteria for a rollout?  

### 2. Write the posterior distribution for the conversion rate of a variant assuming a Beta(α,β) prior and Binomial observations.  
**Answer:** With `k` successes out of `n` trials, the likelihood is `Binomial(n,θ)`. The conjugate prior is `Beta(α,β)`. The posterior is `Beta(α + k, β + n – k)`. This closed form lets us update the belief after each batch of traffic without recomputing the full likelihood.  
**Follow-up:** How would you choose α and β for a new experiment with no historical data?  

### 3. Explain how you would compute the probability that variant B is better than variant A using their posteriors.  
**Answer:** Sample `M` draws from each posterior: `θ_A ~ Beta(α_A,β_A)`, `θ_B ~ Beta(α_B,β_B)`. Estimate `P(θ_B > θ_A) ≈ (1/M) Σ I(θ_B^{(m)} > θ_A^{(m)})`. With enough draws (e.g., 10 000) the Monte‑Carlo estimate converges. This probability is the Bayesian analogue of a p‑value but has a direct decision meaning.  
**Follow-up:** What Monte‑Carlo variance reduction technique could improve this estimate?  

### 4. A frequentist analyst reports a p‑value of 0.04 for a lift of 2 %. What are the limitations of acting on this result?  
**Answer:** The p‑value does not quantify the magnitude of the lift nor the probability that the lift is real. It is sensitive to sample size; a large experiment can produce a tiny p‑value for a negligible effect. Moreover, repeated looks at the data inflate the Type I error unless a sequential correction is applied. Decision makers may misinterpret “p < 0.05” as “the lift is guaranteed,” which is incorrect.  
**Follow-up:** How would you adjust the analysis if the test was monitored daily?  

### 5. Describe a stopping rule for a Bayesian A/B test that controls the probability of a false positive at 5 %.  
**Answer:** Define a decision threshold `γ` such that you stop and declare B better when `P(θ_B > θ_A) > γ`. Choose `γ` by simulation: run many null experiments (no true lift) and find the smallest `γ` where the proportion of runs that cross the threshold is ≤ 0.05. This yields a calibrated “Bayes factor” threshold that directly controls the false‑positive rate.  
**Follow-up:** How does this approach compare to the frequentist α‑spending function in sequential testing?  

### 6. In practice, why might a team prefer a frequentist test despite the interpretability advantages of Bayesian methods?  
**Answer:** Frequentist tests are entrenched in many product analytics platforms, have well‑documented sample‑size formulas, and do not require specifying priors, which can be controversial. Regulatory environments sometimes mandate p‑values. Also, frequentist confidence intervals are asymptotically equivalent to Bayesian credible intervals with non‑informative priors, so the practical difference can be small for large samples.  
**Follow-up:** Give an example where an informative prior would materially change the decision.  

### 7. You observe a lift of 1.5 % with a 95 % confidence interval of [‑0.2 %, 3.2 %]. How would you explain this to a product manager?  
**Answer:** The interval means that, under repeated sampling, 95 % of such intervals would contain the true lift. Because the interval includes zero, we cannot rule out no effect at the 5 % significance level. We would recommend either collecting more data to narrow the interval or running a Bayesian analysis with a weakly informative prior to obtain a posterior probability of benefit, which may be more actionable.  
**Follow-up:** Which internal resource could help you compute a Bayesian credible interval quickly?  

### 8. Implement a simple Python function that updates a Beta prior with new successes and failures and returns the posterior mean.  
**Answer:**  

```python
def update_beta(alpha, beta, successes, trials):
    """Return posterior mean after observing `successes` out of `trials`."""
    post_alpha = alpha + successes
    post_beta = beta + trials - successes
    return post_alpha / (post_alpha + post_beta)

# Example: prior Beta(1,1) (uniform), 30 successes / 1000 trials
print(update_beta(1, 1, 30, 1000))  # 0.0309
```  

The function uses the conjugate update rule and the posterior mean `α/(α+β)`.  
**Follow-up:** How would you extend this to handle multiple interim updates without re‑reading the raw data?  

### 9. A/B test data are collected in daily batches. Explain how you would perform a Bayesian sequential analysis while keeping the false‑positive rate bounded.  
**Answer:** After each batch, update the Beta posteriors and recompute `P(θ_B > θ_A)`. Use a pre‑computed threshold `γ` from simulation (see Q5) that guarantees ≤ 5 % false positives under the null, regardless of the number of looks. This is analogous to an α‑spending function but operates on posterior probabilities. Optionally, apply a “burn‑in” period before the first look to reduce early volatility.  
**Follow-up:** What diagnostic would you monitor to ensure the prior remains appropriate as data accumulate?  

### 10. Compare the interpretability of a 95 % credible interval to a 95 % confidence interval in the context of A/B testing.  
**Answer:** A 95 % credible interval states that, given the observed data and prior, there is a 95 % probability that the true lift lies within the interval. A 95 % confidence interval states that, over infinite repetitions of the experiment, 95 % of such intervals would contain the true lift. The credible interval aligns with how stakeholders naturally think about uncertainty, while the confidence interval is a property of the long‑run sampling process and can be misinterpreted as a probability statement about the parameter.  
**Follow-up:** When might a confidence interval be preferred despite its less intuitive wording?  

### 11. How does the choice of prior affect the posterior when the observed lift is small and sample size is modest?  
**Answer:** With limited data, the prior contributes a non‑negligible portion of the posterior mass. An informative prior that expects a positive lift will pull the posterior upward, potentially leading to a higher `P(θ_B > θ_A)`. Conversely, a skeptical prior (e.g., centered at zero with small variance) will shrink the posterior toward no effect, reducing the probability of declaring a win. Sensitivity analysis—re‑running the test with alternative priors—is essential to assess robustness.  
**Follow-up:** Describe a systematic way to perform such sensitivity analysis.  

### 12. Design a Bayesian A/B testing framework that can handle multiple variants (A/B/C…) while controlling the family‑wise error rate.  
**Answer:** Use a Dirichlet‑Multinomial model: each variant’s conversion rate follows a Beta prior, and the vector of rates follows a Dirichlet prior. After observing counts, update to a Dirichlet posterior. Compute pairwise probabilities `P(θ_i > θ_j)` for all i ≠ j. To control family‑wise error, apply a Bayesian hierarchical prior that shrinks extreme estimates toward the group mean, or use a Bonferroni‑adjusted threshold on the pairwise probabilities (e.g., require `P > 1 – α/k` where k is the number of comparisons).  
**Follow-up:** How would you extend this to a continuous metric like revenue per user?  

### 13. A/B test results show a statistically significant lift, but the lift disappears when you stratify by device type. What could be happening, and how would you investigate?  
**Answer:** This suggests an interaction effect: the overall lift is driven by one segment (e.g., mobile) while another segment shows no effect or a negative effect. I would run separate Bayesian analyses per segment, compute posterior probabilities for each, and then perform a hierarchical model that shares information across segments while allowing different lifts. Checking for Simpson’s paradox and verifying randomisation balance across devices are also important.  
**Follow-up:** Which internal page explains hierarchical modeling for uncertainty estimation?  

### 14. Explain how you would use bootstrapping to validate the results of a Bayesian A/B test.  
**Answer:** Draw `B` bootstrap resamples of the observed data, recompute the posterior for each resample, and record the posterior mean or `P(θ_B > θ_A)`. The distribution of these bootstrap posteriors provides an empirical check on the stability of the Bayesian estimate and can be used to construct a bootstrap confidence interval for the posterior probability. This hybrid approach helps assess sensitivity to sampling variability without relying on asymptotic approximations.  
**Follow-up:** What is a potential drawback of bootstrapping in a Bayesian context?  

### 15. Senior‑level: Propose a real‑time decision system that combines Bayesian updating with business‑level cost‑benefit analysis to automate variant rollout. Outline the components and data flow.  
**Answer:** The system consists of (1) a streaming ingestion layer that aggregates conversions and exposures per variant, (2) a Bayesian updater that maintains Beta posteriors in a stateful store, (3) a decision engine that computes `P(θ_B > θ_A)` and the expected incremental revenue `E[ΔR] = ΔCVR * avg_revenue_per_user`. The engine compares `E[ΔR]` against a pre‑defined cost threshold (e.g., risk of cannibalisation) and a calibrated probability threshold `γ`. If both criteria are met, a rollout flag is emitted to the feature‑flag service. Monitoring includes drift detection on conversion rates and periodic re‑evaluation of the prior based on recent experiments.  
**Follow-up:** How would you incorporate a sequential testing correction to avoid premature rollouts?  

## Red flags in answers  

- Claiming that a p‑value is the probability that the null hypothesis is true.  
- Stating that Bayesian methods “never need a sample‑size calculation.”  
- Ignoring the impact of multiple looks or multiple variants on Type I error.  
- Providing formulas without mentioning the conjugate prior assumption (Beta‑Binomial).  
- Suggesting that a single posterior draw is sufficient for decision making.  
- Over‑relying on vague “informative priors” without describing how they are chosen or validated.  
- Dismissing frequentist confidence intervals as useless rather than explaining contexts where they are appropriate.
