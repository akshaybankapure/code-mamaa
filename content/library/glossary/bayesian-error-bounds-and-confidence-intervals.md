---
title: Bayesian error bounds and confidence intervals
description: Learn how Bayesian credible intervals differ from frequentist confidence intervals, why interviewers ask for derivations, and see a concrete example.
track: stats-experimentation
updated: 2026-12-13
review: passed
---
Bayesian credible intervals are probability statements about a parameter given observed data, while frequentist confidence intervals are long‑run coverage guarantees over repeated sampling.  
## Explanation  
In Bayesian inference a parameter θ has a posterior density p(θ|D) after observing data D. A 95 % credible interval [θ_L,θ_U] satisfies  
`∫_{θ_L}^{θ_U} p(θ|D) dθ = 0.95`.  
The interval contains the true θ with 95 % probability under the posterior.  
In contrast, a 95 % frequentist confidence interval is constructed so that if the experiment were repeated many times, 95 % of the intervals would cover the true θ. The interval itself is a random set, not a statement about θ.  
## Example  
Suppose we observe 8 successes out of 10 trials (Bernoulli).  
```python
import numpy as np
from scipy.stats import beta

# Prior: Beta(1,1) (uniform)
alpha_prior, beta_prior = 1, 1
# Likelihood: successes=8, failures=2
alpha_post = alpha_prior + 8
beta_post  = beta_prior + 2

# 95% credible interval
ci_lower, ci_upper = beta.ppf([0.025, 0.975], alpha_post, beta_post)
ci_lower, ci_upper
```
Result: `[0.48, 0.99]`.  
A frequentist 95 % confidence interval for a binomial proportion using Wilson’s method would be `[0.49, 0.94]`. The Bayesian interval is centred on the posterior mean 0.75, while the frequentist interval is centred on the sample proportion 0.8 but has a different shape due to the sampling distribution.  
## Why it matters in interviews  
Interviewers ask for derivations to test understanding of Bayesian updating, the role of priors, and the distinction between probability statements about parameters versus procedures. Demonstrating the ability to compute credible intervals shows competence in probabilistic reasoning, which is essential for tasks like Bayesian A/B testing or model averaging.  
## Related terms  
- **Posterior predictive distribution** – distribution of future observations given current data.  
- **Prior distribution** – initial belief about a parameter before seeing data.  
- **Bayesian model averaging** – weighting predictions by posterior model probabilities.  
- **Frequentist confidence interval** – interval with long‑run coverage, not a probability statement about θ.  
- **Monte‑Carlo simulation** – numerical method to approximate posterior integrals.  
- **Bootstrapping confidence intervals** – non‑parametric resampling to estimate interval width.  
## Frequently asked questions  
### What is the difference between a credible interval and a confidence interval?  
A credible interval gives the probability that the parameter lies within the interval given the data; a confidence interval guarantees that a procedure will produce intervals covering the true parameter 95 % of the time over repeated sampling.  
### How does the choice of prior affect a credible interval?  
A strong prior can shrink the interval toward prior beliefs, especially with limited data. With ample data the prior influence diminishes, and the interval converges to the frequentist estimate.  
### Why do interviewers ask for the derivation of a credible interval?  
They want to ensure you understand Bayesian updating, the role of the posterior, and how to compute quantiles from a posterior distribution—skills crucial for Bayesian experimentation and uncertainty quantification.
