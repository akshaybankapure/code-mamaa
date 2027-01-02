---
title: A/B Testing for Model Updates
description: Learn how to design, run, and analyse A/B tests for model updates, covering intuition, mechanics, examples, trade‑offs and interview prep.
track: mlops
updated: 2026-12-19
review: passed
---
What an A/B test does for a machine‑learning model is compare a new version (variant B) against the current production model (control A) on live traffic. It provides statistically sound evidence that the change improves—or harms—key business metrics, making safe roll‑outs a core practice in MLOps.  

## Intuition  

Imagine a web service that predicts click‑through‑rate (CTR) for recommended items. Deploying a new model without measuring its real‑world impact is risky: offline metrics may not reflect changes in user behaviour, data drift, or latency effects. An A/B test treats the two models as two “treatments” applied to randomly sampled users. By observing the outcome metric (e.g., revenue per 1000 impressions) for each group, we can estimate the causal effect of the model change while controlling for confounders through randomisation.  

The key idea is that the observed difference in the metric between the two randomised groups provides an unbiased estimate of the true performance lift, assuming the random split equalises all other factors. Randomisation also enables the use of classical hypothesis testing to decide whether the observed lift is unlikely to be due to chance.  

## How it works  

1. **Define success metric** – Choose a primary business KPI that the model is expected to influence (CTR, conversion rate, latency, cost). Secondary metrics help detect regressions.  

2. **Determine sample size** – Use power analysis to compute the minimum number of impressions \(N\) per variant needed to detect a target lift \(\delta\) with significance level \(\alpha\) (commonly 0.05) and power \(1-\beta\) (commonly 0.8).  
   The approximate formula for a proportion metric is  

   `N = (Z_{1-α/2} * sqrt(2 * p̄ * (1-p̄)) + Z_{1-β} * sqrt(p1*(1-p1) + p2*(1-p2)))^2 / (p2 - p1)^2`  

   where \(p̄ = (p1 + p2)/2\) is the average of the control and variant rates, and \(p1\) and \(p2\) are the expected rates for control and variant.  

3. **Random assignment** – Route each incoming request to either control or variant with probability 0.5 (or another pre‑specified allocation). The routing logic should be stateless or stored in a low‑latency feature store to guarantee reproducibility.  

4. **Collect outcomes** – Log the metric for each request together with the bucket identifier. Ensure the logging pipeline is reliable; missing data biases the estimate.  

5. **Compute lift** – For a binary metric, the sample proportion for each bucket is  

   `p̂_A = successes_A / N_A`  
   `p̂_B = successes_B / N_B`  

   The absolute lift is \(\Delta = p̂_B - p̂_A\). Relative lift is \(\Delta / p̂_A\).  

6. **Statistical test** – Use a two‑sample z‑test for proportions or a t‑test for continuous metrics. The test statistic for proportions is  

   `z = (p̂_B - p̂_A) / sqrt(p̂_pool * (1 - p̂_pool) * (1/N_A + 1/N_B))`  

   where `p̂_pool = (successes_A + successes_B) / (N_A + N_B)`.  

   Compare `|z|` to the critical value `Z_{1-α/2}`. If `|z|` exceeds the threshold, reject the null hypothesis of no difference.  

7. **Confidence interval** – A 95 % CI for the lift is  

   `Δ ± Z_{1-α/2} * sqrt(p̂_A*(1-p̂_A)/N_A + p̂_B*(1-p̂_B)/N_B)`  

   This quantifies practical significance.  

8. **Decision** – If the lift is statistically significant **and** meets a pre‑agreed practical threshold (e.g., ≥ 1 % increase in revenue), promote the variant. Otherwise, roll back or iterate.  

9. **Post‑mortem** – Record the experiment in a model versioning system, update the model registry, and add a model card documenting the test conditions.  

## Worked example  

Suppose a recommendation engine currently yields a CTR of 4.2 % (baseline). A new model is expected to improve CTR by 0.3 % absolute (≈ 7 % relative). We target 80 % power at \(\alpha=0.05\).  

```python
import math
from scipy.stats import norm

# baseline and target
p0 = 0.042          # control CTR
delta = 0.003       # expected absolute lift
p1 = p0 + delta     # variant CTR

alpha = 0.05
beta = 0.2          # power 0.8

z_alpha = norm.ppf(1 - alpha/2)
z_beta = norm.ppf(1 - beta)

# pooled variance approximation
pooled = (p0 + p1) / 2
var = pooled * (1 - pooled)

# sample size per bucket
N = ((z_alpha * math.sqrt(2*var) + z_beta * math.sqrt(p0*(1-p0) + p1*(1-p1)))**2) / (delta**2)
print(f"Required impressions per bucket ≈ {int(N)}")
```

Output: `Required impressions per bucket ≈ 72000`.  

We run the test for one week, collect 230 k impressions per bucket, and observe:

| Bucket | Impressions | Clicks | CTR |
|--------|-------------|--------|-----|
| Control (A) | 230 000 | 9 660 | 4.20 % |
| Variant (B) | 230 000 | 9 950 | 4.33 % |

Compute lift and z‑score:

```python
import math
import numpy as np
from scipy.stats import norm

N_A = N_B = 230_000
p_A = 9660 / N_A
p_B = 9950 / N_B
delta_hat = p_B - p_A

p_pool = (9660 + 9950) / (N_A + N_B)
se = math.sqrt(p_pool * (1 - p_pool) * (2 / N_A))
z = delta_hat / se
p_value = 2 * (1 - norm.cdf(abs(z)))

print(f"Δ = {delta_hat:.4%}, z = {z:.2f}, p = {p_value:.4f}")
```

Result: `Δ = 0.13 %, z = 2.11, p = 0.0345`.  

The lift is statistically significant (p < 0.05) and exceeds the practical threshold of 0.1 % absolute, so the new model is promoted.  

## When to use it and trade‑offs  

| Situation | Use A/B test | Reason to avoid |
|-----------|--------------|-----------------|
| High‑traffic online service with stable traffic | ✅ | |
| Low‑traffic batch scoring pipeline | ❌ | Sample size may be infeasible; consider offline simulation or bootstrapping |
| Metric strongly affected by seasonality | ✅ with stratified randomisation | Otherwise confounding may bias results |
| Need immediate feedback on latency impact | ✅ if logging includes latency | If latency varies per bucket, separate latency‑specific test |
| Regulatory environment requiring audit trail | ✅ (record in model registry) | None; A/B provides audit evidence |

Trade‑offs:  
* **Statistical power vs exposure** – Larger sample gives tighter confidence but delays decision.  
* **User experience consistency** – Random routing can expose some users to a worse model; mitigate with small allocation or canary phases.  
* **Operational complexity** – Requires reliable traffic splitter, logging, and experiment tracking; integrates with CI/CD pipelines and monitoring systems.  

## Common mistakes  

* **Neglecting randomisation** – Using rule‑based split (e.g., by user ID range) can introduce hidden bias.  
* **Peeking at results** – Stopping the test early inflates Type I error; use pre‑registered analysis plan or sequential testing methods.  
* **Ignoring multiple‑testing correction** – Running many concurrent experiments raises false‑positive risk; apply Bonferroni or false discovery rate control.  
* **Mismatched metric definitions** – Computing CTR on logged impressions but measuring revenue on purchases creates inconsistency.  
* **Insufficient logging** – Dropped events or delayed logs distort denominator counts, leading to biased lift estimates.  

## How interviewers test this  

* **Typical question**: “Explain how you would validate a new recommendation model before full rollout.”  
  *Strong answer* outlines: offline validation, followed by an A/B test with random traffic allocation, defines primary metric, describes sample‑size calculation, hypothesis test, decision rule, and post‑mortem documentation.  
* **Follow‑up**: “What if the test shows a statistically significant lift but the business impact is negligible?” – Discuss practical significance, confidence intervals, and cost‑benefit analysis.  
* **Scenario**: “Your traffic is low; how would you still evaluate the model?” – Mention alternative designs (offline simulation, bootstrapped confidence, Bayesian A/B with informative priors).  
* **Tooling**: Expect references to experiment tracking platforms, model registries, and integration with CI/CD pipelines for automated rollout.  

## Frequently asked questions  

### How do I choose the primary metric?  
Select the metric most directly tied to the product goal the model influences (e.g., CTR for ranking, latency for real‑time inference). Ensure it is reliably logged and not easily gamed by the model.  

### Can I run multiple A/B tests on the same traffic?  
Yes, but use mutually exclusive buckets or hierarchical designs to avoid interference. Apply multiple‑testing corrections to control the overall false‑positive rate.  

### What if the control and variant groups show different traffic patterns?  
That indicates a failure of randomisation. Diagnose the splitter, check for caching or routing bugs, and re‑run the experiment after fixing the issue.  

### How do I handle non‑binary metrics like revenue?  
Treat them as continuous outcomes and use a two‑sample t‑test (or Welch’s t‑test if variances differ). Verify the normality assumption or use non‑parametric bootstrap confidence intervals.  

### Is Bayesian A/B testing better than frequentist?  
Bayesian methods provide a posterior distribution of the lift, which can be more intuitive for decision‑making and allow early stopping with controlled risk. However, they require specifying priors and may be less familiar to stakeholders.  

---  

Integrating A/B testing into the MLOps pipeline—linking experiment metadata to the model registry, automating rollout via CI/CD, and monitoring post‑deployment performance—closes the loop between development and production, ensuring that every model update delivers measurable value.
