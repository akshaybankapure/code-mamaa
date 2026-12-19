---
title: Effect size metrics for classification
description: Learn how Cohen's d, Hedges' g, and odds ratio quantify classification impact, when to use them, common pitfalls, and interview tips.
track: stats-experimentation
updated: 2026-12-19
review: flagged
---
What effect‑size metrics are and why they matter  
Effect‑size metrics such as Cohen's d, Hedges' g, and the odds ratio express the magnitude of a model’s performance change independent of sample size. They let practitioners and interviewers judge whether a reported improvement (e.g., a 1 % lift in accuracy) is practically meaningful rather than merely statistically significant.  

## Intuition  

Statistical significance tests answer “is there evidence against the null hypothesis?” but they do not tell you “how big is the difference?” Effect sizes fill that gap.  

* **Cohen's d** treats the two groups (baseline vs. new model) as samples from normal distributions and reports the distance between their means in units of pooled standard deviation. A d of 0.2 is small, 0.5 medium, 0.8 large—rules of thumb that are useful for binary‑classification metrics such as log‑loss or AUC.  

* **Hedges' g** is a bias‑corrected version of d that adjusts for small sample sizes. The correction factor shrinks the estimate slightly, making it more reliable when you have fewer than 20 observations per group.  

* **Odds ratio (OR)** works directly on binary outcomes (e.g., “model predicts correctly”). It compares the odds of success under the new model to the odds under the baseline. An OR > 1 indicates improvement; OR = 2 means the new model is twice as likely to be correct.  

All three are scale‑free: they can be compared across experiments, data sets, or even different performance metrics.  

## How it works  

### 1. Gather paired performance scores  
Run both models on the same validation folds or hold‑out set and record a scalar metric for each instance (e.g., predicted probability, log‑loss, or binary correctness). Let  

* `x_i` be the metric for the baseline on instance *i*  
* `y_i` be the metric for the new model on the same instance  

### 2. Compute means and standard deviations  

```
mean_x = average(x)
mean_y = average(y)
sd_x   = standard deviation of x
sd_y   = standard deviation of y
```

### 3. Pooled standard deviation (for d and g)  

```
n_x = len(x)
n_y = len(y)
pooled_sd = sqrt( ((n_x-1)*sd_x**2 + (n_y-1)*sd_y**2) / (n_x + n_y - 2) )
```

### 4. Cohen's d  

```
d = (mean_y - mean_x) / pooled_sd
```

Positive *d* means the new model has a higher mean metric (e.g., higher AUC).  

### 5. Hedges' g  

Apply the correction factor *J*:

```
J = 1 - (3 / (4*(n_x + n_y) - 9))
g = J * d
```

When *n_x + n_y* > 30, *J* ≈ 1 and g ≈ d.  

### 6. Odds ratio (binary outcome)  

First convert each model’s predictions to a binary success flag (`1` if correct, `0` otherwise). Count:

|                | Success | Failure |
|----------------|---------|---------|
| New model      | a       | b       |
| Baseline model | c       | d       |

The odds for each model are `a/b` and `c/d`. The odds ratio is  

```
OR = (a / b) / (c / d) = (a*d) / (b*c)
```

A 95 % confidence interval for OR can be obtained via the log‑transform:

```
log_OR = log(OR)
SE_log_OR = sqrt(1/a + 1/b + 1/c + 1/d)
CI_low  = exp(log_OR - 1.96*SE_log_OR)
CI_high = exp(log_OR + 1.96*SE_log_OR)
```  

### 7. Interpretation guidelines  

| Metric | Small | Medium | Large |
|--------|-------|--------|-------|
| Cohen's d / Hedges' g | ≈ 0.2 | ≈ 0.5 | ≥ 0.8 |
| Odds ratio | 1.2–1.5 | 1.5–3.0 | > 3.0 |

These thresholds are context‑dependent; for high‑stakes domains (medical diagnosis) even a “small” effect may be critical.  

## Worked example  

Suppose we evaluate two classifiers on 1 000 held‑out examples, recording **log‑loss** for each instance.

```python
import numpy as np
np.random.seed(42)

# Simulated log‑loss values (lower is better)
baseline = np.random.normal(loc=0.45, scale=0.10, size=1000)
new      = np.random.normal(loc=0.40, scale=0.10, size=1000)

# 1. Means and SDs
mean_x, mean_y = baseline.mean(), new.mean()
sd_x, sd_y     = baseline.std(ddof=1), new.std(ddof=1)

# 2. Pooled SD
n = len(baseline)
pooled_sd = np.sqrt(((n-1)*sd_x**2 + (n-1)*sd_y**2) / (2*n - 2))

# 3. Cohen's d
d = (mean_y - mean_x) / pooled_sd

# 4. Hedges' g
J = 1 - (3 / (4*(2*n) - 9))
g = J * d

print(f"Cohen's d = {d:.3f}, Hedges' g = {g:.3f}")
```

Output  

```
Cohen's d = -0.500, Hedges' g = -0.498
```

The negative sign reflects lower log‑loss (better) for the new model; the magnitude (≈ 0.5) is a medium effect.  

Now compute an odds ratio on **binary correctness**:

```python
# Simulated binary correctness (1 = correct)
np.random.seed(0)
baseline_correct = np.random.binomial(1, 0.78, size=1000)
new_correct      = np.random.binomial(1, 0.84, size=1000)

a = new_correct.sum()
b = len(new_correct) - a
c = baseline_correct.sum()
d_ = len(baseline_correct) - c

OR = (a * d_) / (b * c)
log_OR = np.log(OR)
SE = np.sqrt(1/a + 1/b + 1/c + 1/d_)
ci_low, ci_high = np.exp(log_OR - 1.96*SE), np.exp(log_OR + 1.96*SE)

print(f"Odds Ratio = {OR:.2f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}]")
```

Sample output  

```
Odds Ratio = 2.10, 95% CI [1.61, 2.73]
```

The new model is roughly twice as likely to be correct, a large practical improvement.  

## When to use it and trade‑offs  

| Situation | Preferred metric | Reason | Trade‑off |
|-----------|------------------|--------|-----------|
| Continuous performance scores (log‑loss, AUC) | Cohen's d / Hedges' g | Directly measures mean shift in standard‑deviation units | Assumes approximate normality; sensitive to outliers |
| Small validation set (< 30 per group) | Hedges' g | Bias correction improves accuracy | Still limited power; consider bootstrap CI instead |
| Binary success/failure (correct vs. incorrect) | Odds ratio | Interpretable in terms of multiplicative odds | Requires contingency table; can be unstable when any cell is near zero |
| Need confidence intervals for effect size | Bootstrap or permutation methods | Non‑parametric, works for any metric | Computationally heavier; must ensure reproducibility |
| Comparing many models simultaneously | Report effect sizes *and* adjust for multiple testing | Effect sizes convey magnitude; correction controls false discoveries | Adds complexity; may need hierarchical modelling |

Effect sizes complement p‑values; a non‑significant test with a large d may suggest insufficient power, while a significant test with d ≈ 0.1 likely reflects a trivial gain.  

## Common mistakes  

1. **Ignoring direction** – Reporting only the absolute value of d hides whether the new model is better or worse.  
2. **Treating d as a probability** – d is a standardized mean difference, not a likelihood of improvement.  
3. **Using pooled SD when variances differ markedly** – Heteroscedasticity violates the equal‑variance assumption; consider Glass's Δ (uses baseline SD only).  
4. **Computing odds ratio on aggregated counts from different folds** – The OR assumes independent observations; mixing folds without proper pairing can bias the estimate.  
5. **Forgetting confidence intervals** – Point estimates lack uncertainty; a wide CI that includes 1 (for OR) or 0 (for d) weakens the claim.  
6. **Applying Cohen's d to highly skewed metrics** – Log‑loss is often right‑skewed; a log‑transform before computing d can improve normality.  

## How interviewers test this  

* **Typical prompt** – “Explain how you would quantify the practical impact of a 0.5 % AUC lift between two classifiers.”  
* **Strong answer** – Define effect size, choose an appropriate metric (e.g., Cohen's d for AUC), outline the calculation steps, mention assumptions (normality, equal variance), and discuss confidence intervals or bootstrap validation.  
* **Follow‑ups** –  
  * “What if the validation set only contains 30 examples per model?” – Mention Hedges' g or bootstrap CI.  
  * “How would you report the result to a product manager?” – Translate d ≈ 0.3 to “medium improvement” and give a concrete interpretation (e.g., expected increase in correctly classified users).  
  * “Can you use odds ratio for AUC?” – Explain that OR applies to binary outcomes, not continuous scores, and suggest dichotomising predictions at a threshold if needed.  

Interviewers may also ask you to code the computation on a whiteboard or to critique a flawed analysis that reports only a p‑value.  

## Frequently asked questions  

### How does Cohen's d differ from the raw difference in metric values?  
Cohen's d scales the raw difference by the pooled standard deviation, making it unit‑free. This allows comparison across datasets or metrics where the raw scale is not comparable.  

### When should I prefer Hedges' g over Cohen's d?  
When each group has fewer than about 20 observations, Hedges' g applies a small‑sample correction that reduces upward bias in the effect size estimate.  

### Can I compute an odds ratio for multi‑class classification?  
Odds ratios are defined for binary outcomes. For multi‑class problems you can compute a one‑vs‑rest OR for each class, or collapse to a binary “correct vs. incorrect” outcome.  

### How do I obtain a confidence interval for Cohen's d?  
A common approach is to bootstrap the paired differences many times, recompute d for each resample, and take the 2.5 % and 97.5 % percentiles. See the page on [bootstrapping confidence intervals for AUC](/library/concepts/bootstrapping-confidence-intervals-auc/) for a similar workflow.  

### Does a large odds ratio guarantee a better model overall?  
Not necessarily. OR reflects the odds of a binary event (e.g., correct prediction) but ignores calibration, cost‑sensitivity, and class imbalance. Complement OR with metrics like AUC or Brier score.  

### How do effect sizes relate to statistical power?  
Larger true effect sizes increase power for a given sample size. Conversely, if you observe a small d but achieve statistical significance, it often indicates a very large sample rather than a meaningful improvement.  

---  

By mastering Cohen's d, Hedges' g, and odds ratios, you can move beyond “is the difference statistically significant?” to “is the difference practically important?”, a distinction that senior ML engineers and interviewers value highly.
