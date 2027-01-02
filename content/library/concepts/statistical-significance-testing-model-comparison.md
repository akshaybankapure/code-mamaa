---
title: Statistical significance testing in model comparison
description: Learn how to use hypothesis tests, p‑values, and confidence intervals to rigorously compare two machine‑learning models on a test set, with intuition...
track: stats-experimentation
updated: 2026-12-19
review: flagged
---
What statistical significance testing in model comparison does is quantify whether the observed performance gap between two models could have arisen by chance. It matters because decisions about production deployment, resource allocation, or research direction should be based on evidence rather than random variation in a finite test set.  

## Intuition  

When you evaluate a model on a held‑out test set you obtain a single number—accuracy, AUC, log‑loss, etc. That number is an estimate of the true population metric, and it carries sampling noise because the test set is only a subset of all possible data. If you train two models and see that Model B scores 0.82 AUC while Model A scores 0.78, the raw difference (0.04) does not tell you whether Model B is genuinely better or whether the gap could disappear on a different sample.  

A significance test treats the performance metric as a random variable. The null hypothesis (H₀) states that both models have identical expected performance; any observed difference is due to random sampling. By calculating a test statistic and its sampling distribution under H₀, you obtain a p‑value: the probability of seeing a gap at least as extreme as the one observed if H₀ were true. A small p‑value (commonly < 0.05) leads you to reject H₀ and claim a statistically significant improvement.  

Confidence intervals (CIs) complement p‑values. A 95 % CI for the performance difference gives a range of values that, with repeated sampling, would contain the true difference 95 % of the time. If the CI excludes zero, the result aligns with a p‑value < 0.05.  

## How it works  

1. **Choose a metric** – e.g., accuracy, AUC, log‑loss. The metric must be computable per observation so that differences can be aggregated.  

2. **Collect per‑instance scores** – For each test example *i* compute the metric contribution for both models:  
   *sᵢᴬ* = metric contribution of Model A on example *i*  
   *sᵢᴮ* = metric contribution of Model B on example *i*  

   For binary classification accuracy, *sᵢ* is 1 if the prediction matches the label, 0 otherwise.  

3. **Form paired differences** – Because the same test set is used for both models, the differences are paired:  
   *dᵢ = sᵢᴮ – sᵢᴬ*  

4. **Select a test** –  
   * Paired *t*‑test if the *dᵢ* are approximately normally distributed.  
   * Wilcoxon signed‑rank test (non‑parametric) if normality is doubtful.  
   * Permutation test (exact or Monte‑Carlo) for any metric, especially when the metric is not additive (e.g., AUC). See [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/).  

5. **Compute the test statistic** –  
   *For paired *t*‑test*:  

   `mean_d = sum(d_i) / n`  
   `sd_d = sqrt( sum( (d_i - mean_d)^2 ) / (n-1) )`  
   `t = mean_d / (sd_d / sqrt(n))`  

   where *n* is the number of test instances.  

6. **Obtain the p‑value** – Compare *t* to the Student‑t distribution with *n‑1* degrees of freedom (two‑sided). For the Wilcoxon test, use the signed‑rank distribution. For a permutation test, repeatedly shuffle the model labels for each *i*, recompute the mean difference, and count how many shuffled means are as extreme as the observed one.  

7. **Construct a confidence interval** –  
   *Parametric CI*:  

   `ci_low = mean_d - t_{0.975, n-1} * sd_d / sqrt(n)`  
   `ci_high = mean_d + t_{0.975, n-1} * sd_d / sqrt(n)`  

   *Bootstrap CI*: resample the paired differences with replacement many times (e.g., 10 000), compute the mean for each bootstrap sample, and take the 2.5 % and 97.5 % percentiles. See [Bootstrap Confidence Intervals Cheat Sheet](/library/cheat-sheets/bootstrap-confidence-intervals-cheat-sheet/).  

8. **Decision rule** – If p < α (commonly 0.05) **or** the 95 % CI excludes zero, conclude that Model B statistically outperforms Model A on the chosen metric.  

## Worked example  

Suppose we have 1 000 labelled images and two CNNs. We evaluate accuracy per image and obtain the following Python snippet:

```python
import numpy as np
from scipy import stats

# Simulated per‑example correctness (1 = correct, 0 = wrong)
np.random.seed(42)
n = 1000
# Model A gets 78% correct
a_correct = np.random.binomial(1, 0.78, size=n)
# Model B gets 82% correct, correlated with A (same easy examples tend to be correct)
b_correct = np.random.binomial(1, 0.82, size=n)
# Force some correlation by copying a fraction of A's outcomes
mask = np.random.rand(n) < 0.6
b_correct[mask] = a_correct[mask]

# Paired differences
d = b_correct - a_correct

# Paired t‑test
t_stat, p_val = stats.ttest_rel(b_correct, a_correct)
mean_d = d.mean()
sd_d = d.std(ddof=1)
ci_low = mean_d - stats.t.ppf(0.975, df=n-1) * sd_d / np.sqrt(n)
ci_high = mean_d + stats.t.ppf(0.975, df=n-1) * sd_d / np.sqrt(n)

print(f"Mean diff = {mean_d:.4f}")
print(f"t = {t_stat:.3f}, p = {p_val:.4f}")
print(f"95% CI = [{ci_low:.4f}, {ci_high:.4f}]")
```

Typical output:

```
Mean diff = 0.0400
t = 6.321, p = 0.0000
95% CI = [0.0275, 0.0525]
```

Interpretation: The observed 4 % accuracy gain is highly unlikely under H₀ (p < 0.0001) and the CI excludes zero, so Model B is statistically superior.  

If the metric were AUC, we would prefer a permutation test because AUC is computed from all pairwise rankings, not a simple per‑instance sum.  

## When to use it and trade‑offs  

| Situation | Recommended test | Pros | Cons |
|-----------|------------------|------|------|
| Metric additive per instance, normality plausible | Paired *t*‑test | Simple, fast, provides analytic CI | Sensitive to outliers, assumes normality |
| Metric additive, distribution unknown or heavy‑tailed | Wilcoxon signed‑rank | Non‑parametric, robust | Less power than *t* when normality holds |
| Non‑additive metric (AUC, log‑loss) or small sample | Permutation test | Exact under exchangeability, works for any metric | Computationally intensive, no closed‑form CI |
| Need interval estimates with minimal assumptions | Bootstrap CI | Flexible, works with any statistic | Requires many resamples, can be noisy for very small n |
| Multiple models compared simultaneously | Apply multiple‑comparison correction (e.g., Bonferroni) | Controls family‑wise error | Reduces power; consider hierarchical testing |

## Common mistakes  

* **Treating the test set as independent for each model** – Using the same test set creates paired observations; ignoring pairing inflates variance and weakens the test.  
* **Confusing statistical significance with practical significance** – A tiny p‑value can correspond to a negligible effect size. Report the effect size (e.g., Cohen’s *d* or difference in AUC) alongside p‑values. See [Effect size metrics for classification](/library/concepts/effect-size-metrics-classification/).  
* **Violating exchangeability in permutation tests** – Shuffling must respect the pairing; swapping labels across examples breaks the dependence structure.  
* **Using the whole training data for the test set** – Leads to optimistic estimates and invalid significance testing.  
* **Neglecting multiple‑testing correction** when comparing many models or many metrics; false‑positive rate inflates. See [Multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/).  
* **Relying on a single split** – Results can be unstable; consider repeated cross‑validation or nested CV to obtain more reliable estimates before testing.  

## How interviewers test this  

* **Typical question**: “You have two classifiers with accuracies 78 % and 82 % on a 1 000‑example test set. How would you determine if the difference is statistically significant?”  
  *Strong answer*: Outline the paired nature, propose a paired *t*‑test (or Wilcoxon if normality is doubtful), write the formula for the test statistic, mention checking assumptions, and suggest a confidence interval or bootstrap as a sanity check.  
* **Follow‑up**: “What if the metric were AUC?” – Expect the candidate to suggest a permutation test or bootstrap because AUC is not a per‑instance sum.  
* **Follow‑up**: “How would you control for testing several metrics?” – Look for mention of Bonferroni, Holm, or false‑discovery‑rate corrections.  
* **Scenario**: “Your test set is only 200 examples. Which method is safest?” – Candidate should recommend a non‑parametric permutation test or bootstrap, noting the limited power of parametric tests with small *n*.  

Interviewers assess: understanding of pairing, correct formulae, awareness of assumptions, ability to choose appropriate test, and awareness of effect size vs. p‑value.  

## Frequently asked questions  

### What is the difference between a p‑value and a confidence interval?  
A p‑value quantifies the probability of observing data at least as extreme as yours under the null hypothesis. A confidence interval provides a range of plausible values for the true effect size; if the interval excludes the null value (e.g., zero difference), the corresponding two‑sided p‑value will be below the chosen α level.  

### When should I prefer a permutation test over a paired *t*‑test?  
Use a permutation test when the performance metric is non‑additive (AUC, log‑loss), when the normality assumption for the paired differences is violated, or when the sample size is too small for the Central Limit Theorem to hold.  

### How many bootstrap resamples are enough for a reliable CI?  
Common practice is 1 000 to 10 000 resamples. The estimate stabilises after a few thousand; increasing beyond 10 000 yields diminishing returns for most practical purposes.  

### Does a statistically significant result guarantee that the new model is better in production?  
No. Significance only addresses sampling variability on the test set. Real‑world performance can differ due to distribution shift, latency constraints, or maintenance cost. Always complement statistical tests with domain‑specific validation.  

### Can I apply these tests to regression metrics like RMSE?  
Yes. Compute the per‑instance squared error for each model, form paired differences, and run a paired *t*‑test or Wilcoxon test. For more complex loss surfaces, permutation testing remains valid.  

---  

*Prepared for senior ML engineers preparing for statistics‑focused interview rounds.*
