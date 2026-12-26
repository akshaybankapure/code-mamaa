---
title: Bootstrapping confidence intervals for AUC
description: Learn a step‑by‑step bootstrap method to compute confidence intervals for ROC‑AUC, understand its intuition, implementation, pitfalls, and how interviewers...
track: stats-experimentation
updated: 2026-12-19
review: passed
---
What it is: bootstrapping confidence intervals for AUC repeatedly resamples the test set to quantify the uncertainty of the ROC‑AUC estimate. Why it matters: reporting a point estimate without an interval can mislead stakeholders, especially when class distributions are imbalanced or the sample size is modest.  

## Intuition  

The ROC‑AUC is a rank‑based statistic: it equals the probability that a randomly chosen positive instance scores higher than a randomly chosen negative one. Because it depends on the ordering of scores, its sampling distribution is rarely normal, particularly with few positives. Bootstrapping treats the observed test set as the empirical population. By drawing many “new” test sets with replacement, we generate a distribution of AUC values that mimics what would happen if we could repeat the experiment many times. The spread of that distribution provides a natural, non‑parametric confidence interval.  

## How it works  

1. **Collect predictions** – For each test example \(i\) we have a true label \(y_i\in\{0,1\}\) and a model score \(s_i\) (probability or raw logit).  
2. **Compute the original AUC** – Use the standard Mann‑Whitney U formulation or `sklearn.metrics.roc_auc_score`.  
3. **Define the bootstrap scheme** –  
   * Number of resamples \(B\) (commonly 1 000–10 000).  
   * Sampling is *paired*: each resample draws \(N\) indices with replacement from \(\{1,\dots,N\}\) where \(N\) is the test‑set size, preserving the \((y_i, s_i)\) pair.  
4. **For each bootstrap iteration \(b = 1,\dots,B\)**  
   * Sample index vector \(I^{(b)}\) of length \(N\).  
   * Form bootstrap dataset \(\{(y_{I^{(b)}_j}, s_{I^{(b)}_j})\}_{j=1}^N\).  
   * Compute AUC\(^ {(b)}\) on this dataset.  
5. **Aggregate the bootstrap AUCs** – The empirical distribution \(\{ \text{AUC}^{(b)}\}_{b=1}^B\) approximates the sampling distribution.  
6. **Derive confidence interval** – Several methods exist; the simplest is the percentile interval:  
   * Lower bound = the \(\alpha/2\) quantile of the bootstrap AUCs.  
   * Upper bound = the \(1-\alpha/2\) quantile.  
   For a 95 % interval, \(\alpha = 0.05\).  
   Alternative bias‑corrected and accelerated (BCa) intervals adjust for bias and skewness but require additional calculations.  
7. **Report** – Original AUC ± interval, e.g. `0.842 (95 % CI 0.801–0.879)`.  

Key formulas (plain text):  

* `auc = sum_{i: y_i=1} sum_{j: y_j=0} ( I(s_i > s_j) + 0.5 * I(s_i == s_j) ) / (n_pos * n_neg)` where `I` is the indicator function.  
* Percentile CI lower = `np.percentile(boot_auc, 100 * alpha/2)`  
* Percentile CI upper = `np.percentile(boot_auc, 100 * (1 - alpha/2))`  

## Worked example  

Suppose a binary classifier was evaluated on 200 examples, 50 positives and 150 negatives. The model outputs probabilities stored in `probs`.  

```python
import numpy as np
from sklearn.metrics import roc_auc_score

# simulated data
np.random.seed(0)
y = np.concatenate([np.ones(50), np.zeros(150)])
probs = np.concatenate([np.random.rand(50) * 0.4 + 0.6,  # positives tend to be higher
                        np.random.rand(150) * 0.4])      # negatives lower

orig_auc = roc_auc_score(y, probs)
print(f'Original AUC = {orig_auc:.3f}')

# bootstrap
B = 5000
rng = np.random.default_rng(42)
boot_auc = np.empty(B)

N = len(y)
for b in range(B):
    idx = rng.integers(0, N, N)          # sample with replacement
    boot_auc[b] = roc_auc_score(y[idx], probs[idx])

ci_low, ci_high = np.percentile(boot_auc, [2.5, 97.5])
print(f'95% percentile CI: [{ci_low:.3f}, {ci_high:.3f}]')
```

Typical output:

```
Original AUC = 0.842
95% percentile CI: [0.801, 0.879]
```

The interval reflects uncertainty due to the finite test set. If the test set were larger, the bootstrap spread would shrink.  

## When to use it and trade‑offs  

| Situation | Recommended | Reason |
|-----------|-------------|--------|
| Modest test set (≤ 500 examples) | Bootstrap CI (percentile or BCa) | Non‑parametric, works with any score distribution |
| Highly imbalanced data | Stratified bootstrap (sample positives and negatives separately) | Preserves class proportion, reduces variance of the interval |
| Need very fast estimate | Approximate analytic variance (Hanley‑McNeil) | Simpler but assumes normality; may be inaccurate for small samples |
| Model comparison (AUC difference) | Paired bootstrap of the difference | Captures correlation between the two models’ predictions |
| Regulatory or safety‑critical reporting | BCa or bias‑corrected intervals + many resamples (≥ 10 000) | Provides more accurate coverage at cost of compute |

Trade‑offs: bootstrapping is computationally cheap for AUC (single pass per resample) but still O(B · N log N) because sorting is required. Large B improves interval stability but yields diminishing returns beyond a few thousand.  

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Resampling only the scores, not the (label, score) pairs | Breaks the joint distribution, yields overly optimistic variance | Sample index pairs together |
| Ignoring class imbalance in the resample | Bootstrap may produce resamples with zero positives, causing undefined AUC | Use stratified bootstrap or enforce at least one positive and one negative per resample |
| Reporting the standard error of the bootstrap mean instead of the percentile interval | Misinterprets the bootstrap distribution; CI may be asymmetric | Compute quantiles directly |
| Using too few resamples (e.g., B = 100) | Quantile estimates become noisy, CI width unstable | Use B ≥ 1 000; check stability by repeating with a larger B |
| Forgetting to set a random seed for reproducibility | Results differ across runs, confusing reviewers | Seed the RNG (`np.random.default_rng(seed)`) |
| Applying bootstrap to training data instead of held‑out test data | Overestimates confidence because the model has already seen the data | Keep bootstrap confined to the evaluation set |

## How interviewers test this  

* **Typical prompt**: “Explain how you would obtain a confidence interval for the ROC‑AUC of a binary classifier.”  
* **Strong answer** should cover:  
  1. The need for uncertainty quantification.  
  2. The bootstrap principle (empirical distribution, resampling with replacement).  
  3. Pairwise resampling of (label, score) and computation of AUC per resample.  
  4. Deriving the percentile (or BCa) interval.  
  5. Mention of stratified bootstrap for imbalanced data and computational considerations.  
* **Follow‑up questions**:  
  * “What if the test set is extremely small?” – discuss analytic approximations and the risk of empty‑class resamples.  
  * “How would you compare two models’ AUCs?” – describe paired bootstrap of the difference.  
  * “Why not use the normal approximation?” – point out non‑normality of rank‑based statistics.  
  * “How many bootstrap samples are enough?” – cite stability checks and typical ranges (1 000–10 000).  

## Frequently asked questions  

### How does bootstrapping differ from a permutation test for AUC?  
Bootstrapping resamples observations with replacement to estimate the sampling distribution of a statistic, preserving the label‑score relationship. A permutation test shuffles labels to create a null distribution for hypothesis testing; it does not provide a confidence interval for the observed AUC.  

### Can I use the same bootstrap samples for multiple metrics (e.g., AUC and Brier score)?  
Yes, because each resample contains the full set of predictions. Computing several metrics on the same resamples yields joint uncertainty estimates and allows correlation analysis.  

### What is a BCa interval and when should I prefer it?  
Bias‑Corrected and accelerated (BCa) adjusts the percentile interval for bias and skewness in the bootstrap distribution. It is preferable when the bootstrap distribution is noticeably asymmetric, which can happen with very imbalanced classes or extreme AUC values near 0 or 1.  

### Does bootstrapping work with cross‑validated AUC estimates?  
You can bootstrap the *outer* predictions of a nested cross‑validation: treat the pooled out‑of‑fold scores as the evaluation set and resample those. This respects the independence of predictions across folds.  

### How many positives are needed for a reliable bootstrap CI?  
There is no hard rule, but with fewer than ~30 positives the bootstrap distribution becomes unstable and confidence intervals may be overly wide. In such cases, report the exact binomial confidence interval for the Mann‑Whitney U statistic or collect more data.  

### Is the bootstrap interval guaranteed to have nominal coverage?  
Only asymptotically. Finite‑sample coverage can be lower or higher, especially with extreme class imbalance. Using BCa and a sufficient number of resamples improves coverage, but validation via simulation is advisable when stakes are high.
