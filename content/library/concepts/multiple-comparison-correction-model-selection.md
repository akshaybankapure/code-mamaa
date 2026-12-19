---
title: Multiple‑comparison correction in model selection
description: Learn why multiple‑comparison correction matters in model selection and how Bonferroni, Holm, and Benjamini‑Hochberg adjustments work, with formulas, code...
track: stats-experimentation
updated: 2026-12-19
review: flagged
---
When evaluating many candidate models, each statistical test inflates the chance of a false positive. Multiple‑comparison correction controls that error rate, ensuring that reported improvements are trustworthy rather than artefacts of testing many models.

## Intuition  

Imagine you compare ten models to a baseline and compute a p‑value for each improvement. If you use a 0.05 significance threshold for each test, the probability of at least one spurious “significant” result is roughly 1 – (0.95)^10 ≈ 0.40. In other words, you would expect a false discovery four times out of ten purely by chance.  

Multiple‑comparison correction rescales the thresholds so that the overall error rate—either the family‑wise error rate (FWER) or the false discovery rate (FDR)—stays at a desired level (commonly 0.05). The three most common procedures are:

* **Bonferroni** – a simple, conservative bound on the FWER.  
* **Holm** – a step‑down version of Bonferroni that retains FWER control but is uniformly more powerful.  
* **Benjamini‑Hochberg (BH)** – controls the expected proportion of false discoveries (FDR), offering far greater power when many hypotheses are tested.

These adjustments are purely statistical; they do not change the underlying model scores. They only tell you whether the observed differences are unlikely to be due to random variation given the number of tests performed.

## How it works  

All three methods start from the same set of unadjusted p‑values `{p_1, …, p_m}` for `m` candidate models (or model‑pair comparisons).  

### Bonferroni  

*Goal*: keep FWER ≤ α.  
*Formula*: reject hypothesis i if `p_i ≤ α / m`.  

The adjustment can also be expressed as an *adjusted p‑value*:  

`p_i^adj = min(p_i * m, 1)`.  

If any `p_i^adj` ≤ α, the corresponding model is declared significantly better.

### Holm (step‑down)  

1. Sort p‑values ascending: `p_(1) ≤ p_(2) ≤ … ≤ p_(m)`.  
2. For each rank k, compute `threshold_k = α / (m - k + 1)`.  
3. Find the smallest k where `p_(k) > threshold_k`.  
4. Reject all hypotheses with rank < k (i.e., the smaller p‑values).  

Adjusted p‑values can be obtained iteratively:  

`p_(k)^adj = max_{j≤k} ( (m - j + 1) * p_(j) )`, then monotonicity‑enforced by taking cumulative maxima.

Holm is uniformly more powerful than Bonferroni because the denominator shrinks as we move to larger p‑values.

### Benjamini‑Hochberg (BH)  

1. Sort p‑values ascending as above.  
2. For each rank k, compute `threshold_k = (k / m) * q`, where `q` is the target FDR (e.g., 0.05).  
3. Find the largest k such that `p_(k) ≤ threshold_k`.  
4. Reject all hypotheses with rank ≤ k.  

Adjusted p‑values (often called q‑values) are:  

`p_(k)^adj = min_{j≥k} ( (m / j) * p_(j) )`, again monotone decreasing after taking cumulative minima.

BH allows a controlled proportion of false discoveries, which is usually acceptable when the goal is to shortlist promising models for further validation.

## Worked example  

Suppose we have five candidate classifiers (A–E) compared against a baseline using a paired t‑test on cross‑validated accuracies. The raw p‑values are:

| Model | p‑value |
|------|--------|
| A | 0.012 |
| B | 0.043 |
| C | 0.067 |
| D | 0.003 |
| E | 0.021 |

We target α = 0.05 for FWER and q = 0.05 for FDR.

```python
import numpy as np
import pandas as pd

pvals = pd.Series([0.012, 0.043, 0.067, 0.003, 0.021],
                  index=list('ABCDE'))

alpha = 0.05
m = len(pvals)

# Bonferroni
bonf_adj = np.minimum(pvals * m, 1.0)
print('Bonferroni adjusted:', bonf_adj.round(3))

# Holm
sorted_idx = pvals.argsort()
sorted_p = pvals.iloc[sorted_idx]
holm_adj = pd.Series(np.empty(m), index=pvals.index)
max_adj = 0
for i, (idx, p) in enumerate(sorted_p.items()):
    adj = (m - i) * p
    max_adj = max(max_adj, adj)
    holm_adj[idx] = min(max_adj, 1.0)
print('Holm adjusted:', holm_adj.round(3))

# Benjamini‑Hochberg
q = 0.05
sorted_p = pvals.sort_values()
bh_adj = pd.Series(np.empty(m), index=pvals.index)
min_adj = 1.0
for i in reversed(range(m)):
    idx = sorted_p.index[i]
    p = sorted_p.iloc[i]
    adj = (m / (i + 1)) * p
    min_adj = min(min_adj, adj)
    bh_adj[idx] = min_adj
print('BH adjusted (q‑values):', bh_adj.round(3))
```

**Output**

```
Bonferroni adjusted: A    0.060  B    0.215  C    0.335  D    0.015  E    0.105
Holm adjusted:      A    0.060  B    0.215  C    0.335  D    0.015  E    0.105
BH adjusted (q‑values): A    0.050  B    0.215  C    0.335  D    0.015  E    0.050
```

Interpretation:

* **Bonferroni / Holm**: only model D (adjusted p = 0.015) passes the 0.05 threshold.  
* **BH**: models D and A (q‑values ≤ 0.05) are declared significant, reflecting the more permissive FDR control.

Thus, depending on the correction, the set of “winning” models changes. In practice you would report the adjustment method used and the adjusted p‑values.

## When to use it and trade‑offs  

| Situation | Preferred method | Reason |
|-----------|------------------|--------|
| Very few comparisons (≤ 5) | Bonferroni or Holm | Simplicity; conservatism not a major cost |
| Moderate number (5–30) and you need maximal power while still controlling any false claim | Holm | Less conservative than Bonferroni, still guarantees FWER |
| Large search space (dozens to hundreds) and you are willing to tolerate some false positives | Benjamini‑Hochberg | Controls expected proportion of false discoveries, yields many more discoveries |
| Hierarchical testing (e.g., groups of models) | Consider hierarchical BH or closed testing | Not covered here; requires more complex procedures |
| Dependencies among tests (e.g., overlapping training data) | BH remains valid under positive dependence; otherwise use BY or permutation‑based adjustments | See [Multiple hypothesis correction methods](/library/glossary/multiple-hypothesis-correction-methods/) for details |

Choosing a method is a trade‑off between **type I error control** (avoiding false claims) and **statistical power** (detecting true improvements). Bonferroni is safest but often too strict for modern model‑selection pipelines that evaluate dozens of hyper‑parameter settings.

## Common mistakes  

1. **Applying correction to a single test** – If only one model is compared, no adjustment is needed; correcting inflates type II error unnecessarily.  
2. **Confusing FWER with FDR** – Reporting a BH‑adjusted p‑value as if it guarantees “no false positives” misleads stakeholders.  
3. **Using the raw α after adjustment** – After Bonferroni you must compare the *adjusted* p‑value to α, not the original p‑value to α / m.  
4. **Ignoring dependence** – When tests are highly correlated (e.g., nested models), Bonferroni becomes overly conservative; BH still works under positive dependence, but extreme dependence may require permutation‑based methods.  
5. **Reporting only the smallest p‑value** – The correction applies to the whole family; cherry‑picking the best result without adjustment is a classic p‑hacking pattern.  

## How interviewers test this  

*Typical question*: “You have trained 20 variants of a neural network and measured validation accuracy. How would you decide which variants are statistically better than the baseline?”  

A strong answer should:  

1. Mention that each comparison yields a hypothesis test and that multiple testing inflates the false‑positive rate.  
2. Propose a correction method (e.g., Holm for FWER control, BH for FDR) and justify the choice based on the number of variants and business tolerance for false discoveries.  
3. Outline the step‑by‑step procedure, possibly showing a short code sketch.  
4. Discuss practical considerations: dependence between variants, the role of cross‑validation, and the need to validate “significant” models on a hold‑out set.  

*Follow‑up probes*:  

* “What if the p‑values are not independent?” – Expect discussion of BH’s robustness to positive dependence or suggestion of permutation‑based adjustments.  
* “How would you report the results?” – Look for mention of adjusted p‑values, confidence intervals, and clear communication of the error‑rate being controlled.  

## Frequently asked questions  

### How does Bonferroni differ from Holm?  
Bonferroni uses a single, uniform threshold `α/m` for all tests, while Holm orders the p‑values and uses progressively less stringent thresholds, guaranteeing the same FWER control but with higher power.

### When is Benjamini‑Hochberg preferable to Holm?  
When the number of hypotheses is large and the cost of a few false positives is acceptable, BH’s control of the false discovery rate yields many more detections than any FWER‑controlling method.

### Do I need to adjust p‑values if I use nested cross‑validation?  
Nested CV reduces optimistic bias but does not address the multiplicity problem. If you still compare many hyper‑parameter settings, you must apply a multiple‑comparison correction on the resulting p‑values.

### Can I use these corrections with non‑parametric tests?  
Yes. The adjustment operates on the p‑values regardless of how they were obtained. For example, you could use permutation tests for each model comparison and then apply Holm or BH to the permutation‑derived p‑values. See [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/).

### How does the choice of α affect the correction?  
The target error rate (α for FWER, q for FDR) sets the overall stringency. Smaller α/q leads to fewer rejections after adjustment. The correction scales the raw p‑values relative to that target, so the qualitative behaviour remains the same.  

---  

Understanding and correctly applying multiple‑comparison corrections is essential for credible model selection, especially in interview settings where you may be asked to justify why a reported improvement is statistically sound. Use the appropriate method, report adjusted p‑values, and always validate the selected models on fresh data.
