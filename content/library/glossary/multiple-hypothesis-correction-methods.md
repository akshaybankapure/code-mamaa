---
title: Multiple hypothesis correction methods
description: Learn how Bonferroni, Holm, and Benjamini‑Hochberg corrections adjust p‑values, why FDR control is preferred for ML pipelines, and how to apply them in...
track: stats-experimentation
updated: 2026-12-13
review: passed
---
Multiple hypothesis correction methods are statistical techniques that adjust significance thresholds when testing many hypotheses simultaneously, reducing the chance of false discoveries. They are essential in ML pipelines where numerous feature tests, model comparisons, or hyper‑parameter sweeps are performed.  

## Explanation  
When testing \(m\) independent null hypotheses, the family‑wise error rate (FWER) is the probability of making at least one Type I error.  
- **Bonferroni** controls FWER by comparing each p‑value to `alpha/m`.  
- **Holm** is a step‑down procedure: sort p‑values `p_(1) <= ... <= p_(m)` and reject `p_(i)` if `p_(i) <= alpha/(m-i+1)`.  
Both are conservative, especially when `m` is large.  

**Benjamini‑Hochberg (BH)** controls the false discovery rate (FDR), the expected proportion of false positives among rejected hypotheses.  
- Sort p‑values as above.  
- Find the largest `k` such that `p_(k) <= (k/m)*alpha`.  
- Reject all `p_(i)` for `i <= k`.  

BH is less stringent than Bonferroni/Holm, allowing more discoveries while keeping the proportion of false positives bounded.  

## Example  
Suppose we test 10 feature‑importance hypotheses with p‑values:  
`[0.003, 0.012, 0.020, 0.045, 0.050, 0.065, 0.080, 0.110, 0.150, 0.200]` and `alpha = 0.05`.  

| Method | Threshold | Rejections |
|--------|-----------|------------|
| Bonferroni | 0.005 | 1 (0.003) |
| Holm | 0.005, 0.00556, 0.00625, 0.00714, 0.00833, 0.01, 0.0125, 0.0167, 0.025, 0.05 | 1 (0.003) |
| BH | 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05 | 1 (0.003) |

In this particular set of p‑values, BH also rejects only the smallest p‑value, but in general BH is less stringent than Bonferroni/Holm.  

```python
import numpy as np

pvals = np.array([0.003,0.012,0.020,0.045,0.050,0.065,0.080,0.110,0.150,0.200])
alpha = 0.05
m = len(pvals)
sorted_idx = np.argsort(pvals)
sorted_p = pvals[sorted_idx]
thresholds = (np.arange(1, m+1)/m)*alpha
k = np.max(np.where(sorted_p <= thresholds))
rejected = sorted_idx[:k+1]
print("BH rejected indices:", rejected)
```

## Why it matters in interviews  
Interviewers expect candidates to recognise that naïve p‑value reporting inflates false positives in large‑scale ML experiments. Understanding when to apply Bonferroni, Holm, or BH—and why FDR is often preferred for feature selection or model comparison—demonstrates statistical maturity. Candidates should also be able to discuss trade‑offs between strict error control and discovery power.  

## Related terms  
- **Family‑wise error rate (FWER)** – probability of any false positive.  
- **False discovery rate (FDR)** – expected proportion of false positives among rejections.  
- **Multiple‑comparison correction in model selection** – applying corrections when comparing many models.  
- **Permutation tests for performance evaluation** – non‑parametric alternative to parametric p‑values.  
- **Bootstrapping confidence intervals for AUC** – estimating uncertainty without parametric assumptions.  
- **Effect size metrics for classification** – quantifying practical significance beyond p‑values.  

## Frequently asked questions  
### What is the difference between FWER and FDR?  
FWER controls the chance of any false positive, making it very conservative. FDR controls the proportion of false positives among declared discoveries, allowing more findings while keeping the error rate bounded.  

### When should I use Holm instead of Bonferroni?  
Holm is a step‑down version of Bonferroni that is uniformly more powerful; use it when hypotheses are independent or weakly dependent and you still need strict FWER control.  

### Can I apply BH to dependent tests?  
BH is valid under positive dependence of test statistics; for arbitrary dependence, use the Benjamini‑Yekutieli procedure, which is more conservative.
