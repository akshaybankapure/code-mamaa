---
title: Non‑parametric tests for model comparison
description: Learn how Wilcoxon signed‑rank, McNemar, and permutation tests compare classifiers without distribution assumptions, with examples and interview relevance
track: stats-experimentation
updated: 2026-12-13
review: passed
---
Non‑parametric tests assess whether two classifiers differ in performance without assuming normality or equal variances. They are common in model comparison when data are paired or categorical.  

## Explanation  
Wilcoxon signed‑rank tests the median difference between paired predictions, suitable for continuous metrics like accuracy or error rates. For each pair, compute the signed difference d_i; rank |d_i|, assign signs, and sum positive ranks R+. The test statistic W = min(R+, N−R+).  
McNemar tests paired binary outcomes, such as correct/incorrect on each instance. Construct a 2×2 contingency table of disagreements:  
```
          Model B
          +  -
Model A  +  n11 n10
          -  n01 n00
```  
The test statistic χ² = (|n10−n01|−1)²/(n10+n01) follows a chi‑square with 1 df under the null.  
Permutation tests evaluate any performance metric by repeatedly shuffling labels or model assignments across folds, recomputing the metric, and estimating the p‑value as the proportion of permutations where the observed difference is exceeded.  

## Example  
Suppose two classifiers are evaluated on 10 instances, producing accuracy differences d = [0.02, −0.01, 0.05, −0.03, 0.00, 0.04, −0.02, 0.01, 0.03, −0.04].  
```python
import numpy as np
d = np.array([0.02,-0.01,0.05,-0.03,0.00,0.04,-0.02,0.01,0.03,-0.04])
# Wilcoxon signed‑rank
from scipy.stats import wilcoxon
stat, p = wilcoxon(d)
print(stat, p)
```
For McNemar, if Model A misclassifies 3 instances that Model B classifies correctly (n10=3) and Model B misclassifies 1 instance that Model A gets right (n01=1), then  
χ² = (|3−1|−1)²/(3+1) = 0.25, p≈0.617.  

## Why it matters in interviews  
Interviewers test candidates’ understanding of hypothesis testing beyond parametric assumptions. Knowing when to apply Wilcoxon, McNemar, or permutation tests demonstrates statistical rigor and awareness of data characteristics. It also shows the ability to interpret p‑values and effect sizes in model selection.  

## Related terms  
- **Paired t‑test** – parametric alternative to Wilcoxon  
- **Chi‑square test** – general independence test, used in McNemar  
- **Bootstrap confidence intervals** – resampling method for metric uncertainty  
- **Multiple‑comparison correction** – controls family‑wise error when testing many models  
- **Effect size metrics for classification** – Cohen’s d, odds ratio, etc.  

## Frequently asked questions  
### What if the sample size is very small?  
Non‑parametric tests are robust to small samples, but exact p‑values become conservative. Exact permutation tests can be used to obtain exact significance levels.  

### How do I choose between Wilcoxon and permutation tests?  
Wilcoxon is fast and suitable for continuous paired data; permutation tests are more flexible, allowing any metric and handling ties or discrete data.  

### Can I use McNemar for multi‑class problems?  
McNemar is defined for binary outcomes. For multi‑class, aggregate into a binary success/failure per class or use a multi‑class extension such as the Stuart–Maxwell test.
