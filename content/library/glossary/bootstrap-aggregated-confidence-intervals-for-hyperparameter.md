---
title: Bootstrap‑aggregated confidence intervals for hyperparameters
description: Learn how to quantify uncertainty in tuned hyperparameters using bootstrap‑aggregated confidence intervals from repeated cross‑validation, with formulas...
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Bootstrap‑aggregated confidence intervals for hyperparameters estimate the sampling variability of the performance metric associated with a chosen hyperparameter value (e.g., learning rate, regularisation strength) by repeatedly resampling the validation folds and refitting the model. The resulting interval reflects the variability of the performance estimate for that hyperparameter, not a shift in the hyperparameter value itself.

## Explanation  
Repeated cross‑validation (CV) yields a set of performance scores \( \{s_{1},\dots ,s_{B}\} \) for each hyperparameter candidate. For a given candidate \( \theta \), the bootstrap distribution of its mean score is approximated by resampling the \(B\) scores with replacement \(R\) times. The \(100(1-\alpha)\%\) confidence interval for the mean score is  
`mean ± t_{1-α/2, R-1} * std(boot_means)`  
where `t` is the Student‑t quantile and `std(boot_means)` is the standard deviation of the bootstrap means. The hyperparameter whose bootstrap interval has the highest mean (or lowest error) is selected; the width of that interval quantifies uncertainty.

This approach is equivalent to a nested CV with an outer bootstrap loop, but computationally cheaper because the inner CV is fixed. It also aligns with [nested cross‑validation for hyperparameter tuning](/library/concepts/nested-cross-validation-hyperparameter-tuning/) and can be combined with [multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/) when testing many candidates.

## Example  
Suppose we tune L2 regularisation \( \lambda \) over \{0.01, 0.1, 1.0\} using 5‑fold CV. For each \( \lambda \) we obtain five validation errors. We bootstrap these five errors 1000 times, compute the mean error per bootstrap sample, and then the 95 % CI:

```python
import numpy as np

errors = {
    0.01: np.array([0.12, 0.11, 0.13, 0.10, 0.12]),
    0.1:  np.array([0.10, 0.09, 0.11, 0.08, 0.09]),
    1.0:  np.array([0.15, 0.14, 0.16, 0.13, 0.15])
}
ci = {}
for lam, vals in errors.items():
    boot_means = [np.mean(np.random.choice(vals, size=len(vals), replace=True))
                  for _ in range(1000)]
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    ci[lam] = (lo, hi)
ci
```

The λ=0.1 candidate has the lowest mean error (0.09) and a narrow 95 % CI (0.08–0.10), indicating stable performance.

## Why it matters in interviews  
Interviewers often ask how you assess the robustness of hyperparameter choices. Demonstrating bootstrap‑aggregated CIs shows you understand sampling variability and can quantify tuning uncertainty, which is critical for production‑grade models. It also signals familiarity with statistical inference beyond point estimates.

## Related terms  
- **Nested cross‑validation** – double‑loop CV for unbiased hyperparameter evaluation.  
- **Multiple‑comparison correction** – adjusting for testing many hyperparameters.  
- **Bootstrapping confidence intervals for AUC** – similar technique applied to ROC metrics.  
- **Effect size metrics for classification** – quantify practical significance of hyperparameter changes.  
- **Statistical significance testing in model comparison** – tests whether two hyperparameter settings differ significantly.  

### Frequently asked questions  
#### How many bootstrap samples are sufficient?  
A few hundred (e.g., 500–1000) usually stabilise the CI estimate; more samples reduce Monte‑Carlo error but increase runtime.  

#### Can this be used with time‑series data?  
Yes, but resampling must respect temporal order, e.g., block bootstrap or rolling‑window CV, to avoid leakage.  

#### Does this replace cross‑validation?  
No. Bootstrap CIs complement CV by adding uncertainty quantification; CV still provides the base performance estimate.
