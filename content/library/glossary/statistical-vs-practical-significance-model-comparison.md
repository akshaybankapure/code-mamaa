---
title: Statistical significance vs practical significance in model comparison
description: Learn to differentiate statistical significance, effect sizes and business impact when comparing ML models, with concrete examples and interview tips
track: mlops
updated: 2026-12-15
review: passed
---
Statistical significance tests whether an observed difference between two models could have arisen by chance, while practical significance measures whether the magnitude of that difference is large enough to matter for the business.  

## Explanation  
Statistical significance is quantified by a p‑value: `p = P(data as extreme or more extreme | null hypothesis)`. A small p (e.g., <0.05) indicates that the null hypothesis of no difference is unlikely. However, a tiny improvement (e.g., 0.1% lift) can still yield a very low p if the sample size is large.  

Practical significance is often expressed as an effect size, such as Cohen’s d or absolute lift. For classification, a lift of 0.1% may translate to a few thousand additional conversions per month, which could be negligible compared to operational costs. Effect size thresholds are domain‑specific; in finance a 0.5% return might be critical, whereas in recommendation systems a 1% increase in click‑through rate could be substantial.  

## Example  
Suppose two models are evaluated on 1 M predictions. Model A achieves 0.72 AUC, Model B 0.73. A paired bootstrap test gives `p = 0.001`, indicating statistical significance. Cohen’s d for AUC is `d = (0.73-0.72) / 0.01 = 1`, a large effect.  
```python
import numpy as np
from sklearn.metrics import roc_auc_score

# synthetic data with realistic correlation
y_true = np.random.binomial(1, 0.5, 1_000_000)

# Model A: base scores with noise
scores_a = y_true + np.random.normal(0, 0.1, 1_000_000)

# Model B: slightly better scores (shifted upward)
scores_b = y_true + np.random.normal(0, 0.1, 1_000_000) + 0.01

auc_a = roc_auc_score(y_true, scores_a)
auc_b = roc_auc_score(y_true, scores_b)
print(f"AUC A: {auc_a:.4f}, AUC B: {auc_b:.4f}")
```
The lift of 0.01 AUC may not justify retraining costs or deployment overhead, even though it is statistically significant.  

## Why it matters in interviews  
Interviewers often ask candidates to justify model upgrades. Demonstrating an understanding that a low p‑value does not automatically mean a business‑worthy improvement shows maturity. It also signals awareness of deployment trade‑offs, such as those discussed in [Model Deployment Strategies for Production](/library/concepts/model-deployment-strategies-for-production/) and [CI/CD Pipelines for Machine Learning Models](/library/concepts/ci-cd-pipelines-for-machine-learning-models/).  

## Related terms  
- **p‑value** – probability of observing data as extreme or more extreme under the null hypothesis.  
- **Effect size** – quantitative measure of difference magnitude (e.g., Cohen’s d).  
- **Lift** – absolute improvement in a metric, often expressed as a percentage.  
- **A/B testing** – controlled experiment to compare two variants, see [A/B Testing for Model Updates](/library/concepts/ab-testing-for-model-updates/).  
- **Statistical power** – probability of correctly rejecting a false null hypothesis.  
- **Business impact** – cost‑benefit assessment of a model change.  

## Frequently asked questions  
### What is the difference between a p‑value and confidence interval?  
A p‑value tests a hypothesis; a confidence interval estimates the range of plausible effect sizes. A narrow interval that excludes zero indicates both statistical and practical significance.  

### Can I rely solely on effect size to decide on a model upgrade?  
Effect size alone ignores sampling variability. Combine it with a p‑value or confidence interval to ensure the observed improvement is not due to chance.  

### How do I choose a threshold for practical significance?  
Thresholds are domain‑specific and should be set in collaboration with stakeholders, considering cost, risk, and operational constraints.
