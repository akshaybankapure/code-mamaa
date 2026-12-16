---
title: Effect size metrics for classification
description: Learn how Cohen’s d, odds ratio and relative risk quantify classification performance beyond accuracy, with formulas, examples and interview relevance
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Cohen’s d, odds ratio and relative risk are effect‑size metrics that describe the magnitude of a classifier’s improvement or difference between groups, rather than just the proportion of correct predictions. They are useful when comparing models, interpreting A/B tests, or reporting results in a statistically meaningful way.  

## Explanation  
Cohen’s d measures the standardized difference between two means. For binary classification, it is often applied to the difference in success rates (e.g., accuracy or AUC) divided by the pooled standard deviation:  
`d = (p1 - p2) / sqrt( (s1^2 + s2^2) / 2 )`  
where `p1` and `p2` are proportions and `s1`, `s2` are their standard deviations.  

The odds ratio (OR) compares the odds of a positive outcome in one group to another:  
`OR = (a / b) / (c / d)`  
where `a` and `b` are counts of positives and negatives in group 1, and `c` and `d` in group 2.  

Relative risk (RR) is the ratio of probabilities:  
`RR = p1 / p2`  
It tells how many times more likely the event is in one group compared to another.  

## Example  
Suppose a new model yields 70 % accuracy on a test set, while the baseline is 60 %.  
```python
p1, p2 = 0.70, 0.60
s1, s2 = 0.05, 0.04  # estimated std devs
d = (p1 - p2) / ((s1**2 + s2**2) / 2)**0.5
print(f"Cohen’s d = {d:.2f}")  # 2.21
```
For a binary outcome with 200 positives/800 negatives in group 1 and 150/850 in group 2:  
`OR = (200/800) / (150/850) ≈ 1.42`  
`RR = 0.20 / 0.176 ≈ 1.14`.  

## Why it matters in interviews  
Interviewers ask for effect sizes to assess whether a model’s improvement is practically significant, not just statistically significant. Understanding these metrics shows you can quantify impact, design A/B tests, and report results in a way that stakeholders can interpret.  

## Related terms  
- **Accuracy** – proportion of correct predictions, ignores effect magnitude.  
- **Precision / Recall** – class‑specific performance, not a single effect size.  
- **AUC‑ROC** – area under the ROC curve, a performance measure but not an effect size.  
- **Confidence interval** – range for an estimate, often used with effect sizes.  
- **Statistical significance testing** – tests whether an effect is likely due to chance.  

## Frequently asked questions  
### What is the difference between odds ratio and relative risk?  
Odds ratio compares odds (a/b) while relative risk compares probabilities (p1/p2). OR can overstate the effect when the outcome is common; RR is more intuitive for risk interpretation.  

### When should I use Cohen’s d for classification?  
Use Cohen’s d when you have two independent groups with comparable variance and you want a standardized measure of difference, especially for meta‑analysis or reporting effect magnitude.  

### How do I report a 95 % confidence interval for an odds ratio?  
Fit a logistic regression or use a contingency table, then compute the log‑odds ratio and its standard error; exponentiate the interval bounds to obtain the CI for OR. Refer to /library/concepts/statistical-significance-testing-model-comparison/ for detailed procedures.
