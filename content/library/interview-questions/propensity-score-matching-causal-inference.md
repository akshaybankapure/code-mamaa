---
title: Propensity Score Matching for Causal Inference
description: Learn interview‑ready concepts, assumptions, implementation steps, and evaluation criteria for propensity score matching in observational studies.
track: stats-experimentation
updated: 2026-12-29
review: flagged
---
Propensity score matching (PSM) is a common topic for senior data scientists, ML engineers, and quantitative analysts. Interviewers may probe basic theory, practical implementation, and how to validate causal claims. Use this page to rehearse concise answers, anticipate deeper follow‑ups, and spot gaps in your preparation.  

## What interviewers are looking for  

- Clear definition of the propensity score and its role in reducing confounding.  
- Knowledge of the key assumptions (strong ignorability, positivity, correct model specification).  
- Ability to choose and justify a matching algorithm (nearest‑neighbor, caliper, optimal, etc.).  
- Understanding of balance diagnostics and how to report treatment effect estimates.  
- Awareness of limitations and alternatives (inverse‑probability weighting, doubly robust methods).  

## Interview questions and answers  

### 1. What is a propensity score and why is it useful in observational studies?  
A propensity score is the probability of receiving the treatment conditional on observed covariates, typically estimated with logistic regression or a flexible classifier. By matching, stratifying, or weighting on this scalar, we aim to create treatment and control groups that are comparable on the covariates, mimicking randomisation and reducing confounding bias.  

**Follow-up:** How does the choice of model for estimating the score affect bias and variance?  

### 2. State the three core assumptions required for valid propensity score matching.  
1. **Strong ignorability**: Conditional on the observed covariates, treatment assignment is independent of potential outcomes.  
2. **Positivity (overlap)**: Every unit has a non‑zero probability of receiving each treatment level.  
3. **Correct model specification**: The propensity model must capture the true treatment assignment mechanism; misspecification can leave residual bias.  

**Follow-up:** How would you check the positivity assumption in practice?  

### 3. Describe the nearest‑neighbor matching algorithm with a caliper.  
For each treated unit, we find the control unit whose propensity score is closest, provided the absolute difference is below a pre‑specified caliper (often 0.2 × SD of the logit score). If no control falls within the caliper, the treated unit is discarded. This reduces poor matches and limits extrapolation.  

**Follow-up:** What are the trade‑offs between using a 1:1 match versus many‑to‑1 matching?  

### 4. How do you assess covariate balance after matching?  
Common diagnostics include standardized mean differences (SMD) for each covariate, variance ratios, and graphical tools such as love plots. An SMD < 0.1 is typically considered acceptable. Balance should be evaluated both before and after matching to demonstrate improvement.  

**Follow-up:** Which diagnostic would you choose for a categorical covariate with many levels?  

### 5. Explain how to estimate the average treatment effect on the treated (ATT) after matching.  
With 1:1 nearest‑neighbor matching, the ATT is the mean difference in outcomes between matched treated–control pairs: `ATT = (1/N_t) Σ_i (Y_i^T - Y_i^C)`. For many‑to‑one matches, weight each control by the number of times it is used. Standard errors can be obtained via bootstrapping or a robust variance estimator that accounts for the matched design.  

**Follow-up:** Why might a simple paired t‑test underestimate the variance?  

### 6. A colleague reports a large ATT but the SMDs after matching are still >0.2 for several covariates. What is the problem and how would you fix it?  
Large residual imbalance indicates that the matching procedure failed to achieve comparability, so the ATT is likely biased. Options: re‑estimate propensity scores with a richer model (e.g., gradient‑boosted trees), tighten the caliper, use optimal matching, or switch to inverse‑probability weighting. Re‑run balance diagnostics after any change.  

**Follow-up:** How would you decide whether to drop poorly overlapped units versus adjusting the model?  

### 7. Compare propensity score matching with inverse‑probability weighting (IPW). When might one be preferred?  
Both aim to create a pseudo‑population where treatment is independent of covariates. Matching discards units that cannot be paired, which can improve interpretability but reduces sample size. IPW retains all units but can suffer from extreme weights if propensity scores are near 0 or 1. Matching is often preferred when the overlap is limited and interpretability matters; IPW is useful when preserving the full dataset is critical.  

**Follow-up:** How do you stabilise extreme IPW weights?  

### 8. Write a short Python snippet that estimates propensity scores with a random forest and performs 1:1 nearest‑neighbor matching using a caliper of 0.1.  
```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
import numpy as np

df = pd.read_csv('data.csv')
X = df.drop(columns=['treatment', 'outcome'])
t = df['treatment']

# propensity model
rf = RandomForestClassifier(n_estimators=200, random_state=0)
rf.fit(X, t)
ps = rf.predict_proba(X)[:, 1]

# matching
treated_idx = np.where(t == 1)[0]
control_idx = np.where(t == 0)[0]
caliper = 0.1

nbrs = NearestNeighbors(n_neighbors=1).fit(ps[control_idx].reshape(-1, 1))
dist, ind = nbrs.kneighbors(ps[treated_idx].reshape(-1, 1))
matches = []
for i, (d, j) in enumerate(zip(dist.ravel(), ind.ravel())):
    if d <= caliper:
        matches.append((treated_idx[i], control_idx[j]))
# matches now holds paired indices
```  

**Follow-up:** How would you compute a robust standard error for the ATT from these matches?  

### 9. Suppose you have a binary outcome and want to report the effect size after PSM. Which metric would you choose and why?  
For binary outcomes, the risk difference or odds ratio are common. The risk difference is directly interpretable as the absolute change in probability, while the odds ratio is scale‑invariant and works well with logistic regression. Reporting both, together with confidence intervals (e.g., via bootstrapping), provides a complete picture.  

**Follow-up:** Where could you find a concise reference for effect‑size metrics for classification?  

### 10. How does the presence of unobserved confounders affect the validity of PSM, and what sensitivity analyses can you perform?  
If important confounders are omitted, the strong ignorability assumption is violated, and the ATT may be biased. Sensitivity analysis methods such as Rosenbaum bounds assess how strong an unmeasured confounder would need to be to overturn the result. Alternatively, instrumental variable approaches or collecting additional covariates can mitigate the issue.  

**Follow-up:** Can you implement Rosenbaum bounds in Python, or would you rely on a specialized package?  

### 11. Design a workflow to evaluate whether propensity score matching improves causal inference compared to a naïve regression adjustment.  
1. Split data into training and hold‑out sets.  
2. Estimate propensity scores on the training set, perform matching, and compute ATT on the hold‑out set.  
3. Fit a regression model of outcome on treatment and covariates (no matching) on the same hold‑out set.  
4. Compare estimates using bootstrap confidence intervals and balance diagnostics.  
5. Conduct a permutation test of the ATT to ensure the observed effect exceeds what would be expected under the null.  

**Follow-up:** Which internal page explains permutation tests for performance evaluation?  

### 12. A senior data scientist asks you to justify the sample size needed for detecting a 5 % ATT with 80 % power. Outline the calculation.  
First, estimate the outcome variance (or event rate for binary outcomes) from pilot data. Use the formula for two‑sample difference in means: `n = 2 * (Z_{0.8}+Z_{0.05})^2 * σ^2 / Δ^2`, where Δ is the target ATT (0.05) and σ^2 is the pooled variance. For binary outcomes, replace σ^2 with `p(1-p)` and adjust for the matching ratio. Power analysis tools or the “sample‑size calculation for binary classification” page can provide exact numbers.  

**Follow-up:** How does matching affect the effective sample size?  

### 13. Discuss the limitations of propensity score matching when the treatment effect is heterogeneous.  
PSM typically estimates a single average treatment effect (often ATT). If the effect varies across subpopulations, a global ATT may mask important differences. One can perform subgroup matching or estimate conditional average treatment effects (CATE) using methods like causal forests. However, heterogeneity increases variance and requires larger samples to maintain power.  

**Follow-up:** Which advanced method would you propose to capture heterogeneous effects without discarding units?  

## Red flags in answers  

- Claiming that propensity score matching *eliminates* all bias without mentioning unobserved confounders.  
- Confusing the propensity score with the treatment effect itself.  
- Ignoring the positivity/overlap requirement or stating it is optional.  
- Providing only the formula for ATT without discussing variance estimation or bootstrapping.  
- Suggesting a fixed caliper (e.g., 0.05) without justification; the choice should depend on the data distribution.  
- Stating that matching always improves power; in fact, discarding units can reduce statistical power.  
- Over‑reliance on logistic regression for propensity estimation without acknowledging flexible machine‑learning alternatives.  
- Failing to mention balance diagnostics or using p‑values instead of standardized mean differences.  

---  

*Relevant internal resources*: [Propensity Score Matching for Causal Inference](/library/cheat-sheets/propensity-score-matching-causal-inference/), [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/), [Effect size metrics for classification](/library/concepts/effect-size-metrics-classification/), [Sample‑size calculation for binary classification](/library/concepts/sample-size-binary-classification/).
