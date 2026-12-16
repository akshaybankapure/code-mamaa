---
title: Causal inference basics for ML
description: Learn how potential outcomes, average treatment effect, and propensity score matching underpin causal inference in ML, with formulas, examples, and...
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Causal inference seeks to estimate the effect of an intervention or treatment on an outcome. In the potential outcomes framework, each unit has a counterfactual outcome that would have occurred under a different treatment level. The average treatment effect (ATE) is the expected difference between these potential outcomes across the population. Propensity score matching is a non‑parametric method that uses the estimated propensity score, typically obtained from a parametric model, to create comparable groups and estimate the ATE.

## Explanation  

In the potential outcomes notation, let `Y(1)` be the outcome if a unit receives treatment `T=1` and `Y(0)` if it receives control `T=0`. The individual treatment effect is `Y(1)-Y(0)`, which is unobservable because a unit cannot simultaneously receive both treatments. The ATE is  

```
ATE = E[Y(1)-Y(0)] = E[Y(1)] - E[Y(0)].
```

Because treatment assignment may be confounded, we adjust using the propensity score `e(x)=P(T=1|X=x)`. By matching units with similar `e(x)` but different `T`, we approximate a randomized experiment and estimate  

```
ATE ≈ (1/m)∑_{(i,j)∈matched_pairs} (Y_i - Y_j)
```

where `i` is a treated unit and `j` is its matched control.

Propensity score matching requires that the treatment assignment is ignorable given covariates (unconfoundedness) and that overlap holds (common support). The method is widely used in observational studies where randomisation is infeasible.

## Example  

Suppose we have 200 patients, 100 treated with a new drug and 100 untreated. Covariate `X` is age.  

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

# synthetic data
np.random.seed(0)
age = np.random.normal(50, 10, 200)
treatment = np.array([1]*100 + [0]*100)

# propensity model
logit = LogisticRegression().fit(age.reshape(-1,1), treatment)
propensity = logit.predict_proba(age.reshape(-1,1))[:,1]

# generate outcomes that depend on treatment and age
outcome = 3 + 2*treatment + 0.05*age + np.random.normal(0, 1, 200)

# nearest‑neighbour matching: match each treated to nearest control by propensity
treated_idx = np.where(treatment==1)[0]
control_idx = np.where(treatment==0)[0]
nn = NearestNeighbors(n_neighbors=1).fit(propensity[control_idx].reshape(-1,1))
dist, idx = nn.kneighbors(propensity[treated_idx].reshape(-1,1))
matched_pairs = [(treated_idx[i], control_idx[idx[i][0]]) for i in range(len(treated_idx))]

# estimate ATE from matched pairs
differences = outcome[[i for i,_ in matched_pairs]] - outcome[[j for _,j in matched_pairs]]
ate_est = differences.mean()
print(f"Estimated ATE from matched pairs: {ate_est:.2f}")
```

The estimated ATE reflects the average difference after balancing age via propensity scores.

## Why it matters in interviews  

Interviewers probe understanding of causal reasoning beyond correlation. Demonstrating knowledge of potential outcomes, ATE, and propensity score matching shows ability to design experiments, adjust for confounders, and interpret treatment effects—skills critical for product teams analysing feature impacts or for research roles in healthcare. Being able to explain assumptions (unconfoundedness, overlap) and trade‑offs (matching vs weighting) signals readiness for real‑world causal tasks.

## Related terms  

- **Randomised controlled trial (RCT)** – gold standard for causal inference, eliminates confounding by design.  
- **Instrumental variable** – uses a variable correlated with treatment but not directly with outcome to address unobserved confounding.  
- **Inverse probability weighting** – reweights samples by the inverse of the propensity score to create a pseudo‑population where treatment is independent of covariates.  
- **Difference‑in‑differences** – compares pre‑post changes between treated and control groups to control for time‑invariant confounders.  
- **Regression discontinuity** – exploits a cutoff in an assignment variable to estimate causal effects at the threshold.  

## Frequently asked questions  

### What if the propensity score model is misspecified?  
Misspecification can leave residual imbalance. Diagnostics such as standardized mean differences should be checked; if imbalance persists, consider flexible models (e.g., gradient boosting) or alternative methods like inverse probability weighting.

### How does propensity score matching handle high‑dimensional covariates?  
High dimensionality can lead to poor overlap. Dimensionality reduction (e.g., PCA) or regularised propensity models help, but matching may still be infeasible; weighting or doubly robust estimators can be preferable.

### Can we use propensity scores for continuous treatments?  
Yes, generalised propensity scores extend the concept to continuous treatments, but matching becomes more complex; methods like kernel weighting or stratification on the generalized score are common.
