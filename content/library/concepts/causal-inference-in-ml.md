---
title: Causal inference in ML
description: Learn causal inference basics for ML—potential outcomes, propensity score matching, and instrumental variables, with intuition, formulas, code, and...
track: ml-fundamentals
updated: 2026-12-10
review: passed
---
What is causal inference in machine learning and why does it matter? It provides a principled way to estimate the effect of a treatment or intervention from observational data, enabling decisions that go beyond correlation. Without it, models may suggest actions that look promising in hindsight but fail when deployed.

## Intuition  

Imagine you want to know whether a new recommendation algorithm increases user purchase rate. You can observe purchases from users who saw the algorithm (treated) and those who did not (control), but the two groups differ in many ways—activity level, device, prior purchase history. The *potential outcomes* framework imagines each user having two latent outcomes: one if they receive the treatment, another if they do not. The causal effect for a user is the difference between those two outcomes, but we only ever see one of them.  

Causal inference methods try to reconstruct the missing counterfactual by making treated and control groups comparable on observed covariates. Propensity score matching does this by summarising covariates into a single probability of treatment and pairing units with similar scores. Instrumental variables (IV) take a different route: they exploit a variable that influences treatment assignment but does not directly affect the outcome, allowing identification of causal effect even when unobserved confounders exist.

## How it works  

### Potential outcomes  

For unit *i* let  

- `T_i ∈ {0,1}` be the treatment indicator.  
- `Y_i(1)` be the outcome if treated.  
- `Y_i(0)` be the outcome if untreated.  

The individual treatment effect (ITE) is `τ_i = Y_i(1) - Y_i(0)`. Because we only observe `Y_i = T_i·Y_i(1) + (1‑T_i)·Y_i(0)`, we estimate the average treatment effect (ATE):  

`ATE = E[Y(1) - Y(0)] = E[Y|T=1] - E[Y|T=0]`  

only if treatment assignment is *ignorable*: `T ⟂ (Y(1),Y(0)) | X`, where `X` are observed covariates.

### Propensity score matching  

The propensity score is `e(X) = P(T=1 | X)`. Rosenbaum & Rubin proved that conditioning on `e(X)` suffices for ignorability:  

`T ⟂ (Y(1),Y(0)) | e(X)`.  

Steps:  

1. Fit a binary classifier (e.g., logistic regression) to predict `T` from `X`.  
2. Compute `e_i` for every unit.  
3. Match each treated unit with one or more control units having similar `e_i` (nearest‑neighbor, caliper, or kernel weighting).  
4. Estimate ATE as the mean difference of outcomes across matched pairs.  

A common estimator is the *inverse‑probability weighting* (IPW) formula:  

`ATE_IPW = (1/N) Σ_i [ T_i·Y_i / e_i  - (1‑T_i)·Y_i / (1‑e_i) ]`.

### Instrumental variables  

An instrument `Z` must satisfy three conditions:  

1. **Relevance**: `Cov(Z, T) ≠ 0`.  
2. **Exclusion**: `Z` affects `Y` only through `T`.  
3. **Independence**: `Z ⟂ (Y(1),Y(0),U)` where `U` are unobserved confounders.  

With a binary instrument and treatment, the *Wald estimator* gives the local average treatment effect (LATE):  

`LATE = (E[Y|Z=1] - E[Y|Z=0]) / (E[T|Z=1] - E[T|Z=0])`.  

In practice we use two‑stage least squares (2SLS):  

1. **First stage**: regress `T` on `Z` and covariates `X` → obtain predicted treatment `Ť`.  
2. **Second stage**: regress `Y` on `Ť` and `X`. The coefficient on `Ť` is the IV estimate of the causal effect.

## Worked example  

Suppose we have a dataset of 1,000 users with columns `treatment`, `purchase` (0/1), `age`, `pages_viewed`. We want the effect of the treatment on purchase.

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

# synthetic data
np.random.seed(0)
N = 1000
age = np.random.randint(18, 65, size=N)
pages = np.random.poisson(5, size=N)
# propensity depends on age and pages
logit = -2 + 0.03*age + 0.2*pages
p = 1 / (1 + np.exp(-logit))
treatment = np.random.binomial(1, p)
# true effect = 0.15 increase in purchase prob
base = -3 + 0.02*age + 0.1*pages
purchase_prob = 1 / (1 + np.exp(-(base + 0.15*treatment)))
purchase = np.random.binomial(1, purchase_prob)

df = pd.DataFrame(dict(treatment=treatment,
                       purchase=purchase,
                       age=age,
                       pages=pages))

# 1. propensity model
prop_mod = LogisticRegression(solver='lbfgs')
prop_mod.fit(df[['age','pages']], df['treatment'])
df['e'] = prop_mod.predict_proba(df[['age','pages']])[:,1]

# 2. nearest‑neighbor matching (1:1)
treated = df[df.treatment==1]
control = df[df.treatment==0]
nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn.fit(control[['e']])
dist, idx = nn.kneighbors(treated[['e']])
matched_control = control.iloc[idx.flatten()].reset_index(drop=True)

# 3. ATE estimate
ate_match = (treated['purchase'].values - matched_control['purchase'].values).mean()
print(f"Matched ATE ≈ {ate_match:.3f}")

# 4. IPW estimate
df['w'] = df['treatment']/df['e'] - (1-df['treatment'])/(1-df['e'])
ate_ipw = (df['w'] * df['purchase']).mean()
print(f"IPW ATE ≈ {ate_ipw:.3f}")
```

Typical output (subject to random seed) shows an estimated ATE close to the true 0.15, demonstrating that matching and weighting recover the causal effect despite confounding covariates.

## When to use it and trade‑offs  

| Situation | Preferred method | Strength | Weakness |
|-----------|------------------|----------|----------|
| Rich covariates, no strong unobserved confounders | Propensity score matching / IPW | Transparent, uses standard ML classifiers | Sensitive to misspecified propensity model; discards unmatched units |
| Presence of a credible instrument (e.g., random assignment of a feature rollout) | Instrumental variables (2SLS) | Identifies causal effect even with hidden confounders | Estimates only *local* effect for compliers; requires strong relevance and exclusion |
| Small sample, many covariates | Regularised propensity model (e.g., L1) | Controls over‑fitting | May overshrink important predictors |
| Need individualised decisions | Causal forests / meta‑learners (beyond scope) | Provides heterogeneous treatment effects | Higher variance, more complex validation |

Choosing between methods hinges on data quality, the plausibility of ignorability, and the availability of an instrument.  

## Common mistakes  

1. **Treating propensity scores as predictions of outcome** – the model predicts treatment, not the response.  
2. **Matching on the raw covariates instead of the score** – defeats the dimensionality reduction purpose and can increase bias.  
3. **Ignoring overlap** – if treated units have propensity scores near 0 or 1, weighting blows up and estimates become unstable.  
4. **Using a weak instrument** – leads to large standard errors and biased IV estimates (the *weak instrument problem*).  
5. **Failing to assess balance** – after matching, covariate distributions should be similar; standardized mean differences >0.1 indicate poor balance.  
6. **Confusing ATE with LATE** – IV gives the effect only for the sub‑population whose treatment status is altered by the instrument.

## How interviewers test this  

*Typical question*: “Explain the potential outcomes framework and how you would estimate a causal effect from observational data.”  

A strong answer: define `Y(1)`, `Y(0)`, ITE, ATE; state ignorability; introduce propensity scores and matching; write the IPW formula; mention balance checking; optionally discuss IV as an alternative when ignorability is doubtful.  

*Follow‑up prompts*:  

- “What assumptions does propensity score matching rely on?” – discuss conditional independence and common support.  
- “How would you check that your propensity model is adequate?” – talk about standardized mean differences, ROC/AUC for treatment prediction, and visualising score distributions.  
- “When would you prefer an instrumental variable approach?” – mention unobserved confounding and a valid instrument.  
- “Can you write the two‑stage least squares steps?” – outline first‑stage regression and second‑stage causal coefficient extraction.

Interviewers may also present a small table of covariates and ask you to compute a simple matching estimate by hand, testing both conceptual clarity and arithmetic.

## Frequently asked questions  

### What is the difference between ATE and ATT?  
ATE is the average effect over the whole population, while ATT (average treatment effect on the treated) averages only over units that actually received the treatment. ATT is often estimated with propensity weighting that normalises weights for treated units to 1.

### How does propensity score weighting differ from matching?  
Weighting keeps all observations but re‑weights them to create a synthetic sample where the treatment is independent of covariates. Matching discards unmatched units and works with a subset of the data, which can reduce variance but also reduces sample size.

### Can I use any classifier for the propensity model?  
Yes, any model that outputs calibrated probabilities (logistic regression, gradient‑boosted trees, neural nets). Simpler models are preferred for interpretability and to avoid over‑fitting, especially when sample size is modest.

### What if the overlap assumption is violated?  
When treated and control groups have non‑overlapping propensity ranges, causal estimates become extrapolations. Options include trimming units with extreme scores, redefining the target population, or seeking an instrument.

### Is causal inference only for binary treatments?  
No. The framework extends to multi‑level or continuous treatments via generalized propensity scores or dose‑response modeling, though the mathematics and estimation become more involved.  

---  

By mastering potential outcomes, propensity score techniques, and instrumental variables, senior ML engineers can move from predictive modelling to actionable decision‑making, a skill set frequently probed in technical interviews.
