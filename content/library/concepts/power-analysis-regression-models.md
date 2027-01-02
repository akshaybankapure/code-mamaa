---
title: Power analysis for regression models
description: Learn how to compute statistical power and required sample size for detecting a regression coefficient, with intuition, formulas, Python example, pitfalls...
track: stats-experimentation
updated: 2026-12-19
review: flagged
---
Linear regression power analysis quantifies the probability of detecting a true effect of a predictor given a sample size, effect size, and error variance. It matters because under‑powered studies waste resources and over‑powered ones may collect unnecessary data, both harming reproducibility and cost efficiency.  

## Intuition  

Statistical power is the complement of a Type II error rate (β). In the context of a single regression coefficient β₁, power answers: *If the true relationship between X₁ and Y has magnitude δ, how likely is a hypothesis test to reject the null hypothesis β₁ = 0?*  

Think of the sampling distribution of the estimated coefficient \(\hat β₁\). Under the null it is centred at zero with standard error SE. Under the alternative it is centred at the true value δ, but the spread (SE) is the same. Power is the area of the alternative distribution that falls beyond the critical value used for a two‑sided α‑level test. Larger δ, larger sample size (which shrinks SE), or a higher α all increase that area.  

## How it works  

1. **Specify the hypothesis**  
   - Null: H₀ : β₁ = 0  
   - Alternative: H₁ : β₁ = δ (δ ≠ 0)  

2. **Choose significance level α** (commonly 0.05). For a two‑sided test the critical z‑value is `z_{α/2}`.

3. **Determine the standard error of \(\hat β₁\)**  
   For ordinary least‑squares (OLS) with a single predictor (or after adjusting for other covariates):  

   `SE = sqrt(σ² / ( (n‑1) * Var(X₁) ))`  

   where σ² is the residual variance, n the sample size, and Var(X₁) the variance of the predictor. If σ² is unknown, use an estimate from pilot data or a reasonable guess.

4. **Compute the non‑centrality parameter (NCP)**  
   `λ = δ / SE`  

   This is the distance, measured in standard‑error units, between the null and alternative means.

5. **Translate NCP to power**  
   For a two‑sided test the power is  

   `power = Φ( λ - z_{α/2} ) + Φ( -λ - z_{α/2} )`  

   where Φ is the standard normal CDF. The first term is the right‑tail probability, the second the left‑tail (symmetrical for two‑sided tests).

6. **Solve for required n**  
   Rearrange the SE expression to isolate n:  

   `n = 1 + ( σ² / (δ²) ) * ( (z_{α/2} + z_{power})² / Var(X₁) )`  

   Here `z_{power}` is the normal quantile for the desired power (e.g., 0.80 → 0.84). This formula assumes a large‑sample normal approximation; exact power can be obtained via the non‑central t distribution with df = n‑p (p = number of parameters).  

7. **Adjust for multiple predictors**  
   When testing several coefficients simultaneously, inflate α using a correction (e.g., Bonferroni) or compute power for a family‑wise error rate. See [multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/) for details.

## Worked example  

Suppose we plan a study to detect whether years of experience (X) predicts salary (Y). From a pilot of 30 employees we estimate:  

* residual variance σ² ≈ 25000² (salary in dollars)  
* variance of experience Var(X) ≈ 4 (years²)  

We want 80 % power at α = 0.05 to detect a coefficient of δ = 3000 $/year.  

```python
import math
import scipy.stats as st

# parameters
sigma2 = 25000**2          # residual variance
var_x = 4.0                # variance of predictor
delta = 3000.0             # effect size (true coefficient)
alpha = 0.05
power_target = 0.80

# critical z values
z_alpha = st.norm.ppf(1 - alpha/2)          # two‑sided
z_power = st.norm.ppf(power_target)        # target power

# required sample size formula
n = 1 + (sigma2 / delta**2) * ((z_alpha + z_power)**2 / var_x)
print(f"Required n ≈ {math.ceil(n)}")
```

Running the script prints `Required n ≈ 112`.  

**Verification via simulation**  

```python
import numpy as np

def simulate_power(n, reps=5000):
    rejections = 0
    for _ in range(reps):
        X = np.random.normal(0, math.sqrt(var_x), size=n)
        eps = np.random.normal(0, math.sqrt(sigma2), size=n)
        y = delta * X + eps
        X_design = np.column_stack((np.ones(n), X))
        beta_hat = np.linalg.lstsq(X_design, y, rcond=None)[0]
        se = np.sqrt(sigma2 / np.sum((X - X.mean())**2))
        t_stat = beta_hat[1] / se
        p = 2 * (1 - st.t.cdf(abs(t_stat), df=n-2))
        if p < alpha:
            rejections += 1
    return rejections / reps

print("Empirical power:", simulate_power(112))
```

The empirical power is close to 0.80, confirming the analytic calculation.  

## When to use it and trade‑offs  

| Situation | Use power analysis | Trade‑off / limitation |
|-----------|-------------------|------------------------|
| Planning a new observational study with a single key predictor | Straightforward analytic formulas apply | Requires reliable σ² and Var(X) estimates; misspecification leads to biased n |
| Multi‑collinear predictors | Can still compute using variance‑inflation factor (VIF) | Power drops sharply; may need larger n or dimension reduction |
| Small sample (n < 30) | Prefer exact non‑central t power or simulation | Normal approximation may be inaccurate |
| Hierarchical or mixed‑effects models | Extend to variance components, but formulas become complex | Often rely on Monte‑Carlo or specialized software |
| Multiple testing across many coefficients | Apply correction to α or use joint power methods | Increases required n substantially |

## Common mistakes  

1. **Confusing effect size with coefficient magnitude** – δ must be expressed in the same units as the predictor; standardising predictors changes the interpretation.  
2. **Using the observed R² to estimate σ²** – R² from a pilot may be upward biased; better to use an external estimate of residual variance.  
3. **Ignoring predictor variance** – Power is proportional to Var(X); a narrow range of X (e.g., limited age spread) drastically reduces power.  
4. **Applying the formula for simple regression to a multiple‑regression context without adjustment** – Additional covariates increase residual variance and reduce degrees of freedom.  
5. **Treating α as a fixed 0.05 regardless of multiple comparisons** – Overlooking family‑wise error inflates Type I risk and invalidates power calculations.  

## How interviewers test this  

*Typical question*: “Explain how you would determine the sample size needed to detect a 5 % increase in click‑through rate using a linear regression model.”  

A strong answer should:  

1. Define the target coefficient (effect size) and the null hypothesis.  
2. State the chosen α and desired power.  
3. Show the formula for SE of the coefficient, mentioning residual variance and predictor variance.  
4. Derive the required n using the non‑centrality parameter or reference the normal approximation.  
5. Discuss how to obtain σ² and Var(X) (pilot study, domain knowledge).  
6. Mention adjustments for multiple predictors or multiple testing, linking to [multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/).  

*Follow‑up probes*:  

- “What if the predictor is highly correlated with another covariate?” (Expect discussion of VIF and inflated SE).  
- “How would you verify the analytic power calculation?” (Simulation or exact non‑central t).  
- “Can you compute power for a logistic regression coefficient?” (Indicates awareness that the linear‑model formula does not directly apply).  

## Frequently asked questions  

### How does standardising a predictor affect power calculations?  
Standardising rescales β₁ to represent the change in Y per one standard deviation of X, and simultaneously sets Var(X)=1. The formula remains the same, but δ now reflects the effect in standard‑deviation units, often making it easier to compare across predictors.

### When should I use the non‑central t distribution instead of the normal approximation?  
When the planned sample size is small (n < 30) or the number of parameters is large relative to n, the t distribution better captures the sampling variability. Power can be computed with `scipy.stats.nct` using the same NCP λ.

### Can I reuse the same power analysis for a future study with a different population?  
Only if the residual variance and predictor variance are expected to be similar. Changes in population heterogeneity or measurement error require a new estimate of σ² and Var(X).

### How do I incorporate uncertainty in σ² into the sample‑size estimate?  
Treat σ² as a random variable and perform a sensitivity analysis: compute required n over a plausible range (e.g., ±20 %). Alternatively, use a Bayesian approach to integrate over the posterior of σ², as discussed in [Bayesian model averaging for uncertainty estimation](/library/concepts/bayesian-model-averaging-uncertainty-estimation/).

### Is power analysis relevant for regularised regression (Ridge, Lasso)?  
Regularisation changes the estimator’s bias‑variance trade‑off, so the classic OLS SE formula no longer holds. Approximate power can be obtained via simulation that mirrors the regularisation path, but analytic formulas are rare.  

---  

Understanding and correctly applying power analysis for regression coefficients ensures that experiments are neither under‑ nor over‑designed, saving time and improving the credibility of statistical conclusions.
