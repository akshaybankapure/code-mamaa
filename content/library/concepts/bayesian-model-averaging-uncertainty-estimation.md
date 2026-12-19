---
title: Bayesian model averaging for uncertainty estimation
description: Learn Bayesian model averaging, its intuition, formulas, a Python example, when to apply it, common pitfalls, and interview strategies.
track: stats-experimentation
updated: 2026-12-19
review: passed
---
## Intuition  

Imagine you have two plausible explanations for a pattern in your data. Rather than picking the one that looks best on a validation set, you ask: *how likely is each model to be the true data‑generating process?* BMA treats the model index itself as a random variable and averages over its posterior distribution. The resulting predictive distribution incorporates model uncertainty, often yielding more calibrated (and sometimes wider) credible intervals than any single model while avoiding over‑confidence.  

## How it works  

1. **Define a model space** \(\mathcal{M} = \{M_1,\dots,M_K\}\). Each \(M_k\) specifies a likelihood \(p(\mathbf{y}\mid\mathbf{X},\theta_k,M_k)\) and a prior \(p(\theta_k\mid M_k)\).  
2. **Compute marginal likelihood** for each model:  
   `p(y | X, M_k) = ∫ p(y | X, θ_k, M_k) p(θ_k | M_k) dθ_k`  
   This integrates out the parameters, penalising overly complex models.  
3. **Apply Bayes’ rule to obtain posterior model probabilities:**  
   `p(M_k | X, y) = p(y | X, M_k) p(M_k) / Σ_j p(y | X, M_j) p(M_j)`  
   A common default is a uniform prior over models, \(p(M_k)=1/K\).  
4. **Form the predictive distribution for a new input \(x^\*\):**  
   `p(y^\* | x^\*, X, y) = Σ_k p(y^\* | x^\*, X, y, M_k) p(M_k | X, y)`  
   where `p(y^\* | … , M_k)` is the usual posterior predictive under model \(M_k\).  
5. **Point prediction** (e.g., regression mean) is the expectation of the mixture:  
   `ŷ = Σ_k E[y^\* | x^\*, M_k] · p(M_k | X, y)`  
6. **Uncertainty** is captured by the variance of the mixture:  
   `Var(y^\* | x^\*) = Σ_k [Var_k + (E_k - ŷ)^2] · p(M_k | X, y)`  
   where `Var_k` and `E_k` are the predictive variance and mean under model \(M_k\).  

In practice, exact marginal likelihoods are rarely tractable. Approximations include Bayesian Information Criterion (BIC) weights, Laplace approximations, or Monte‑Carlo estimates such as bridge sampling.  

## Worked example  

Suppose we have a regression task with two linear models:

* \(M_1\): \(y = \beta_0 + \beta_1 x + \epsilon\)  
* \(M_2\): \(y = \beta_0 + \beta_1 x + \beta_2 x^2 + \epsilon\)

We fit both using ordinary least squares, then compute BIC for each model and convert to approximate posterior model probabilities.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import norm

# synthetic data
np.random.seed(0)
x = np.linspace(-3, 3, 100)
y = 1.5 + 2.0 * x - 0.5 * x**2 + np.random.normal(0, 1.0, size=x.shape)

df = pd.DataFrame({'x': x, 'y': y})

def fit_linear(features):
    lr = LinearRegression().fit(df[features], df['y'])
    preds = lr.predict(df[features])
    rss = np.sum((df['y'] - preds) ** 2)
    n = len(df)
    k = len(features) + 1          # +1 for intercept
    bic = n * np.log(rss / n) + k * np.log(n)
    return lr, bic, preds

# Model 1: linear
lr1, bic1, pred1 = fit_linear(['x'])
# Model 2: quadratic
df['x2'] = df['x'] ** 2
lr2, bic2, pred2 = fit_linear(['x', 'x2'])

# Convert BIC to approximate posterior weights
bic = np.array([bic1, bic2])
weights = np.exp(-0.5 * (bic - bic.min()))
post_probs = weights / weights.sum()
print("Posterior model probabilities:", post_probs)

# BMA prediction for a new point
x_new = np.array([[1.2]])
x_new_quad = np.column_stack([x_new, x_new**2])

pred1_new = lr1.predict(x_new)
pred2_new = lr2.predict(x_new_quad)

bma_pred = post_probs[0] * pred1_new + post_probs[1] * pred2_new
print("BMA prediction:", bma_pred[0])
```

The script prints posterior probabilities (e.g., `[0.30, 0.70]`) and the BMA point estimate, which lies between the two individual predictions. The variance can be obtained by adding the residual variance of each model weighted by the same probabilities and the squared deviation of each model’s mean from the BMA mean.  

## When to use it and trade‑offs  

| Situation | Why BMA helps | Cost / limitation |
|-----------|---------------|-------------------|
| Competing plausible model families (e.g., linear vs. tree) | Captures model uncertainty, reduces over‑fitting to a single structure | Requires marginal likelihoods; may be expensive for many models |
| Small to moderate data sets where prior information is valuable | Prior over models can regularise predictions | Sensitivity to prior model probabilities if data are weak |
| Need calibrated predictive intervals (e.g., risk scoring) | Mixture predictive variance often better calibrated than single‑model variance | Mixture can be multimodal; interpretation of intervals becomes less straightforward |
| Real‑time inference with many candidate models | Not suitable; averaging adds latency | Computational overhead at prediction time |

## Common mistakes  

* **Using training‑set likelihoods instead of marginal likelihoods.** The marginal likelihood integrates over parameters; plugging in the maximum‑likelihood value ignores model complexity.  
* **Ignoring prior model probabilities.** Assuming uniform priors is fine when models are equally plausible a priori, but domain knowledge may dictate otherwise.  
* **Averaging only point predictions.** Proper BMA averages full predictive distributions; otherwise variance estimates remain biased.  
* **Treating BMA as a substitute for model checking.** BMA does not fix a misspecified model class; if all candidates are poor, the averaged prediction will still be unreliable.  
* **Over‑relying on BIC approximations for highly non‑linear models.** BIC assumes regularity and large‑sample asymptotics; for deep nets, use more robust approximations (e.g., WAIC or bridge sampling).  

## How interviewers test this  

* **Typical prompt:** “Explain Bayesian model averaging and how it can be used to quantify predictive uncertainty.”  
  *Strong answer* should define BMA, write the posterior model weight formula, and describe how the predictive distribution is a weighted mixture.  
* **Follow‑up:** “What if the marginal likelihood is intractable?” – Expect discussion of BIC, Laplace approximation, or Monte‑Carlo methods.  
* **Scenario question:** “You have two competing classifiers with similar validation accuracy. How would you combine them to improve calibration?” – Look for BMA of class‑probability outputs and reference to calibration tools such as reliability diagrams.  
* **Depth check:** “How does BMA differ from ensemble methods like bagging?” – Candidate should contrast Bayesian weighting (posterior probabilities) with uniform or heuristic weights, and note the probabilistic interpretation.  

## Frequently asked questions  

### How does BMA relate to Bayesian model selection?  
Model selection picks the single model with highest posterior probability, discarding the rest. BMA retains all models, weighting each by its posterior, thus preserving uncertainty about which model is true.  

### Can BMA be applied to non‑probabilistic models (e.g., decision trees)?  
Yes, if you can define a likelihood for the model’s predictions (e.g., treat tree outputs as Gaussian with estimated variance) or use approximations like the Bayesian Information Criterion to obtain pseudo‑posterior weights.  

### Does BMA guarantee better predictive performance?  
Not always. If one model dominates the posterior, BMA reduces to that model. When models are similarly plausible, averaging can reduce variance but may increase bias if all are misspecified.  

### How do you compute predictive intervals from BMA?  
Calculate the mixture mean and variance as shown in the formulas, then use the appropriate distribution (often Gaussian for regression) to derive credible intervals. For classification, aggregate class‑probability vectors and compute entropy‑based uncertainty measures.  

### What role does prior model probability play in practice?  
Uniform priors are a neutral default, but informative priors can encode domain expertise (e.g., preferring simpler models). Changing priors can shift posterior weights, especially with limited data, so sensitivity analysis is advisable.  

### Is BMA compatible with cross‑validation?  
Yes. You can estimate marginal likelihoods on each training fold and average the resulting posterior weights, or compute BMA predictions on the held‑out fold to obtain unbiased performance estimates.  

---  

*Related concepts*: see [Statistical significance testing in model comparison](/library/concepts/statistical-significance-testing-model-comparison/), [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/), and [Calibration curves and Brier score analysis](/library/concepts/calibration-curves-brier-score/).
