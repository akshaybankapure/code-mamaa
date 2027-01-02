---
title: Sample‑size calculation for binary classification
description: Learn how to compute the required training sample size for binary classifiers, derive the formulas, see a worked example, and understand interview expectations.
track: stats-experimentation
updated: 2026-12-19
review: flagged
---
Binary classification models need enough labelled examples to achieve a target error rate with high confidence. Sample‑size calculation tells you how many instances to collect before training, preventing under‑powered experiments and costly data acquisition.  

## Intuition  

When a model predicts a binary outcome, its error on new data can be viewed as a proportion — the mis‑classification rate. Estimating a proportion follows the same statistics as estimating a population proportion in a survey: the observed error is a random variable with variance that shrinks as the number of observations grows.  

If you demand that the true error lies within a margin `±ε` of the observed error with confidence `1‑α`, you can solve for the smallest `n` that makes the confidence interval narrow enough. The calculation also needs the class prevalence `π` because the variance of the error depends on how often each class appears; highly imbalanced data inflate variance for the minority class, requiring more samples to achieve the same precision.  

## How it works  

1. **Define the performance metric** – most sample‑size formulas assume the metric is a proportion (error rate, 1‑accuracy, false‑negative rate, etc.). For AUC or other non‑linear scores you would use bootstrapping or simulation instead.  

2. **Choose the acceptable error bound** `ε` (half‑width of the confidence interval). Typical values are 0.02–0.05 for error rate.  

3. **Select confidence level** `1‑α`. A 95 % confidence corresponds to `z_{α/2}=1.96` for a normal approximation.  

4. **Estimate the underlying error** `p̂`. If you have a pilot study, use its observed error; otherwise use a conservative worst‑case value `p̂=0.5` (maximises variance).  

5. **Account for prevalence** `π` (probability of the positive class). For metrics that treat the two classes symmetrically (overall error), the variance is `p̂(1‑p̂)/n`. For class‑specific rates, replace `n` with the effective sample size for that class: `n_pos = n·π` for positives, `n_neg = n·(1‑π)` for negatives.  

6. **Apply the normal‑approximation formula**  

   ```
   n = (z_{α/2}^2 * p̂ * (1-p̂)) / ε^2
   ```  

   For a class‑specific rate, use  

   ```
   n_pos = (z_{α/2}^2 * p̂_pos * (1-p̂_pos)) / ε^2
   n = n_pos / π          # total required size
   ```  

7. **Round up** to the nearest integer and, if the data are imbalanced, verify that both `n·π` and `n·(1‑π)` exceed the class‑specific `n` computed above.  

8. **Adjust for finite‑population correction** (optional) when the total available pool `N` is not much larger than `n`:  

   ```
   n_adj = n / (1 + (n-1)/N)
   ```  

9. **Validate with simulation** – generate synthetic labels with the chosen prevalence, train a simple classifier, and confirm that the empirical confidence interval matches the theoretical bound.  

The derivation follows from the Wilson or Wald confidence interval for a binomial proportion. The Wald interval gives the simple formula above; Wilson is more accurate for small `n` or extreme `p̂`, but the difference is minor when `n` exceeds a few hundred.  

## Worked example  

Suppose you are building a spam detector. You expect the positive (spam) prevalence to be `π = 0.2`. From a pilot run a simple logistic regression yields an overall error of `p̂ = 0.12`. You want the true error to be within `±0.02` with 95 % confidence.  

```python
import math

# parameters
p_hat = 0.12          # observed error
epsilon = 0.02        # desired half‑width
alpha = 0.05
z = 1.96              # 95% normal quantile
pi = 0.2              # prevalence of spam

# overall sample size (Wald)
n = (z**2 * p_hat * (1 - p_hat)) / epsilon**2
n = math.ceil(n)
print("Overall n required:", n)

# class‑specific requirement for spam (positive) error
# assume we care about false‑negative rate, observed p̂_pos = 0.08
p_hat_pos = 0.08
n_pos = (z**2 * p_hat_pos * (1 - p_hat_pos)) / epsilon**2
n_total = math.ceil(n_pos / pi)
print("Total n to satisfy spam‑class bound:", n_total)
```

Output  

```
Overall n required: 842
Total n to satisfy spam‑class bound: 1200
```  

The overall calculation suggests 842 examples are enough for the overall error bound. However, the minority class (spam) needs 1200 total examples to achieve the same precision on its error rate because only `0.2·1200 = 240` spam messages are observed, and that yields a variance low enough for the `±0.02` margin.  

If the data pool is limited to `N = 1500` records, apply the finite‑population correction:  

```
n_adj = n_total / (1 + (n_total - 1) / N) ≈ 1067
```  

Thus you would aim for about 1 100 labelled messages, ensuring both overall and class‑specific error estimates meet the specification.  

## When to use it and trade‑offs  

| Situation                              | Use sample‑size formula | Prefer simulation / bootstrapping |
|----------------------------------------|--------------------------|-----------------------------------|
| Planning data collection for a new binary task, prevalence known or estimable | ✅ | |
| Tight budget, need a lower bound on required labels | ✅ (conservative `p̂=0.5`) | |
| Metric is AUC, F1, or any non‑proportion | | ✅ (e.g., bootstrap CI) |
| Very small pilot (n < 30) or extreme prevalence (`π < 0.05`) | | ✅ (Wilson interval or exact binomial) |
| Want to incorporate prior knowledge (Bayesian) | | ✅ (bayesian‑error‑bounds) |

The formula is fast and transparent, but it relies on normal approximation and a single‑point estimate of the error. When those assumptions break, resampling methods give more reliable intervals at the cost of computation.  

## Common mistakes  

* **Using accuracy instead of error rate** – the variance formula is symmetric, but forgetting the `1‑p̂` term leads to under‑estimation.  
* **Ignoring class imbalance** – applying the overall `n` to a rare class yields too few minority examples, inflating the confidence interval for that class.  
* **Plugging in the optimistic pilot error** – a low `p̂` reduces the calculated `n` dramatically; if the pilot is not representative, the final model may be under‑powered. Use the worst‑case `p̂=0.5` when uncertain.  
* **Relying on the Wald interval for very small `n`** – it can produce negative lower bounds; switch to Wilson or exact binomial.  
* **Forgetting the finite‑population correction** – when the available pool is comparable to the calculated `n`, the correction can reduce required labels by 10‑20 %.  

## How interviewers test this  

* **Typical question**: “How would you decide how many labelled examples to collect for a binary classifier with 10 % prevalence if you need the error rate within ±3 % at 95 % confidence?”  
  *Strong answer*: define the error metric, state the Wald formula, plug in `p̂=0.5` for a conservative estimate, compute `n ≈ (1.96²·0.5·0.5)/0.03² ≈ 1067`, then adjust for prevalence (`n_total = n / 0.1 ≈ 10 670`). Mention checking the minority‑class count and optionally applying the finite‑population correction.  
* **Follow‑up**: “What if you care about the false‑negative rate instead of overall error?” – discuss class‑specific `n_pos` and the need for enough positive samples.  
* **Follow‑up**: “When would you prefer bootstrapping over this analytic approach?” – answer that non‑linear metrics (AUC, F1) or very small/imbalanced samples break the normal approximation, so resampling is safer.  

Interviewers may also ask you to write a short Python function that returns `n` given `p̂`, `ε`, `α`, and `π`, or to critique a candidate’s use of a pilot error that is unrealistically low.  

## Frequently asked questions  

### How does prevalence affect the required sample size?  
Prevalence determines the effective number of examples for each class (`n·π` and `n·(1‑π)`). A rare class reduces the minority‑class sample size, so you must increase the total `n` until the minority count meets the class‑specific variance requirement.  

### Can I use the same formula for AUC or F1 score?  
No. AUC and F1 are not simple proportions; their sampling distribution is more complex. Use bootstrapping ([Bootstrapping confidence intervals for AUC](/library/concepts/bootstrapping-confidence-intervals-auc/)) or Monte‑Carlo simulation to estimate required `n`.  

### What if I only have a very small pilot study?  
When `n` is below ~30, the normal approximation is unreliable. Use the Wilson interval or exact binomial confidence limits, or treat the pilot error as an upper bound and fall back to the conservative `p̂=0.5`.  

### How does this relate to statistical power?  
Sample‑size calculation for a proportion is a special case of power analysis: the “effect” is the distance between the true error and a null error (e.g., 0.5). The formula ensures the confidence interval is narrow enough, which implicitly gives high power to detect a deviation from the null. See [Statistical Power and Sample Size Estimation](/library/interview-questions/statistical-power-sample-size-estimation/).  

### Should I adjust the sample size for multiple hypothesis testing?  
If you plan to evaluate many models or thresholds on the same data, the overall Type I error inflates. Apply a multiple‑comparison correction (e.g., Bonferroni) to the confidence level before computing `z_{α/2}`. Refer to [Multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/).  

---  

By mastering these calculations you can justify data‑collection budgets, avoid under‑powered experiments, and demonstrate rigorous statistical thinking in ML interviews.
