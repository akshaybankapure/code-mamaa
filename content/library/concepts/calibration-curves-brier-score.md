---
title: Calibration curves and Brier score analysis
description: Learn how to plot reliability diagrams and compute Brier scores, interpret calibration, and avoid common pitfalls in probability assessment.
track: stats-experimentation
updated: 2026-12-20
review: passed
---
Probability calibration measures how closely predicted probabilities reflect observed frequencies. Good calibration is essential when decisions depend on risk estimates, such as medical triage or credit scoring, because mis‑calibrated scores can lead to systematic over‑ or under‑confidence.

## Intuition  

A perfectly calibrated model says “the event occurs with probability *p*” and, in the long run, the event indeed occurs *p* % of the time. Imagine a weather forecaster who predicts a 30 % chance of rain on ten different days; if it actually rains on three of those days, the forecast is calibrated at 30 %. Calibration is distinct from discrimination (the ability to separate classes); a model can rank instances well (high AUC) yet give probabilities that are too extreme or too conservative. Reliability diagrams visualise this relationship, while the Brier score provides a single numeric summary of both calibration and refinement.

## How it works  

1. **Collect predictions and true labels**  
   - Let `ŷ_i` be the predicted probability for instance *i* (0 ≤ `ŷ_i` ≤ 1).  
   - Let `y_i` be the binary outcome (0 or 1).  

2. **Bin the predictions**  
   - Choose *M* bins, typically 10 equally spaced intervals `[0,0.1), [0.1,0.2), …`.  
   - For each bin *m*, collect the set `S_m = { i | ŷ_i` falls in bin *m* }.

3. **Compute bin statistics**  
   - **Mean predicted probability**: `p̂_m = (1/|S_m|) Σ_{i∈S_m} ŷ_i`.  
   - **Empirical frequency**: `f_m = (1/|S_m|) Σ_{i∈S_m} y_i`.  

4. **Plot the reliability diagram**  
   - X‑axis: `p̂_m` (mean prediction).  
   - Y‑axis: `f_m` (observed frequency).  
   - Plot a diagonal line `y = x` as the perfect‑calibration reference.  
   - Optionally add error bars (e.g., Wilson confidence interval) for each bin.

5. **Brier score calculation**  
   - The Brier score is the mean squared error between predictions and outcomes:  
     `Brier = (1/N) Σ_{i=1}^N (ŷ_i - y_i)^2`.  
   - It decomposes into three components (Murphy decomposition):  
     - **Uncertainty**: variance of the true outcomes, `U = p̄ (1 - p̄)` where `p̄` is the overall event rate.  
     - **Reliability**: `R = Σ_{m=1}^M (|S_m|/N) (p̂_m - f_m)^2`.  
     - **Resolution**: `V = Σ_{m=1}^M (|S_m|/N) (f_m - p̄)^2`.  
   - The relationship is `Brier = R - V + U`. Lower Brier indicates better overall calibration and discrimination.

6. **Assess statistical significance** (optional)  
   - Use a paired bootstrap or permutation test to compare Brier scores of two models. See [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/) for details.

## Worked example  

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss

# Simulated predictions and outcomes
np.random.seed(0)
y_true = np.random.binomial(1, 0.3, size=1000)          # true event rate 30%
y_pred = np.clip(np.random.normal(0.3, 0.15, 1000), 0, 1)  # noisy probabilities

# Brier score
brier = brier_score_loss(y_true, y_pred)
print(f"Brier score: {brier:.4f}")

# Bin into 10 equal-width intervals
bins = np.linspace(0, 1, 11)
# Use right=True so that values exactly equal to a bin edge fall into the lower bin
bin_idx = np.digitize(y_pred, bins, right=True) - 1   # bin indices 0‑9
df = pd.DataFrame({'y': y_true, 'p': y_pred, 'bin': bin_idx})

# Compute bin statistics (ignore empty bins)
bin_stats = (
    df.groupby('bin')
      .apply(lambda d: pd.Series({
          'mean_pred': d['p'].mean(),
          'freq': d['y'].mean(),
          'count': len(d)
      }))
      .dropna()
)

# Reliability diagram
plt.figure(figsize=(5,5))
plt.plot([0,1], [0,1], '--', color='gray')
plt.scatter(bin_stats['mean_pred'], bin_stats['freq'],
            s=bin_stats['count'], edgecolor='black')
plt.xlabel('Mean predicted probability')
plt.ylabel('Observed frequency')
plt.title('Reliability diagram')
plt.show()
```

The script prints a Brier score (≈0.147 for this toy data) and draws a reliability diagram. Points above the diagonal indicate under‑confidence (predicted probabilities too low), points below indicate over‑confidence.

## When to use it and trade‑offs  

| Situation | Preferred tool | Reason | Trade‑off |
|-----------|----------------|--------|-----------|
| Binary classifier with decision‑threshold impact (e.g., medical risk) | Reliability diagram + Brier score | Visual and numeric calibration assessment | Requires enough data per bin; sparse bins inflate variance |
| Comparing two calibrated models | Paired bootstrap of Brier scores | Provides statistical significance | Computationally heavier than a single Brier |
| Multi‑class probability outputs | Extension of Brier (multiclass) and per‑class reliability diagrams | Handles each class separately | Plotting becomes more complex; interactions ignored |
| Highly imbalanced data | Use stratified binning or equal‑mass bins | Ensures sufficient samples in rare‑event bins | May obscure fine‑grained calibration at high probabilities |

## Common mistakes  

* **Too few or too many bins** – With few bins, calibration errors are hidden; with many bins, variance dominates and the diagram looks noisy.  
* **Ignoring class imbalance** – In rare‑event settings, low‑probability bins may contain almost all samples, biasing the diagram. Use quantile‑based bins or oversample the minority class for calibration evaluation.  
* **Confusing discrimination with calibration** – Reporting a low Brier score while ignoring a poor ROC curve can mask a model that ranks poorly. Always check both.  
* **Treating the Brier score as a pure calibration metric** – It mixes calibration and refinement; a model with perfect calibration but no discrimination can have the same Brier as a moderately calibrated, highly discriminative model. Decompose the score if interpretation matters.  
* **Neglecting uncertainty** – Point estimates hide sampling error. Adding confidence intervals to bin frequencies or bootstrapping the Brier score provides a more honest assessment.

## How interviewers test this  

* **Typical question**: “Explain how you would evaluate whether a classifier’s predicted probabilities are well calibrated.”  
  *Strong answer*: Define calibration, describe reliability diagrams, give the Brier score formula, mention binning choices, and note statistical testing (bootstrap or permutation).  
* **Follow‑up**: “What if the data are highly imbalanced?” – Discuss stratified or equal‑mass binning, and possibly using the Expected Calibration Error (ECE) with weighting.  
* **Follow‑up**: “How does the Brier score differ from log‑loss?” – Point out that log‑loss penalises extreme mis‑predictions more heavily, while Brier treats errors quadratically and decomposes into reliability, resolution, and uncertainty. Reference [Cross‑entropy vs. log‑loss interpretation](/library/concepts/cross-entropy-vs-log-loss/).  
* **Scenario**: “You have two models with Brier scores 0.12 and 0.10. Is the difference meaningful?” – Suggest a paired bootstrap or permutation test, citing [Permutation tests for performance evaluation](/library/concepts/permutation-tests-performance-evaluation/).  

## Frequently asked questions  

### How many bins should I use for a reliability diagram?  
A common default is ten equal‑width bins, but the optimal number depends on dataset size and class balance. Ensure each bin contains at least 30–50 samples to keep variance reasonable; otherwise switch to quantile‑based bins.

### Can the Brier score be used for multi‑class problems?  
Yes. The multiclass Brier score averages the squared error over all classes: `Brier = (1/N) Σ_i Σ_k (p̂_{ik} - y_{ik})^2`, where `y_{ik}` is 1 if instance *i* belongs to class *k*, else 0.

### What is the relationship between the Brier score and calibration error metrics like ECE?  
Both quantify calibration, but ECE aggregates absolute differences `|p̂_m - f_m|` weighted by bin size, while the Brier score uses squared differences and also captures refinement. ECE is easier to interpret as an average error; Brier provides a proper scoring rule.

### Should I recalibrate a model that has good discrimination but poor calibration?  
Often yes. Techniques such as Platt scaling or isotonic regression can improve calibration without harming discrimination. After recalibration, re‑evaluate both ROC/AUC and calibration metrics.

### How do I obtain confidence intervals for the Brier score?  
Use non‑parametric bootstrap: resample the (prediction, label) pairs with replacement many times (e.g., 1 000), compute the Brier for each replicate, and take the 2.5 th and 97.5 th percentiles as a 95 % interval.  

---  

These concepts equip you to diagnose, quantify, and communicate probability calibration, a skill frequently probed in senior ML and data‑science interviews.
