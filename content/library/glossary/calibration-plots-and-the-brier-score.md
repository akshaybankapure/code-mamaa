---
title: Calibration plots and the Brier score
description: Learn how to build and interpret calibration plots, compute Brier scores for probabilistic classifiers, and assess reliability in ML models
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Probabilistic classifiers output a score \(p\in[0,1]\) for the positive class.  
The Brier score measures the mean squared error between predicted probabilities and true labels:  
`Brier = (1/N) * sum_i (p_i - y_i)^2`.  
A lower Brier score indicates better calibrated probabilities.  

## Explanation  
Reliability diagrams (or calibration plots) group predictions into bins (e.g., deciles).  
For each bin, the mean predicted probability is plotted against the observed frequency of positives.  
If predictions are perfectly calibrated, points lie on the diagonal \(y=x\).  

The Brier score aggregates calibration and sharpness: it penalises both over‑ and under‑confident predictions.  
Unlike log‑loss, it is bounded between 0 and 1 for binary classification, making it interpretable as an error rate.  

## Example  
```python
import numpy as np
y_true = np.array([0,1,1,0,1,0,0,1])
y_pred = np.array([0.1,0.8,0.6,0.2,0.9,0.3,0.4,0.7])
brier = np.mean((y_pred - y_true)**2)
print(brier)  # 0.075
```
To plot a reliability diagram, bin `y_pred` into 5 bins, compute mean predicted and observed rates, and plot.  

## Why it matters in interviews  
Interviewers test understanding of probability calibration because many real‑world tasks (e.g., medical diagnosis, risk scoring) rely on trustworthy probability estimates.  
Knowing how to compute and interpret the Brier score demonstrates competence in evaluating probabilistic models beyond accuracy.  

## Related terms  
- **Calibration curve** – visual representation of predicted vs. observed probabilities.  
- **Sharpness** – concentration of predicted probabilities; higher sharpness with good calibration yields lower Brier.  
- **Log‑loss (cross‑entropy)** – another probabilistic loss, sensitive to extreme probabilities.  
- **Reliability diagram construction from scratch** – the process of binning and plotting calibration.  
- **Effect size metrics for classification** – measures like Cohen’s d for comparing models.  

## Frequently asked questions  
### What is the difference between Brier score and log‑loss?  
Brier score is a mean squared error, bounded 0–1, symmetric for over‑ and under‑prediction. Log‑loss penalises wrong predictions exponentially and is unbounded.  

### How many bins should I use in a reliability diagram?  
Common practice is 10 bins, but the choice depends on sample size; too few bins hide miscalibration, too many lead to high variance.  

### Can I use Brier score for multi‑class problems?  
Yes, extend the formula to one‑hot encoded targets: `Brier = (1/N) * sum_i sum_k (p_{ik} - y_{ik})^2`.
