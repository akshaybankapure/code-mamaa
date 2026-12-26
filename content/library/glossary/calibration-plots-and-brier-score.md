---
title: Calibration plots and the Brier score for probabilistic models
description: Learn how to build calibration curves, compute the Brier score, and evaluate probabilistic model quality in ML interviews
track: ml-fundamentals
updated: 2026-12-16
review: flagged
---
Calibration plots and the Brier score for probabilistic models  

Probabilistic classifiers output a score \(p \in [0,1]\) that is interpreted as the probability of the positive class. Calibration curves compare these scores to observed frequencies, while the Brier score quantifies the mean squared error between predicted probabilities and true labels.  

## Explanation  
A calibration curve is constructed by binning predictions into \(K\) intervals, computing the mean predicted probability \(\hat{p}_k\) and the empirical success rate \(y_k\) in each bin, and plotting \((\hat{p}_k, y_k)\). A perfectly calibrated model lies on the diagonal \(y=\hat{p}\). The Brier score is defined as  
`Brier = (1/N) * sum_i (p_i - y_i)^2`  
where \(p_i\) is the predicted probability and \(y_i \in \{0,1\}\) the true label. It ranges from 0 (perfect) to 0.25 for a binary classifier with 50 % prevalence and random guessing.  

The Brier score is a proper scoring rule: it rewards accurate probability estimates and penalises over‑ or under‑confidence. It is sensitive to both calibration and discrimination, unlike metrics such as accuracy that ignore probability magnitude.  

## Example  
```python
import numpy as np
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

y_true = np.array([0,1,1,0,1,0,0,1,1,0])
y_pred = np.array([0.1,0.8,0.6,0.4,0.9,0.2,0.3,0.7,0.85,0.05])

# Brier score
brier = np.mean((y_pred - y_true)**2)
print('Brier score:', brier)

# Calibration curve
prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=5)
plt.plot(prob_pred, prob_true, marker='o')
plt.plot([0,1],[0,1], linestyle='--')
plt.xlabel('Mean predicted probability')
plt.ylabel('Empirical probability')
plt.show()
```  

For the data above, the Brier score is 0.0675. The calibration plot shows a slight over‑confidence in the 0.6‑0.8 bin.  

## Why it matters in interviews  
Interviewers ask about calibration to assess a candidate’s understanding of probabilistic outputs beyond accuracy. They may request construction of a calibration curve or calculation of the Brier score to evaluate how well a model’s probabilities reflect reality. Demonstrating familiarity with proper scoring rules signals readiness for production‑grade ML where decision thresholds depend on calibrated probabilities.  

## Related terms  
- **Proper scoring rule** – A loss function that rewards truthful probability estimates.  
- **Expected calibration error (ECE)** – Average absolute difference between predicted and observed probabilities across bins.  
- **Log loss / cross‑entropy** – A proper scoring rule that focuses on discrimination rather than calibration.  
- **Isotonic regression** – A post‑processing technique to improve calibration by fitting a monotonic function to predictions.  
- **Platt scaling** – Logistic regression used to calibrate SVM outputs.  

## Frequently asked questions  

### How does the Brier score differ from log loss?  
The Brier score penalises squared error between probabilities and labels, giving equal weight to all prediction errors. Log loss penalises misclassifications more heavily, especially for confident wrong predictions, and is more sensitive to tail probabilities.  

### Can a model have a low Brier score but still be poorly calibrated?  
Yes. A model may achieve a low Brier score by balancing over‑ and under‑confidence across bins, yet still exhibit systematic mis‑calibration, which would be visible in the calibration curve or ECE.  

### What binning strategy should I use for calibration plots?  
Common choices are equal‑frequency (quantile) bins or equal‑width bins. Equal‑frequency bins ensure each bin has similar sample size, reducing variance in empirical probabilities. The number of bins is a trade‑off: too few bins hide mis‑calibration, too many increase noise.
