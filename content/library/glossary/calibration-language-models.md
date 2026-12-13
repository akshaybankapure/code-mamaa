---
title: Calibration of probabilistic language models
description: Learn how temperature scaling and Platt‑scoring adjust LLM confidence, why they matter for calibration, and how to apply them in practice.
track: ml-system-design
updated: 2026-12-13
review: flagged
---
Probabilistic language models output logits that are converted to probabilities via softmax. Calibration measures how well these probabilities match empirical frequencies. Temperature scaling and Platt‑scoring are post‑processing techniques that adjust logits to improve calibration without retraining the model.  

## Explanation  
Temperature scaling introduces a scalar \(T>0\) applied to logits \(z\):  
softmax(z/T)\_i = exp(z_i/T) / Σ_j exp(z_j/T).  
A higher \(T\) softens the distribution, reducing overconfidence; a lower \(T\) sharpens it. The optimal \(T\) is found by minimizing negative log‑likelihood on a validation set.  

Platt‑scoring fits a logistic regression to the logits:  
p = 1 / (1 + exp(A·z + B)).  
The parameters \(A\) and \(B\) are learned on held‑out data. Platt‑scoring can correct for asymmetric confidence patterns that temperature scaling cannot capture, at the cost of an extra linear layer.  

## Example  
```python
import numpy as np
from sklearn.metrics import log_loss

# logits from a 3‑class LLM on a validation set
logits = np.array([[2.0, 0.5, -1.0],
                   [0.1, 1.5, 0.3],
                   [-0.5, 0.2, 2.2]])
labels = np.array([0, 1, 2])

# temperature scaling
def calibrate_temp(logits, T):
    return np.exp(logits / T) / np.exp(logits / T).sum(axis=1, keepdims=True)

T_opt = 1.5  # found by grid search
cal_probs = calibrate_temp(logits, T_opt)
print("Calibrated loss:", log_loss(labels, cal_probs))

# Platt‑scoring
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression()
clf.fit(logits, labels)
platt_probs = clf.predict_proba(logits)
print("Platt loss:", log_loss(labels, platt_probs))
```
The calibrated losses are lower than the uncalibrated softmax, indicating better alignment with true frequencies.  

## Why it matters in interviews  
Interviewers test your understanding of model reliability, especially in safety‑critical or production settings. Knowing how to calibrate LLMs shows awareness of confidence estimation, a key aspect of deploying trustworthy AI. Demonstrating both temperature scaling and Platt‑scoring reveals depth in post‑hoc calibration techniques.  

## Related terms  
- **Expected Calibration Error (ECE)** – metric for quantifying mis‑calibration.  
- **Brier Score** – squared error between predicted probabilities and one‑hot labels.  
- **Isotonic Regression** – non‑parametric calibration method.  
- **Label Smoothing** – regularisation technique that improves calibration during training.  
- **Bayesian Neural Networks for Uncertainty Estimation** – alternative approach to probabilistic outputs.  

## Frequently asked questions  
### What is the difference between temperature scaling and Platt‑scoring?  
Temperature scaling applies a single scalar to all logits, preserving relative differences; Platt‑scoring learns a linear transformation that can correct class‑specific bias.  

### When should I prefer Platt‑scoring over temperature scaling?  
Use Platt‑scoring when the model exhibits asymmetric confidence across classes or when temperature scaling fails to reduce ECE sufficiently.  

### Does calibration affect model accuracy?  
Calibration is orthogonal to accuracy; the same logits can be calibrated to better match true probabilities without changing top‑1 accuracy.
