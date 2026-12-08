---
title: Cross‑validation strategies and pitfalls
description: Learn how k‑fold, stratified, and time‑series cross‑validation work, avoid data leakage, and why these strategies matter in ML interviews
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Cross‑validation is a resampling technique that partitions data into training and validation sets multiple times to estimate a model’s generalisation performance. It mitigates overfitting by ensuring each data point is used for validation exactly once, providing a more reliable error estimate than a single train/test split.  

## Explanation  
In k‑fold CV, the dataset is split into *k* roughly equal folds. For each of the *k* iterations, one fold serves as the validation set while the remaining *k‑1* folds form the training set. The final score is the average of the *k* validation scores.  
Stratified CV extends k‑fold by preserving the class distribution in each fold, which is essential for imbalanced classification tasks. Time‑series CV respects temporal order: the training set always precedes the validation set, often implemented with expanding windows or rolling windows to avoid future data leaking into the past.  

## Example  
```python
import numpy as np
from sklearn.model_selection import StratifiedKFold
X = np.arange(10).reshape(-1,1)
y = np.array([0,0,1,1,0,0,1,1,0,0])  # imbalanced
skf = StratifiedKFold(n_splits=5)
for train_idx, val_idx in skf.split(X, y):
    print(f"train {train_idx}, val {val_idx}")
```  
The output shows each fold contains roughly the same 3:2 ratio of class 0 to class 1, with minor variations due to integer division.  

## Why it matters in interviews  
Interviewers often ask candidates to explain how they would evaluate a model on a new dataset. Demonstrating knowledge of appropriate CV strategies shows awareness of bias‑variance trade‑off and data leakage. It also signals readiness to tune hyperparameters reliably, a common interview task.  

## Related terms  
- **Bias‑variance trade‑off** – balance between underfitting and overfitting; see /library/concepts/bias-variance-tradeoff/  
- **Regularisation** – techniques like L1/L2 to control model complexity; see /library/compare/l1-vs-l2-regularization/  
- **Hyperparameter optimisation** – systematic search over model settings; see /library/concepts/hyperparameter-optimisation-techniques/  
- **Ensemble methods** – bagging vs boosting; see /library/concepts/ensemble-methods-bagging-vs-boosting/  
- **Feature engineering fundamentals** – preparing inputs; see /library/concepts/feature-engineering-fundamentals/  

## Frequently asked questions  
### What is the difference between k‑fold and stratified k‑fold CV?  
Stratified k‑fold ensures each fold mirrors the overall class distribution, preventing skewed validation sets in imbalanced problems.  

### How do I choose the value of *k*?  
A common choice is 5 or 10, balancing bias (higher *k* reduces bias) and variance (lower *k* reduces variance). For very large datasets, 5‑fold is often sufficient.  

### Can I use k‑fold CV for time‑series data?  
No, because it mixes future and past data. Use time‑series CV methods like expanding or rolling windows that respect chronological order.
