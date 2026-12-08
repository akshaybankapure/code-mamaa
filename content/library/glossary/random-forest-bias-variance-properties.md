---
title: Random Forest bias and variance properties
description: Learn how Random Forests balance bias and variance, ensemble averaging, over‑/under‑fitting, and common interview questions.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Random Forests are ensembles of decision trees built on bootstrap samples and random feature subsets. They reduce variance through averaging while maintaining low bias comparable to single trees.  

## Explanation  
Random Forests combine `T` trees. The prediction for a regression task is  
`avg(y_hat) = (1/T) * Σ_t y_hat_t`.  
Because each tree is trained on a different data subset and feature set, their errors are less correlated, so the ensemble variance shrinks roughly as `Var(ensemble) ≈ Var(tree)/T`.  
Bias is largely unchanged from a single tree; a deep tree has near‑zero bias, so the forest inherits that low bias while its variance is reduced.  

## Example  
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import numpy as np

X = np.random.randn(100, 5)
y = X @ np.array([1.5, -2.0, 0.5, 0, 0]) + np.random.randn(100)*0.1

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42)
rf.fit(X_train, y_train)
print("Test MSE:", ((rf.predict(X_test) - y_test)**2).mean())
```
A single deep decision tree on the same data would overfit, producing a higher MSE on unseen samples. The Random Forest’s averaging dampens the overfitting, lowering the error.  

## Why it matters in interviews  
Interviewers often ask how Random Forests achieve low variance and what trade‑offs remain. Understanding the averaging mechanism and its effect on bias/variance helps explain why forests perform well on noisy data. Candidates should be ready to discuss hyperparameters like `n_estimators`, `max_features`, and `max_depth`, and how they influence bias and variance.  

## Related terms  
- **Bagging** – bootstrap aggregating; the core technique behind Random Forests.  
- **Boosting** – sequentially weighted learning; contrasts with bagging’s parallel trees.  
- **Feature subsampling** – selecting a random subset of features per split; key to decorrelating trees.  
- **Out‑of‑bag error** – internal cross‑validation estimate using unseen bootstrap samples.  
- **OOB score** – metric derived from out‑of‑bag predictions, useful for hyperparameter tuning.  

## Frequently asked questions  
### How does Random Forest bias compare to a single decision tree?  
A Random Forest inherits the low bias of a fully grown tree; averaging does not increase bias but reduces variance.  

### Can Random Forests overfit?  
With enough trees and proper feature subsampling, overfitting is rare. However, very deep trees or too few features per split can still lead to high variance.  

### What is the role of `max_depth` in controlling bias?  
Increasing `max_depth` reduces bias by allowing more complex splits, but it also raises variance; the ensemble mitigates this trade‑off.
