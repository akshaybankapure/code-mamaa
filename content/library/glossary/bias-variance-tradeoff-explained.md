---
title: Bias–variance trade‑off explained
description: Understand bias and variance components of prediction error, how they guide model choice, and interview questions around the trade‑off
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Bias and variance are the two main sources of error in a predictive model. Bias measures systematic deviation from the true function, while variance measures sensitivity to training data fluctuations.  

## Explanation  
In a supervised learning setting, the expected squared error of a model \( \hat{f}(x) \) on new data can be decomposed as  
`E[(y - \hat{f}(x))^2] = Bias^2 + Variance + Irreducible error`.  
Bias is high when the model is too simple to capture the underlying pattern; variance is high when the model is too flexible and overfits noise.  

Choosing a model involves balancing these terms. A high‑bias, low‑variance model (e.g., linear regression on a non‑linear problem) will underfit. A low‑bias, high‑variance model (e.g., deep neural net with few regularisation constraints) will overfit. Regularisation, feature engineering, and ensemble methods are common techniques to adjust this balance.  

## Example  
Suppose a dataset of 100 points is split into 5 folds. A linear model yields an average MSE of 10 with a standard deviation of 1 across folds (low variance, moderate bias). A deep network gives an average MSE of 4 but a standard deviation of 5 (low bias, high variance).  
```python
import numpy as np
np.mean([10,10,10,10,10]), np.std([10,10,10,10,10])  # (10, 0)
np.mean([-4,4,12,4,4]), np.std([-4,4,12,4,4])            # (4, 5.06)
```  

## Why it matters in interviews  
Interviewers often ask candidates to explain how they would diagnose overfitting or underfitting. Demonstrating an understanding of bias‑variance trade‑off shows you can justify model choices, select appropriate regularisers, and interpret cross‑validation results.  

## Related terms  
- **Regularisation** – techniques (L1/L2, dropout) that add a penalty to reduce variance.  
- **Ensemble methods** – bagging and boosting combine multiple models to lower variance or bias.  
- **Cross‑validation** – evaluates model stability across data splits, revealing variance.  
- **Hyperparameter optimisation** – tunes model capacity to balance bias and variance.  
- **Feature engineering fundamentals** – transforms data to reduce bias by capturing relevant patterns.  
- **Bias in data and models** – systematic errors arising from data collection or model assumptions.  

## Frequently asked questions  
### What is the difference between bias and variance?  
Bias is the error from erroneous assumptions in the learning algorithm; variance is the error from sensitivity to small fluctuations in the training set.  

### How does regularisation affect bias and variance?  
Regularisation adds a penalty term that discourages large weights, typically increasing bias slightly but reducing variance, leading to better generalisation.  

### Why do ensembles sometimes reduce bias?  
Bagging reduces variance by averaging predictions from models trained on different data subsets. Boosting sequentially focuses on hard examples, which can reduce both bias and variance depending on the base learner.
