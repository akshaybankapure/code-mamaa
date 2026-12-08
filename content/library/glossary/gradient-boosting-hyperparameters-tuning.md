---
title: Gradient‑boosting hyperparameters tuning
description: Learn how gradient‑boosting hyperparameters like learning rate, max depth, and subsample control bias‑variance trade‑off, over‑fitting, and interview questions.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Gradient‑boosting hyperparameters tuning refers to the process of selecting values for parameters that shape the structure and learning dynamics of a gradient‑boosted tree model, such as learning rate, max depth, and subsample. These settings balance model complexity against generalisation performance, directly influencing over‑fitting risk.  

## Explanation  
Gradient‑boosting builds an ensemble of weak learners sequentially. The learning rate (α) scales each learner’s contribution: `F_t(x) = F_{t-1}(x) + α * h_t(x)`. A small α requires more trees but reduces variance.  
Max depth limits the depth of each decision tree, controlling the number of splits. Deeper trees capture more interactions but increase variance. Subsample (fraction of training data used per tree) introduces randomness akin to bagging; a value <1 reduces over‑fitting but may increase bias.  

## Example  
```python
from sklearn.ensemble import GradientBoostingClassifier
gb = GradientBoostingClassifier(
    learning_rate=0.05,   # small step size
    n_estimators=200,     # more trees compensate
    max_depth=4,          # shallow trees
    subsample=0.8         # 80% of data per tree
)
gb.fit(X_train, y_train)
```
The effect of these hyperparameters depends on the dataset; typical practice is to tune them via cross‑validation.  

## Why it matters in interviews  
Interviewers often ask how to prevent over‑fitting in gradient‑boosted models. Understanding the trade‑offs of learning rate, depth, and subsample shows mastery of bias‑variance control and optimisation. Candidates who can explain these hyperparameters in the context of [Bias-variance trade-off explained](/library/concepts/bias-variance-tradeoff/) and relate them to practical tuning strategies demonstrate readiness for production‑grade ML work.  

## Related terms  
- **Learning rate** – step size for boosting updates.  
- **Max depth** – maximum tree depth, limits interaction order.  
- **Subsample** – fraction of data used per tree, introduces stochasticity.  
- **Early stopping** – halts training when validation error stops improving (implemented via `validation_fraction` and `n_iter_no_change`).  
- **Regularisation** – techniques such as shrinkage (learning_rate), subsample, and tree‑level complexity parameters (`max_depth`, `min_samples_leaf`, etc.) to reduce over‑fitting. L1/L2 regularisation is not available in scikit‑learn’s GradientBoostingClassifier.  
- **Ensemble methods** – bagging vs boosting distinctions.  

## Frequently asked questions  
### What is the effect of a very small learning rate?  
A small learning rate forces the model to learn slowly, requiring more trees to reach comparable training error. It reduces variance but can increase training time and risk of under‑fitting if too few trees are used.  

### How does subsample < 1 help with over‑fitting?  
Using a subsample fraction less than one means each tree sees a different subset of data, similar to bagging. This decorrelates trees, lowering variance and improving generalisation, at the cost of slightly higher bias.  

### When should max depth be set to a high value?  
Set a higher max depth when the data contains complex, high‑order interactions that shallow trees cannot capture, and when cross‑validation shows low variance. However, always monitor for over‑fitting, especially with small datasets.
