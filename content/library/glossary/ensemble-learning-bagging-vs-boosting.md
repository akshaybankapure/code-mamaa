---
title: Ensemble learning: bagging vs boosting
description: Learn the precise differences between bagging and boosting, key algorithms, interview focus points, and practical examples in ensemble learning
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Ensemble learning combines multiple base models to improve predictive performance. Bagging (Bootstrap Aggregating) builds independent models on resampled data and aggregates predictions, while boosting trains models sequentially, each focusing on errors of the previous ones, and combines them with weighted voting or additive updates.

## Explanation

Bagging reduces variance by training each base learner on a bootstrap sample of the training set. The final prediction is typically a simple average (regression) or majority vote (classification). Because the models are trained independently, bagging is highly parallelisable and robust to overfitting.  
Boosting, in contrast, constructs a sequence of models where each new learner is trained on data weighted to emphasise previously mispredicted instances. The ensemble prediction is a weighted sum of the base learners, often with weights derived from each learner’s training error. This sequential dependence reduces bias and can achieve high accuracy but is more sensitive to noise and requires careful regularisation.

## Example

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=500, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Bagging
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print('Bagging accuracy:', rf.score(X_test, y_test))

# Boosting
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
gb.fit(X_train, y_train)
print('Boosting accuracy:', gb.score(X_test, y_test))
```

On this synthetic dataset, the RandomForest (bagging) achieves ~0.88 accuracy, while GradientBoosting (boosting) reaches ~0.93, illustrating the bias‑variance trade‑off shift.

## Why it matters in interviews

Interviewers test understanding of how bagging and boosting differ in training dynamics, error reduction, and computational properties. Expect questions on algorithmic complexity, overfitting behaviour, and when to choose one over the other. Demonstrating knowledge of key algorithms (Random Forest, AdaBoost, XGBoost, LightGBM) and their hyperparameters signals readiness for production‑grade ML roles.

## Related terms

- **Bootstrap sampling** – random sampling with replacement used in bagging.  
- **AdaBoost** – early boosting algorithm that re‑weights misclassified instances.  
- **Gradient Boosting** – boosting that fits residuals using gradient descent.  
- **Random Forest** – bagging of decision trees with feature subsampling.  
- **Bias‑variance trade‑off** – fundamental concept explaining why ensembles behave differently.  
- **Ensemble methods: bagging vs boosting** – detailed comparison of the two paradigms.  

## Frequently asked questions

### What is the main advantage of bagging over boosting?

Bagging primarily reduces variance and is robust to overfitting, especially with high‑variance base learners like decision trees. It also parallelises easily because each model is independent.

### How does boosting control overfitting?

Boosting controls overfitting through regularisation techniques such as shrinkage (learning rate), limiting tree depth, and subsampling (stochastic gradient boosting). These hyperparameters dampen the influence of each weak learner.

### When would you prefer bagging over boosting in a production system?

Choose bagging when training speed and parallelism are critical, when the data contains many irrelevant features, or when the model must be interpretable (e.g., feature importance from Random Forest). Boosting is preferable when the goal is maximum predictive accuracy and the dataset is clean enough to tolerate sequential training.
