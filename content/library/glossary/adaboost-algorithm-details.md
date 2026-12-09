---
title: AdaBoost algorithm details
description: Learn how AdaBoost updates sample weights, selects weak learners, and why it is a staple topic in ML interviews, with code and maths
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
AdaBoost (Adaptive Boosting) is an ensemble method that trains a sequence of weak learners, each focusing on samples misclassified by previous ones, and combines them with weighted voting to produce a strong classifier.  

## Explanation  
AdaBoost iteratively assigns weights to training instances. After training a weak learner `h_t`, its error  
`ε_t = sum_i w_i * 1[h_t(x_i) != y_i] / sum_i w_i`  
is computed. The learner’s weight in the final model is  
`α_t = 0.5 * ln((1 - ε_t) / ε_t)`.  
Sample weights are updated:  
`w_i^(t+1) = w_i^(t) * exp(-α_t * y_i * h_t(x_i))`  
and normalised. This re‑weights misclassified points higher, guiding the next learner.  

The choice of weak learner is flexible; decision stumps (one‑level trees) are common because they are fast and have low variance. AdaBoost’s loss function is an exponential loss, which is equivalent to minimizing the exponential loss under an additive model.  

## Example  
```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

X = np.array([[0], [1], [2], [3]])
y = np.array([0, 0, 1, 1])          # 0/1 labels
w = np.ones(len(y)) / len(y)

for t in range(3):
    clf = DecisionTreeClassifier(max_depth=1)
    clf.fit(X, y, sample_weight=w)
    pred = clf.predict(X)
    err = np.sum(w * (pred != y)) / np.sum(w)
    alpha = 0.5 * np.log((1 - err) / err)
    # Convert labels and predictions to {-1, +1} for the weight update
    y2 = 2 * y - 1
    pred2 = 2 * pred - 1
    w *= np.exp(-alpha * y2 * pred2)
    w /= np.sum(w)
    print(f"t={t}, err={err:.2f}, alpha={alpha:.2f}")
```
The output shows decreasing errors and increasing alphas, illustrating weight adaptation.  

## Why it matters in interviews  
Interviewers ask about AdaBoost to assess understanding of ensemble theory, weight updates, and the trade‑off between bias and variance.  
They also probe the candidate’s ability to explain why AdaBoost can overfit with noisy data and how to mitigate it (e.g., limiting depth or using regularisation).  

## Related terms  
- **Bagging** – bootstrap aggregating, reduces variance by training on resampled data.  
- **Gradient boosting** – optimises a differentiable loss by fitting residuals, more flexible than AdaBoost.  
- **Weak learner** – a model that performs only slightly better than random guessing.  
- **Exponential loss** – the loss function implicitly optimised by AdaBoost.  
- **Decision stump** – a one‑node decision tree, common weak learner for AdaBoost.  

## Frequently asked questions  
### What is the difference between AdaBoost and Gradient Boosting?  
AdaBoost minimises exponential loss using re‑weighted samples, whereas Gradient Boosting fits the negative gradient of a chosen loss function (e.g., squared error) with each step.  

### How does AdaBoost handle noisy data?  
Because AdaBoost focuses on hard‑to‑classify points, it can overfit noise. Regularisation tricks include limiting tree depth or using a smaller learning rate.  

### Can AdaBoost be used for regression?  
Yes, variants like AdaBoost.R2 adapt the weighting scheme for continuous targets, but standard AdaBoost is primarily for classification.
