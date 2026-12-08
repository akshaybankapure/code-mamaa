---
title: Support Vector Machine kernel tricks
description: Learn how SVM kernels transform data, examples of kernel functions, and why kernel choice is a common interview topic for ML engineers.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Support Vector Machine kernel tricks refer to mapping input data into higher‑dimensional spaces via a kernel function, allowing linear separation in that space without explicit transformation.  

## Explanation  
The kernel trick replaces the dot product in the SVM optimisation with a kernel function `K(x, x') = φ(x)·φ(x')`, where `φ` is an implicit feature map. Common kernels include the linear kernel `K(x, x') = x·x'`, the polynomial kernel `K(x, x') = (γ x·x' + r)^d`, and the radial basis function (RBF) `K(x, x') = exp(-γ ||x - x'||²)`. Choosing `γ` and `d` controls the complexity of the decision boundary; large `γ` leads to tighter boundaries, while higher `d` increases polynomial interaction terms.  

## Example  
```python
from sklearn.svm import SVC
import numpy as np

X = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
y = np.array([0, 0, 1, 1])

# Linear SVM
clf_lin = SVC(kernel='linear')
clf_lin.fit(X, y)

# RBF SVM with γ=1
clf_rbf = SVC(kernel='rbf', gamma=1)
clf_rbf.fit(X, y)
```
The linear model separates the two classes with a single line, whereas the RBF model learns a curved boundary that captures non‑linear patterns.  

## Why it matters in interviews  
Interviewers ask about kernel choice to gauge understanding of bias‑variance trade‑off and model flexibility. They also test knowledge of how kernel parameters affect training time and overfitting, and whether the candidate can justify a kernel choice based on data characteristics.  

## Related terms  
- **Linear kernel** – no feature mapping, equivalent to standard SVM.  
- **Polynomial kernel** – captures interactions up to degree `d`.  
- **RBF kernel** – maps to infinite‑dimensional space, controlled by `γ`.  
- **Kernel trick** – avoids explicit computation of `φ(x)`.  
- **Hyperparameter optimisation techniques** – methods to tune `γ`, `d`, and regularisation.  
- **Regularisation techniques beyond L1/L2** – e.g., adjusting the penalty parameter `C` or using different kernel functions; dropout and early stopping are not used with SVMs.  

## Frequently asked questions  
### What is the role of the regularisation parameter `C` in kernel SVMs?  
`C` controls the trade‑off between margin width and classification error. A large `C` penalises misclassifications heavily, leading to a narrower margin that may overfit; a small `C` allows more errors but can improve generalisation.  

### How does the RBF kernel relate to distance in input space?  
The RBF kernel decays exponentially with squared Euclidean distance. Points close together have kernel values near 1, while distant points approach 0, effectively creating a local neighbourhood influence.  

### When should I prefer a linear kernel over a non‑linear one?  
If the data is linearly separable or high‑dimensional with many features, a linear kernel is computationally cheaper and less prone to overfitting. Non‑linear kernels are preferable when the decision boundary is expected to be complex and the dataset size is moderate.
