---
title: Loss functions for classification
description: Learn precise definitions, formulas, code examples, and interview relevance for cross‑entropy, focal, and hinge loss functions in classification.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Loss functions for classification are objective functions that quantify the discrepancy between predicted class probabilities or scores and the true labels, guiding optimisation in supervised learning.  
## Explanation  
Cross‑entropy loss measures the negative log‑likelihood of the true class under the model’s predicted distribution. For a single sample with true class \(y\) and predicted probability vector \(\hat{p}\), it is \(L_{CE} = -\log(\hat{p}_y)\). It is differentiable and encourages confident correct predictions.  

Focal loss extends cross‑entropy by down‑weighting easy examples: \(L_{FL} = - (1-\hat{p}_y)^\gamma \log(\hat{p}_y)\) where \(\gamma \ge 0\) controls the focusing effect. It is useful for highly imbalanced data.  

Hinge loss is used with margin‑based classifiers such as SVMs. For binary labels \(y \in \{-1,1\}\) and score \(s\), the loss is \(L_{H} = \max(0, 1 - y s)\). It penalises predictions that lie within the margin or on the wrong side.  

## Example  
```python
import numpy as np

# Cross‑entropy
y_true = np.array([0, 1, 0])
y_pred = np.array([[0.7, 0.3], [0.4, 0.6], [0.9, 0.1]])
ce = -np.log(y_pred[np.arange(3), y_true]).mean()
print('Cross‑entropy:', ce)

# Focal loss (γ=2)
gamma = 2
fl = -((1 - y_pred[np.arange(3), y_true])**gamma *
       np.log(y_pred[np.arange(3), y_true])).mean()
print('Focal loss:', fl)

# Hinge loss (binary)
y_binary = np.array([-1, 1, -1])
scores = np.array([0.8, -0.5, 0.3])
hinge = np.maximum(0, 1 - y_binary * scores).mean()
print('Hinge loss:', hinge)
```

## Why it matters in interviews  
Interviewers ask about loss choice to assess understanding of optimisation dynamics, class imbalance handling, and margin theory. Knowing how gradients behave for each loss helps explain regularisation and convergence behaviour. Demonstrating code that implements or visualises these losses shows practical competence.  

## Related terms  
- **Log‑loss** – synonym for cross‑entropy in binary classification.  
- **Softmax** – normalises logits into a probability distribution used with cross‑entropy.  
- **Margin** – distance from decision boundary, central to hinge loss.  
- **Imbalanced data** – scenario where focal loss is advantageous.  
- **Regularisation** – techniques such as L1/L2 that influence loss landscapes.  
- **Calibration** – property of probabilistic outputs, often evaluated after cross‑entropy training.  

### Frequently asked questions  
#### What is the difference between cross‑entropy and log‑loss?  
Log‑loss is the binary form of cross‑entropy; it applies when there are only two classes. Cross‑entropy generalises to multi‑class settings using the softmax output.  

#### When should I use focal loss instead of cross‑entropy?  
Use focal loss when the dataset is highly imbalanced and many samples are easy to classify, as it reduces the influence of well‑classified examples and focuses learning on hard cases.  

#### How does hinge loss relate to SVMs?  
Hinge loss is the loss function underlying linear SVMs; it enforces a margin of at least 1 between classes, leading to sparse support vectors and a robust decision boundary.
