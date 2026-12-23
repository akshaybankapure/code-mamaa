---
title: L1 vs L2 regularization
description: Master interview prep on L1 vs L2 regularisation – mathematical differences, sparsity effects, and when to choose each for model selection.
track: ml-fundamentals
updated: 2026-12-23
review: passed
---
L1 and L2 regularisation appear in many senior‑level interviews for ML engineers, data scientists, and applied research roles. Candidates may be asked to derive the penalty terms, discuss sparsity, or decide which norm fits a given production scenario. Use this page to rehearse concise, technically accurate answers and to anticipate deeper follow‑ups.  

## What interviewers are looking for  

- Clear definition of the L1 and L2 penalty and their gradient forms.  
- Understanding of how each norm influences coefficient magnitude and sparsity.  
- Ability to connect regularisation strength to the bias‑variance trade‑off.  
- Practical experience tuning λ (or α) via cross‑validation and interpreting validation curves.  
- Insight into when to prefer one norm over the other, including computational and interpretability considerations.  

## Interview questions and answers  

### 1. What is the mathematical form of the L1 and L2 regularisation terms added to a loss function?  

**Answer:**  
For a parameter vector **w**, the L1 penalty is `λ * sum_i |w_i|` and the L2 penalty is `λ * sum_i w_i^2`. When added to a base loss `L( w )`, the regularised objectives become `L( w ) + λ * ||w||_1` and `L( w ) + λ * ||w||_2^2` respectively. The gradient of the L1 term is `λ * sign(w_i)` (sub‑gradient at zero), while the L2 gradient is `2λ * w_i`.  

**Follow-up:** How does the sub‑gradient at zero affect optimisation algorithms?  

### 2. Explain how L1 regularisation promotes sparsity in the learned model.  

**Answer:**  
L1 adds a constant penalty per unit magnitude, creating a “diamond‑shaped” contour in parameter space. When intersected with the elliptical contours of the loss, the optimum often lies on an axis, forcing some coefficients to exactly zero. This hard thresholding effect yields a sparse solution, useful for feature selection and interpretability.  

**Follow-up:** Compare the sparsity effect of L1 with that of an L0 “count” penalty.  

### 3. Contrast the bias‑variance impact of increasing λ for L1 versus L2.  

**Answer:**  
Increasing λ shrinks coefficients, raising bias but reducing variance for both norms. With L2, shrinkage is smooth; all weights are reduced proportionally, so variance drops steadily. With L1, the abrupt zeroing of coefficients can cause a sharper bias increase once features are dropped, but variance may fall more quickly if irrelevant features are eliminated. The net effect depends on the true sparsity of the underlying signal.  

**Follow-up:** Which norm would you choose if you suspect many irrelevant features?  

### 4. In a linear regression problem with 10,000 features but only 200 samples, which regulariser is more appropriate and why?  

**Answer:**  
L1 is generally preferable because the high‑dimensional setting benefits from automatic feature selection; setting many coefficients to zero mitigates over‑fitting and improves interpretability. L2 would still regularise but would keep all features, leading to a dense model that may over‑fit given the limited data.  

**Follow-up:** How would you validate that the chosen regulariser improves generalisation?  

### 5. Describe how you would tune the regularisation strength λ in practice.  

**Answer:**  
I would define a grid (e.g., log‑space from 1e‑5 to 1e2) and perform k‑fold cross‑validation, recording the validation metric (RMSE for regression or AUC for classification). Plotting λ versus metric reveals a U‑shaped curve; the λ at the minimum validation error balances bias and variance. For large datasets, I might use a held‑out validation set or Bayesian optimisation to reduce compute.  

**Follow-up:** What pitfalls can arise when the validation curve is flat across a wide λ range?  

### 6. How does the choice between L1 and L2 affect optimisation convergence, especially with stochastic gradient descent?  

**Answer:**  
L2 yields a smooth, differentiable penalty, so SGD updates are stable and benefit from momentum or adaptive learning rates. L1 introduces a non‑differentiable point at zero; the sub‑gradient can cause oscillations around zero, slowing convergence. Proximal gradient methods (e.g., ISTA/FISTA) or coordinate descent are often used for L1 to handle the sparsity-inducing step efficiently.  

**Follow-up:** Which optimisation variant would you recommend for a large‑scale logistic regression with L1?  

### 7. Provide a short Python example that fits a logistic regression model with both L1 and L2 using scikit‑learn, and extracts the number of non‑zero coefficients for each.  

**Answer:**  
```python
from sklearn.linear_model import LogisticRegression
import numpy as np

X, y = ...  # assume prepared data
model_l1 = LogisticRegression(penalty='l1', solver='saga', C=1.0, max_iter=1000)
model_l2 = LogisticRegression(penalty='l2', solver='lbfgs', C=1.0, max_iter=1000)

model_l1.fit(X, y)
model_l2.fit(X, y)

nnz_l1 = np.sum(model_l1.coef_ != 0)
nnz_l2 = np.sum(model_l2.coef_ != 0)
print('L1 non‑zero:', nnz_l1, 'L2 non‑zero:', nnz_l2)
```  

**Follow-up:** How would you modify the code to perform cross‑validation over C values?  

### 8. In a neural network, why is weight decay (L2) often preferred over L1, and what is the practical effect of the decay factor?  

**Answer:**  
Weight decay adds `λ * ||w||_2^2` to the loss, which translates to a simple multiplicative shrinkage of weights after each gradient step (`w ← w - η∇L - ηλw`). This is computationally cheap and preserves smooth gradients, essential for deep nets. L1 would require a proximal step and could zero out many weights, potentially destabilising training and harming representation learning. The decay factor λ controls how aggressively weights are pulled toward zero, acting as a continuous regulariser.  

**Follow-up:** How does weight decay interact with batch‑normalisation?  

### 9. Suppose you have a linear model with highly correlated features. How does L2 regularisation behave compared to L1 in this scenario?  

**Answer:**  
L2 distributes the penalty across correlated features, shrinking them together while keeping them in the model (the “ridge” effect). This reduces variance without discarding any predictor. L1, however, tends to select one feature from a correlated group and set the rest to zero, leading to arbitrary feature selection that may be unstable across data splits. Therefore, when interpretability of all correlated predictors is needed, L2 is safer.  

**Follow-up:** What hybrid approach can combine the strengths of both norms?  

### 10. Design a regularisation strategy for a production recommendation system that must be both accurate and explainable.  

**Answer:**  
I would start with L1 regularisation on the linear component to enforce sparsity, making the contribution of each item or user feature transparent. For the deep component (e.g., embeddings), I would apply L2 weight decay to stabilise training without zeroing dimensions, preserving expressive power. Hyperparameters would be tuned via time‑series cross‑validation to respect temporal leakage. Finally, I would monitor feature importance using SHAP or similar methods to verify that sparsity aligns with business interpretability goals.  

**Follow-up:** How would you monitor and mitigate drift in the sparsity pattern over time?  

### 11. Explain the relationship between L2 regularisation and Bayesian priors.  

**Answer:**  
L2 regularisation corresponds to a Gaussian prior on the weights: `p(w) ∝ exp(-λ * ||w||_2^2)`. Maximising the posterior (MAP) under this prior adds the L2 penalty to the likelihood loss. The variance of the Gaussian prior is inversely proportional to λ, so larger λ encodes stronger belief that weights should be near zero. This Bayesian view clarifies why L2 shrinks all coefficients smoothly.  

**Follow-up:** What prior corresponds to L1 regularisation?  

### 12. When might you deliberately avoid any explicit regularisation and rely on early stopping instead?  

**Answer:**  
If training is computationally expensive and the model exhibits rapid over‑fitting, early stopping can act as an implicit regulariser by halting before the loss on the validation set deteriorates. This is common in deep learning where adding L1 can hinder gradient flow. However, early stopping does not guarantee sparsity or parameter shrinkage, so it is unsuitable when interpretability or feature selection is required.  

**Follow-up:** How would you combine early stopping with weight decay in practice?  

## Red flags in answers  

- Claiming L1 always yields a “better” model without qualifying the data sparsity or interpretability context.  
- Stating that L2 “prevents over‑fitting” without mentioning its effect on bias or the need to tune λ.  
- Mixing up the gradient formulas (e.g., forgetting the factor 2 for L2).  
- Suggesting that regularisation eliminates the need for cross‑validation.  
- Ignoring optimisation challenges of L1 (e.g., sub‑gradient handling) and recommending plain SGD.  
- Providing code that uses `penalty='elasticnet'` without explaining the mixing parameter, which deviates from the pure L1/L2 focus.  

These points indicate superficial understanding and may lead interviewers to probe deeper.
