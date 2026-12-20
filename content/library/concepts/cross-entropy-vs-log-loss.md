---
title: Cross‑entropy vs. log‑loss interpretation
description: Learn the precise relationship between cross‑entropy and log‑loss, when each term is used, and how to apply them correctly in classification tasks.
track: stats-experimentation
updated: 2026-12-20
review: passed
---
Cross‑entropy and log‑loss are two names for the same loss function used to train and evaluate probabilistic classifiers. They measure the discrepancy between the true class distribution and the model’s predicted probabilities; a lower value indicates better calibrated predictions, which directly impacts model selection and downstream decision making.

## Intuition

Both terms arise from information theory. Cross‑entropy quantifies the average number of bits needed to encode the true labels when we use a coding scheme based on the predicted probabilities. If the model assigns high probability to the correct class, the encoded message is short (low loss). Log‑loss is simply the negative logarithm of the likelihood of the observed labels under the model; it is the same quantity expressed per‑sample rather than per‑bit. In binary classification the loss reduces to `- [y log(p) + (1‑y) log(1‑p)]`, where `y` is the true label (0 or 1) and `p` is the model’s predicted probability of class 1. For multi‑class problems the formula generalises to a sum over classes. Intuitively, the loss penalises confident but wrong predictions heavily, while rewarding confident correct predictions.

## How it works

1. **Model outputs** – For each instance the classifier produces a probability vector `p = [p1, …, pK]` that sums to 1 (softmax for K‑class, sigmoid for binary).  
2. **True distribution** – Represent the ground‑truth label as a one‑hot vector `y = [y1, …, yK]` where `yk = 1` for the correct class and 0 otherwise.  
3. **Cross‑entropy per sample** – Compute  

   `CE(y, p) = - Σ_k yk * log(pk)`  

   Because only the term for the true class survives, this simplifies to `-log(p_correct)`.  
4. **Log‑loss** – The term “log‑loss” is used almost exclusively in binary settings, but mathematically it is identical to the binary cross‑entropy:  

   `LL(y, p) = -[ y * log(p) + (1‑y) * log(1‑p) ]`.  

5. **Batch loss** – Average the per‑sample loss over a batch of size `N`:  

   `L = (1/N) Σ_i CE(y_i, p_i)`.  

   This is the objective minimised by gradient‑based optimisers.  
6. **Gradient** – For binary cross‑entropy the gradient w.r.t. the logit `z` (pre‑sigmoid) is `p - y`. This simple form explains why cross‑entropy pairs naturally with sigmoid/softmax activations.  

### Relationship to other metrics

- **Brier score** is the mean squared error between `y` and `p`; it is less sensitive to extreme mis‑predictions than cross‑entropy.  
- **Hinge loss** (used with SVMs) does not require calibrated probabilities; it only cares about margin violations.  

Thus cross‑entropy/log‑loss is the go‑to loss when probability calibration matters, such as in ranking, risk assessment, or when the loss feeds into downstream Bayesian updates.

## Worked example

Suppose we have a binary classifier that outputs the following probabilities for five instances:

| i | y (true) | p (predicted P(class = 1)) |
|---|----------|----------------------------|
| 1 | 1        | 0.9                        |
| 2 | 0        | 0.2                        |
| 3 | 1        | 0.6                        |
| 4 | 0        | 0.4                        |
| 5 | 1        | 0.1                        |

The log‑loss for each instance is:

```python
import numpy as np

y = np.array([1, 0, 1, 0, 1])
p = np.array([0.9, 0.2, 0.6, 0.4, 0.1])

eps = 1e-15                # avoid log(0)
p = np.clip(p, eps, 1-eps)

log_loss = -(y*np.log(p) + (1-y)*np.log(1-p))
print(log_loss)
print("Mean log‑loss:", log_loss.mean())
```

Output:

```
[0.10536052 0.22314355 0.51082562 0.51082562 2.30258509]
Mean log‑loss: 0.730549
```

The fifth example dominates the average because the model assigned only 10 % probability to the true class. If we improve that prediction to 0.7, the mean log‑loss drops to about 0.34, illustrating the heavy penalty for confident errors.

For a three‑class problem, the same computation uses `softmax` probabilities and the one‑hot encoding of labels:

```python
logits = np.array([[2.0, 0.5, -1.0],
                   [0.2, 1.5, 0.3]])          # shape (2,3)
p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

y_onehot = np.array([[1,0,0],
                     [0,1,0]])

cross_entropy = -np.sum(y_onehot * np.log(p), axis=1)
print("Per‑sample CE:", cross_entropy)
print("Mean CE:", cross_entropy.mean())
```

## When to use it and trade‑offs

| Scenario | Preferred loss | Reason |
|----------|----------------|--------|
| Probabilistic output needed (e.g., risk scores) | Cross‑entropy / log‑loss | Directly optimises calibrated probabilities |
| Binary classification with class imbalance (use weighting) | Weighted log‑loss | Simple to incorporate class weights |
| Need a margin‑based loss for SVM‑style models | Hinge loss | Encourages large margins, not probability calibration |
| Very noisy labels, want robustness to outliers | Brier score or MAE‑based loss | Less steep penalty for extreme errors |
| Evaluation metric is AUC, not probability accuracy | Any loss (cross‑entropy still fine) but monitor AUC separately | AUC is rank‑based; loss still guides training |

Cross‑entropy is differentiable and convex for logistic regression, leading to efficient optimisation. However, it can be numerically unstable if probabilities are exactly 0 or 1; clipping or using log‑sum‑exp tricks mitigates this.

## Common mistakes

1. **Confusing loss with metric** – Cross‑entropy is a training objective; reporting it as the final performance metric can be misleading because it is scale‑dependent. Use accuracy, AUC, or calibration measures alongside it.  
2. **Omitting clipping** – Computing `log(0)` yields `-inf` and breaks training. Always clip predictions to a small epsilon (e.g., `1e-15`).  
3. **Applying binary log‑loss to multi‑class outputs** – Use softmax cross‑entropy instead of applying the binary formula independently to each class.  
4. **Forgetting class weights** – In imbalanced data, unweighted cross‑entropy will bias toward the majority class. Incorporate `weight` arguments in libraries or manually scale the loss.  
5. **Interpreting lower loss as better calibration without verification** – A model can achieve low loss by over‑confident predictions that happen to match the training set. Validate calibration with reliability diagrams or Brier score.  

## How interviewers test this

*Typical questions*  
- “Explain the difference between cross‑entropy and log‑loss.”  
- “Derive the gradient of binary cross‑entropy with respect to the logits.”  
- “When would you prefer log‑loss over hinge loss?”  

*A strong answer* should:  
1. State that they are mathematically identical, with terminology depending on binary vs. multi‑class context.  
2. Show the formula `-y log(p) - (1‑y) log(1‑p)` and its multi‑class counterpart.  
3. Mention the connection to maximum likelihood estimation for a Bernoulli or categorical distribution.  
4. Discuss calibration, class weighting, and numerical stability.  

*Typical follow‑ups*  
- “How would you modify the loss for severe class imbalance?” → discuss weighting or focal loss.  
- “What happens if the model outputs exactly 0 or 1?” → explain clipping and log‑sum‑exp.  
- “Can you compare cross‑entropy to Brier score in terms of sensitivity to outliers?” → note the steeper penalty of log‑loss.  

Interviewers may also ask you to write a short snippet that computes the loss, or to explain why cross‑entropy pairs naturally with softmax.

## Frequently asked questions

### What is the formal statistical interpretation of cross‑entropy?
Cross‑entropy is the expected negative log‑likelihood of the true distribution under the model distribution. Minimising it is equivalent to maximum likelihood estimation for Bernoulli (binary) or categorical (multi‑class) outcomes.

### Is log‑loss always the same as binary cross‑entropy?
Yes, in binary classification the two names refer to the same expression. Some libraries expose it as `log_loss` while others call it `binary_crossentropy`.

### Why does cross‑entropy encourage calibrated probabilities?
Because it directly penalises the log‑probability assigned to the true class. The optimal solution under infinite data is the true conditional probability `P(y=1|x)`, yielding perfect calibration.

### How does class weighting modify the loss?
Each term is multiplied by a weight `w_k` for class `k`: `CE_weighted = - Σ_k w_k y_k log(p_k)`. This up‑weights rare classes, making the optimiser treat their errors as more costly.

### Can cross‑entropy be used for regression?
No. Cross‑entropy assumes a categorical probability distribution. For regression, losses such as mean squared error or quantile loss are appropriate.

### How does cross‑entropy relate to AUC‑ROC?
They optimise different aspects: cross‑entropy improves probability calibration, while AUC‑ROC measures ranking quality. A model with low cross‑entropy usually has high AUC, but the relationship is not guaranteed; monitoring both is advisable.
