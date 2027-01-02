---
title: Cross‑entropy loss for classification
description: Master binary, categorical and label‑smoothed cross‑entropy loss formulas, gradients, and concise PyTorch/Keras code snippets for interview preparation.
track: ml-fundamentals
updated: 2027-01-02
review: passed
---
Cross‑entropy quantifies the divergence between a model’s predicted probability distribution and the true label distribution. This cheat sheet lists the three most common variants, their gradients, practical implementation tips, and when to prefer each form.

## Binary cross‑entropy (BCE)  

| Symbol | Meaning |
|--------|---------|
| `y`    | ground‑truth label ∈ {0, 1} |
| `z`    | logit (pre‑sigmoid output) |
| `p`    | predicted probability for class 1, `p = σ(z)` |
| `σ`    | sigmoid, `σ(z)=1/(1+exp(-z))` |
| `N`    | batch size |

**Loss**: `bce = -[ y·log(p) + (1‑y)·log(1‑p) ]`  

**Gradient w.r.t. logit**: `∂bce/∂z = p - y`  

**PyTorch** (logits → loss)  
```python
import torch.nn as nn
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]))  # optional imbalance weight
loss = criterion(logits, targets.float())
```

**Keras**  
```python
model.compile(loss='binary_crossentropy', optimizer='adam')
# for logits use from_logits=True in tf.keras.losses.BinaryCrossentropy
```

*Rule of thumb*: use BCE for pure binary tasks or for independent multi‑label outputs (apply the loss per label). Add `pos_weight` when the positive class is < 10 % of the data.

## Categorical cross‑entropy (CCE)  

| Symbol | Meaning |
|--------|---------|
| `y_i`  | one‑hot target for class *i* |
| `z_i`  | logit for class *i* |
| `p_i`  | softmax probability, `p_i = exp(z_i)/Σ_j exp(z_j)` |
| `C`    | number of classes |

**Loss**: `cce = - Σ_i y_i·log(p_i)`  

**Gradient w.r.t. logit**: `∂cce/∂z_k = p_k - y_k`  

**PyTorch** (expects raw logits, integer targets)  
```python
criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 1.0]))  # class weighting optional
loss = criterion(logits, targets)   # targets shape (N,)
```

**Keras**  
```python
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
# use 'categorical_crossentropy' if targets are one‑hot
```

*Use CCE when each example belongs to exactly one of *C* mutually exclusive classes.*  

## Label‑smoothed cross‑entropy (LS‑CCE)  

Label smoothing distributes a small probability mass `ε` uniformly over all classes, preventing the model from assigning full confidence to any single class.

**Smoothed target**: `y_i^LS = (1‑ε)·y_i + ε/C`  

**Loss**: `ls_cce = - Σ_i y_i^LS·log(p_i)`  

**Gradient**: `∂ls_cce/∂z_k = p_k - y_k^LS`  

Typical `ε` values: 0.05 – 0.2 for large‑scale vision or language models.

**PyTorch implementation**  
```python
import torch.nn.functional as F

def label_smooth_ce(logits, targets, eps=0.1):
    n_classes = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)
    # start with ε/C for every class
    smooth = torch.full_like(log_probs, eps / n_classes)
    # set the true class to (1‑ε) + ε/C
    smooth.scatter_(1, targets.unsqueeze(1), 1 - eps + eps / n_classes)
    return -(smooth * log_probs).sum(dim=1).mean()
```

**Keras custom loss**  
```python
import tensorflow as tf
def ls_cce(eps=0.1):
    def loss(y_true, logits):
        y_smoothed = y_true * (1 - eps) + eps / tf.cast(tf.shape(y_true)[-1], tf.float32)
        return tf.keras.losses.categorical_crossentropy(y_smoothed, logits, from_logits=True)
    return loss
```

*Rule of thumb*: apply LS‑CCE when the dataset is noisy, when you observe over‑confident predictions, or when you need better probability calibration (see [calibration of probabilistic classifiers](/library/concepts/calibration-of-probabilistic-classifiers/)).

## Gradient sanity checklist  

| Situation | Expected gradient magnitude |
|-----------|-----------------------------|
| Perfect prediction (`p≈y`) for BCE/CCE | ≈ 0 |
| Correct class probability ≈ 1 for CCE | ≈ 0 |
| LS‑CCE with `ε=0.1` on correct class | ≈ p − (1 − ε) (≈ p − 0.9 for ε=0.1, ignoring ε/C) |
| Mismatched input type (probabilities into `CrossEntropyLoss`) | Large, often NaN |

If gradients stay large after many epochs, verify that you are feeding **logits** to the combined loss functions (`BCEWithLogitsLoss`, `CrossEntropyLoss`). Supplying already‑softmaxed probabilities doubles the softmax operation and destroys numerical stability.

## Practical tips & common defaults  

- **Numerical stability**: always prefer the “with‑logits” variants; they implement the log‑sum‑exp trick internally.  
- **Class imbalance**:  
  * BCE – use `pos_weight` or `weight` argument.  
  * CCE – supply a `weight` tensor per class.  
- **Learning‑rate schedules**: cosine annealing, step decay, or linear warm‑up work well with cross‑entropy; see [gradient descent variants and learning rate schedules](/library/cheat-sheets/gradient-descent-variants-learning-rate-schedules/).  
- **Regularisation**: combine cross‑entropy with L2 weight decay (default `weight_decay=1e-4` in many optimisers) or with dropout; for advanced needs explore [regularisation techniques beyond L1/L2](/library/concepts/regularisation-techniques-beyond-l1-l2/).  
- **Evaluation**: after training, inspect accuracy, F1, and calibration (reliability diagram). Use the [classification metrics cheat sheet](/library/cheat-sheets/classification-metrics/) for quick reference.  

## Quick self-test  

- **Q1**: Gradient of BCE w.r.t. logit?  
  **A**: `p - y`  

- **Q2**: Which PyTorch loss expects integer class indices?  
  **A**: `nn.CrossEntropyLoss`  

- **Q3**: How does label smoothing modify the target for the true class?  
  **A**: It becomes `1 − ε + ε/C` for the true class and `ε/C` for every other class.  

- **Q4**: When should you add `pos_weight`?  
  **A**: In binary problems with a strong class imbalance (positive class < 10 %).  

- **Q5**: Which loss combines sigmoid and BCE internally?  
  **A**: `nn.BCEWithLogitsLoss`  

## Frequently asked questions  

### Why does `CrossEntropyLoss` not require an explicit softmax layer?  
It computes `log_softmax` internally, which is more numerically stable than a separate softmax followed by a log. Supplying already‑softmaxed probabilities leads to overflow or NaN values.

### How does label smoothing improve calibration?  
By capping the maximum predicted probability at `1‑ε`, the model cannot become over‑confident. This reduces the Expected Calibration Error and often yields better log‑likelihood on held‑out data.

### Can BCE be used for a multi‑class problem with exclusive classes?  
No. BCE treats each class independently (multi‑label). For exclusive classes you must use CCE (or its smoothed variant) to model the categorical distribution correctly.

### What is a common mistake when mixing logits and probabilities?  
Feeding probabilities to a loss that expects logits (or vice‑versa) applies the softmax twice, causing exploding or vanishing gradients. Always match the loss API to the network output type.
