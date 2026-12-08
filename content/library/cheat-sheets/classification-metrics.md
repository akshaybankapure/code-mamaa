---
title: Classification metrics cheat sheet
description: A concise cheat sheet covering confusion matrix, precision, recall, F1, ROC AUC, PR AUC, log loss, calibration, thresholds and metric selection for...
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Binary classification is the most common supervised task; this sheet summarises the core evaluation metrics, how to compute them, and when each is appropriate.  

## Confusion matrix & derived rates
| Symbol | Definition | Formula |
|--------|------------|---------|
| TP | True positives | – |
| FP | False positives | – |
| FN | False negatives | – |
| TN | True negatives | – |
| **Accuracy** | Overall correct rate | `(TP+TN) / (TP+FP+FN+TN)` |
| **Precision** | Positive predictive value | `TP / (TP+FP)` |
| **Recall** (Sensitivity) | True positive rate | `TP / (TP+FN)` |
| **Specificity** | True negative rate | `TN / (TN+FP)` |
| **FPR** | False positive rate | `FP / (FP+TN)` |
| **FNR** | False negative rate | `FN / (FN+TP)` |

*Rules of thumb*  
- Use **precision** when false positives are costly (e.g., spam filter).  
- Use **recall** when false negatives are costly (e.g., disease screening).  

### Code snippet
```python
import numpy as np
def confusion(y_true, y_pred):
    tp = np.sum((y_true==1) & (y_pred==1))
    fp = np.sum((y_true==0) & (y_pred==1))
    fn = np.sum((y_true==1) & (y_pred==0))
    tn = np.sum((y_true==0) & (y_pred==0))
    return tp, fp, fn, tn
```

## F1 score and its variants
- **F1** = `2 * (precision * recall) / (precision + recall)` – harmonic mean, balances precision & recall.  
- **Fβ** = `(1+β²) * (precision * recall) / (β²*precision + recall)` – weight recall β times more (`β>1`) or precision (`β<1`).  

*Rules of thumb*  
- Default to **F1** for balanced importance.  
- Use **F2** for recall‑heavy tasks (e.g., medical alerts).  

## ROC AUC
- **ROC curve** plots TPR vs FPR for all thresholds.  
- **AUC** = probability that a randomly chosen positive scores higher than a negative.  
- Computation: `sklearn.metrics.roc_auc_score(y_true, y_score)`.

*When to use*  
- Class distribution roughly balanced.  
- Decision threshold will be tuned later; AUC is threshold‑independent.  

*Limitations*  
- Insensitive to class imbalance; because the false‑positive rate is computed relative to the large number of negatives, a model can achieve a high AUC even if it performs poorly on the minority class.

## PR AUC (Precision‑Recall AUC)
- Plots precision vs recall across thresholds.  
- More informative than ROC AUC when positives are rare.  

*Rules of thumb*  
- Prefer **PR AUC** for imbalanced data (positives < 10 %).  
- A higher baseline precision equals the positive class prevalence; subtract that baseline to gauge improvement.

## Log loss (cross‑entropy)
- Measures calibration of predicted probabilities.  
- Formula: `- (1/N) * Σ [ y_i * log(p_i) + (1-y_i) * log(1-p_i) ]`.  

*When to use*  
- Probabilistic outputs are needed (e.g., ranking, expected cost).  
- Lower log loss implies better calibrated probabilities.

### Quick calibration check
```python
from sklearn.calibration import calibration_curve
prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10)
```

## Threshold selection
| Goal | Recommended metric | Typical threshold rule |
|------|-------------------|------------------------|
| Maximize F1 | F1 | `threshold = argmax F1(thresh)` |
| Desired recall ≥ r | Recall | `threshold = max { t | recall(t) ≥ r }` |
| Cost-sensitive | Expected cost | `threshold = argmin (c_fp*FP + c_fn*FN)` |
| Balanced ROC | Youden’s J | `threshold = argmax (TPR - FPR)` |

*Rules of thumb*  
- Start with 0.5 for symmetric costs.  
- For rare positives, shift threshold down (e.g., 0.1) to improve recall.

## Metric choice for imbalanced data
| Situation | Metric |
|-----------|--------|
| Need well‑calibrated probabilities | Log loss + calibration plot |
| Ranking positives higher | PR AUC |
| Simple binary decision with asymmetric cost | Cost‑weighted accuracy or weighted Fβ |
| Model comparison without threshold | PR AUC (preferred) or ROC AUC (if imbalance modest) |
| Deployable threshold required | Optimize Fβ or cost‑sensitive loss on validation set |

*Rules of thumb*  
- **Never rely solely on accuracy** when the minority class < 20 %.  
- Use **class weighting** or **sampling** during training, then evaluate with the metric that matches the business objective.

## Quick self-test
- **Q1:** What does a high ROC AUC but low PR AUC indicate?  
  **A:** Model separates classes overall but struggles to rank the rare positive class.
- **Q2:** How is F1 related to precision and recall?  
  **A:** Harmonic mean: `2*P*R/(P+R)`.
- **Q3:** Which metric is threshold‑independent?  
  **A:** ROC AUC and PR AUC.
- **Q4:** When is log loss preferable to accuracy?  
  **A:** When calibrated probabilities are required.
- **Q5:** How to choose a threshold that guarantees at least 90 % recall?  
  **A:** Pick the smallest threshold where recall ≥ 0.9 on validation data.

## Frequently asked questions
### How does class weighting affect the confusion matrix?
Weighting changes the training loss, not the prediction logic. After training, the confusion matrix is computed on hard class labels; weighting only influences the distribution of TP/FP/FN/TN indirectly via the learned decision boundary.

### Why can ROC AUC be misleading on highly imbalanced data?
ROC AUC treats TPR and FPR equally. When negatives dominate, a small number of false positives yields a tiny FPR, inflating the AUC even if the model rarely identifies positives. PR AUC reflects the precision drop caused by many false positives.

### What is the relationship between log loss and calibration?
Log loss penalises confident but wrong predictions heavily. A perfectly calibrated model (predicted probability equals true frequency) achieves the minimal possible log loss for its discrimination ability.

### Can I combine metrics, e.g., optimise for both AUC and log loss?
Yes. Multi‑objective optimisation (e.g., weighted sum of loss functions) or early‑stopping on a validation set that monitors both metrics can be used, but the final choice should align with the deployment objective.
