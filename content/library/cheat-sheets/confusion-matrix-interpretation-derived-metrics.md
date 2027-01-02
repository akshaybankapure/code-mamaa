---
title: Confusion matrix interpretation and derived metrics
description: Learn to read a confusion matrix, compute accuracy, precision, recall, F1, MCC and ROC‑AUC with NumPy, and know when each metric is appropriate.
track: ml-fundamentals
updated: 2027-01-02
review: passed
---
The sheet summarises binary‑classification fundamentals: definitions of TP, FP, TN, FN, derived scores, NumPy implementations and practical usage tips for interviews.

## Confusion matrix basics  

| Symbol | Meaning | Typical notation |
|--------|---------|------------------|
| TP | True Positives – correctly predicted positives | `tp` |
| FP | False Positives – predicted positive but actually negative | `fp` |
| TN | True Negatives – correctly predicted negatives | `tn` |
| FN | False Negatives – predicted negative but actually positive | `fn` |

**NumPy extraction** (assume `y_true`, `y_pred` are 0/1 arrays):

```python
tp = np.sum((y_true == 1) & (y_pred == 1))
fp = np.sum((y_true == 0) & (y_pred == 1))
tn = np.sum((y_true == 0) & (y_pred == 0))
fn = np.sum((y_true == 1) & (y_pred == 0))
```

## Core derived metrics  

| Metric | Formula (inline code) | Interpretation |
|--------|-----------------------|----------------|
| Accuracy | `acc = (tp + tn) / (tp + fp + tn + fn)` | Overall correctness; can be misleading on imbalanced data. |
| Precision | `prec = tp / (tp + fp)` | Proportion of predicted positives that are real positives; use when false positives are costly. |
| Recall (Sensitivity) | `rec = tp / (tp + fn)` | Proportion of real positives captured; use when missing a positive is expensive. |
| F1‑score | `f1 = 2 * prec * rec / (prec + rec)` | Harmonic mean of precision and recall; balanced view for uneven class importance. |
| Matthews correlation coefficient (MCC) | `mcc = (tp*tn - fp*fn) / sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))` | Returns –1…1, robust to class imbalance; 0 = random, 1 = perfect. |
| ROC‑AUC | `roc_auc = sklearn.metrics.roc_auc_score(y_true, y_score)` | Probability that a random positive ranks above a random negative; use with probabilistic scores. |

**NumPy‑only F1 example**:

```python
prec = tp / (tp + fp) if (tp + fp) else 0
rec  = tp / (tp + fn) if (tp + fn) else 0
f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
```

## Rules of thumb  

- **Rule of thumb 1** – If `positive_rate < 0.1`, prefer MCC or ROC‑AUC over accuracy.  
- **Rule of thumb 2** – For information‑retrieval style tasks (e.g., search, recommendation), report precision at top‑k rather than overall precision.  
- **Rule of thumb 3** – When the business cost of a false negative exceeds that of a false positive, optimise for recall (or use a weighted loss).  

## When to use each metric  

- **Accuracy** – Quick sanity check; acceptable when classes are roughly balanced and mis‑classification costs are symmetric.  
- **Precision** – Spam detection, medical screening where false alarms are disruptive.  
- **Recall** – Disease detection, fraud detection where missing a case is critical.  
- **F1** – Balanced trade‑off, common in NLP benchmarks.  
- **MCC** – Highly imbalanced datasets, binary problems with strong class skew.  
- **ROC‑AUC** – Model selection when you can vary the decision threshold; also useful for comparing classifiers on the same data.  

For a broader view of classification metrics see the [Classification metrics cheat sheet](/library/cheat-sheets/classification-metrics/).

## Computing ROC‑AUC from raw scores  

```python
from sklearn.metrics import roc_auc_score
# y_score: probability of class 1 (or any monotonic score)
roc_auc = roc_auc_score(y_true, y_score)
```

If you need a pure NumPy implementation, sort scores and apply the trapezoidal rule on the ROC curve:

```python
def auc_numpy(y_true, y_score):
    # y_true must be binary (0/1)
    order = np.argsort(y_score)[::-1]
    tpr = np.cumsum(y_true[order]) / np.sum(y_true)
    fpr = np.cumsum(1 - y_true[order]) / np.sum(1 - y_true)

    # prepend (0,0) and append (1,1) to correctly close the ROC curve
    tpr = np.concatenate(([0], tpr, [1]))
    fpr = np.concatenate(([0], fpr, [1]))

    return np.trapz(tpr, fpr)
```

## Quick self-test  

- **Q1**: What does `tp / (tp + fn)` measure?  
  - *A*: Recall (sensitivity).  
- **Q2**: Which metric remains informative on a 95 % negative dataset?  
  - *A*: MCC or ROC‑AUC.  
- **Q3**: How is F1 related to precision and recall?  
  - *A*: Harmonic mean: `2*prec*rec/(prec+rec)`.  
- **Q4**: When is accuracy a misleading indicator?  
  - *A*: When class distribution is heavily imbalanced.  
- **Q5**: What does an ROC‑AUC of 0.5 signify?  
  - *A*: Random guessing.

## Frequently asked questions  

### Why is MCC preferred over accuracy on imbalanced data?  
MCC incorporates all four confusion‑matrix cells and yields a correlation coefficient that is invariant to class proportions. Accuracy can be high simply by predicting the majority class, while MCC will drop toward zero for a trivial classifier.

### Can I compute precision and recall without handling division‑by‑zero?  
Yes. Guard each denominator: `prec = tp/(tp+fp) if tp+fp else 0`. The same pattern applies to recall. This avoids `nan` when a model never predicts the positive class.

### How does ROC‑AUC differ from PR‑AUC, and when should I use each?  
ROC‑AUC evaluates ranking quality across all thresholds, insensitive to class prevalence. PR‑AUC (area under the precision‑recall curve) focuses on the positive class and is more informative when positives are rare. Use PR‑AUC for highly skewed problems; ROC‑AUC remains useful for model comparison when you care about both false‑positive and false‑negative rates.

### Is it ever acceptable to report only accuracy for a binary classifier?  
Only if the dataset is balanced (≈50 % each class) and the cost of FP and FN is identical. Otherwise, supplement accuracy with at least one of precision, recall, F1, MCC or ROC‑AUC.
