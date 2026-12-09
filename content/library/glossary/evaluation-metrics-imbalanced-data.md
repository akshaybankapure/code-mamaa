---
title: Evaluation metrics for imbalanced data
description: Learn how precision, recall, F1, and AUC‑PR are defined, calculated, and why they matter for imbalanced classification in interviews.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Precision, recall, F1, and AUC‑PR are metrics that quantify a classifier’s ability to identify minority class instances while handling class imbalance. They complement accuracy, which can be misleading when one class dominates.  

## Explanation  
Precision measures the proportion of predicted positives that are true positives:  
`precision = TP / (TP + FP)`  
Recall (or sensitivity) measures the proportion of actual positives that are correctly predicted:  
`recall = TP / (TP + FN)`  
The F1 score is the harmonic mean of precision and recall:  
`F1 = 2 * precision * recall / (precision + recall)`  
AUC‑PR (area under the precision‑recall curve) aggregates precision‑recall pairs over all classification thresholds, providing a single value that reflects performance across varying operating points.  

## Example  
```python
import numpy as np
y_true = np.array([1,0,1,0,1,0,0,1,0,1])  # 5 positives, 5 negatives
y_pred = np.array([1,0,0,0,1,0,1,1,0,0])  # 4 predicted positives

TP = np.sum((y_true==1) & (y_pred==1))
FP = np.sum((y_true==0) & (y_pred==1))
FN = np.sum((y_true==1) & (y_pred==0))

precision = TP / (TP + FP)  # 0.5
recall    = TP / (TP + FN)  # 0.5
F1        = 2 * precision * recall / (precision + recall)  # 0.5
```
For this toy set, precision, recall, and F1 are all 0.5. AUC‑PR would be computed by varying the decision threshold and integrating the resulting precision‑recall curve.  

## Why it matters in interviews  
Interviewers focus on these metrics to assess whether you understand that accuracy can hide poor minority‑class performance. They expect you to explain trade‑offs between precision and recall, justify metric choice for a given business objective, and discuss how to optimise models (e.g., class weighting, threshold tuning) to improve these scores.  

## Related terms  
- **Accuracy** – overall correct predictions, often misleading in imbalanced data.  
- **ROC‑AUC** – area under the receiver operating characteristic curve, less sensitive to class imbalance.  
- **Confusion matrix** – tabular representation of TP, FP, TN, FN, basis for derived metrics.  
- **Precision‑recall curve** – plot of precision vs. recall across thresholds.  
- **Class weighting** – technique to penalise misclassification of minority class during training.  

## Frequently asked questions  
### What is the difference between ROC‑AUC and AUC‑PR?  
ROC‑AUC measures true positive rate vs. false positive rate; it can remain high even when the minority class is poorly detected. AUC‑PR focuses on precision vs. recall, providing a more informative view when positives are rare.  

### When should I prefer F1 over precision or recall alone?  
Use F1 when you need a single score that balances both precision and recall, especially when false positives and false negatives carry similar costs. If one error type is more critical, optimise for that metric directly.  

### How do I interpret a low precision but high recall?  
The model predicts many positives, catching most true positives but also many false positives. This may be acceptable in a screening scenario where missing a positive is costly, but it can lead to high downstream costs if false positives are expensive.
