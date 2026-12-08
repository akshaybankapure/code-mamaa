---
title: Classification metrics cheat sheet
description: Master classification metrics including precision, recall, F1, ROC AUC, and log loss. Learn how to select the right metric for imbalanced data and interpret model performance.
track: ml-fundamentals
updated: 2026-12-08
review: flagged
---
This cheat sheet covers the core evaluation metrics for binary and multi-class classification, focusing on interpretation, mathematical definitions, and selection strategies for imbalanced datasets. It provides a decision framework for choosing between ranking metrics (ROC/PR AUC) and threshold-dependent metrics (Precision/Recall/F1) based on business costs and class distribution.

## Confusion Matrix Fundamentals

The confusion matrix is the basis for all threshold-dependent metrics. For binary classification:

| | Predicted Positive | Predicted Negative |
| :--- | :---: | :---: |
| **Actual Positive** | True Positives (TP) | False Negatives (FN) |
| **Actual Negative** | False Positives (FP) | True Negatives (TN) |

Key derived rates:
- **Sensitivity (Recall):** `TP / (TP + FN)`. Probability of correctly identifying a positive.
- **Specificity:** `TN / (TN + FP)`. Probability of correctly identifying a negative.
- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)`. **Warning:** Accuracy is misleading for imbalanced data. A model predicting "negative" for 99% of a 1% positive dataset achieves 99% accuracy but zero recall.

## Precision, Recall, and F1

These metrics ignore True Negatives, making them robust to class imbalance.

| Metric | Formula | Use Case |
| :--- | :--- | :--- |
| **Precision** | `TP / (TP + FP)` | Cost of False Positives is high (e.g., spam filtering, fraud alerts). |
| **Recall** | `TP / (TP + FN)` | Cost of False Negatives is high (e.g., cancer detection, missed fraud). |
| **F1 Score** | `2 * (Precision * Recall) / (Precision + Recall)` | Harmonic mean; balances both when costs are similar. |

**Rules of thumb:**
- Use **Precision** when you want to ensure that when the model says "yes," it is almost always right.
- Use **Recall** when you cannot afford to miss any positive cases.
- Use **F1** when you need a single score that penalizes extreme imbalance between precision and recall. Note that F1 is the harmonic mean, so it is sensitive to low values; if either precision or recall is near zero, F1 is near zero.

## ROC AUC vs. PR AUC

Area Under the Curve (AUC) metrics evaluate the model's ranking ability across all possible thresholds, independent of a specific cutoff.

| Metric | Y-Axis | Best For |
| :--- | :--- | :--- |
| **ROC AUC** | True Positive Rate (TPR) vs. False Positive Rate (FPR) | Balanced classes or when FPR is the primary concern. |
| **PR AUC** | Precision vs. Recall | Highly imbalanced datasets (positive rate < 10%). |

**Why PR AUC for imbalance?**
In a dataset with 99% negatives, a random classifier has an FPR of 0.5 but a Precision of ~0.01. The ROC curve looks good (AUC ~0.5) because TPR and FPR are both 0.5. However, the PR curve reveals the poor precision. A PR AUC of 0.01 is the baseline for random guessing in a 1% positive dataset, while an ROC AUC of 0.5 is the baseline. Always report PR AUC for rare events.

## Log Loss and Calibration

Log loss (Cross-Entropy Loss) measures the quality of predicted probabilities, not just class labels.

- **Formula:** `-sum(y_i * log(p_i) + (1 - y_i) * log(1 - p_i)) / N`
- **Range:** 0 (perfect) to infinity (confidently wrong).
- **Calibration:** A model is calibrated if predicted probability 0.8 corresponds to an actual 80% occurrence rate. Log loss penalizes miscalibration.
- **Use when:** You need reliable probabilities for downstream decision-making (e.g., risk scoring, Bayesian updates) rather than just a binary label.

## Threshold Selection

Metrics like Precision and Recall depend on the classification threshold (default 0.5). ROC/PR AUC does not.

**How to choose a threshold:**
1. Plot Precision-Recall curve.
2. Identify the "elbow" where the marginal gain in recall no longer justifies the drop in precision.
3. Align with business cost: If `Cost(FP) > Cost(FN)`, raise the threshold to increase precision (reduce FPs). If `Cost(FP) < Cost(FN)`, lower the threshold to increase recall (reduce FNs).

```python
import numpy as np
from sklearn.metrics import precision_recall_curve

# y_true: binary labels, y_score: predicted probabilities
precision, recall, thresholds = precision_recall_curve(y_true, y_score)

# Note: len(precision) == len(recall) == len(thresholds) + 1
# The last element of precision/recall corresponds to a threshold > max(thresholds)
# We only consider indices that have a corresponding threshold in the array
max_idx = len(thresholds)

# Find indices where precision >= 0.9 and index is valid for thresholds array
valid_indices = np.where(precision[:max_idx] >= 0.9)[0]

if len(valid_indices) > 0:
    # PR curve is sorted by descending threshold (ascending recall).
    # The last valid index in this sorted list has the highest recall
    # among those meeting the precision constraint.
    best_idx = valid_indices[-1]
    optimal_threshold = thresholds[best_idx]
else:
    optimal_threshold = 0.5  # Fallback
```

## Which Metric to Use?

| Scenario | Primary Metric | Secondary Metric |
| :--- | :--- | :--- |
| Balanced classes | Accuracy or F1 | ROC AUC |
| Imbalanced (rare positive) | PR AUC | F1 at specific threshold |
| High cost of False Negatives | Recall | F2 Score (weights recall 2x) |
| High cost of False Positives | Precision | F0.5 Score (weights precision 2x) |
| Probabilistic ranking | Log Loss | Brier Score |

**Multi-class note:**
- Use **Macro-Averaging** for equal importance across all classes.
- Use **Weighted-Averaging** to account for class size differences.
- Use **One-vs-Rest** for ROC AUC in multi-class settings.

## Quick self-test

- **Q:** Why is accuracy a bad metric for a dataset with 99% negatives?
  - **A:** A model predicting all negatives achieves 99% accuracy but zero recall, missing all positives.
- **Q:** What is the difference between ROC AUC and PR AUC?
  - **A:** ROC AUC plots TPR vs FPR; PR AUC plots Precision vs Recall. PR AUC is more sensitive to imbalance.
- **Q:** When should you prefer Precision over Recall?
  - **A:** When the cost of a False Positive is higher than the cost of a False Negative.
- **Q:** What does a Log Loss of 0 indicate?
  - **A:** Perfect prediction where predicted probabilities exactly match the true labels (1.0 for positive, 0.0 for negative).
- **Q:** How does changing the threshold affect Precision and Recall?
  - **A:** Lowering the threshold increases Recall but decreases Precision; raising it does the opposite.

## Frequently asked questions

### Is F1 score always the best single metric?
No. F1 assumes equal cost for False Positives and False Negatives. If costs are asymmetric, use F-beta (e.g., F2 for recall-heavy tasks) or optimize directly for the business cost function.

### Can ROC AUC be used for multi-class problems?
Yes, typically using the One-vs-Rest (OvR) strategy, where a separate ROC curve is computed for each class against all others, and the AUCs are averaged (macro or weighted).

### What is the relationship between Log Loss and Accuracy?
Log Loss is a proper scoring rule that penalizes confidence in wrong answers. A model can have high accuracy but poor Log Loss if it is overconfident in incorrect predictions. Log Loss is stricter and more informative for model comparison.

### How do I handle extreme class imbalance (1:1000)?
Use PR AUC for evaluation. For training, consider oversampling (SMOTE), undersampling, or class weights in the loss function. Ensure your threshold is tuned on a validation set using Precision-Recall curves, not the default 0.5.
