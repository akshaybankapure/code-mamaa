---
title: SQL for calculating model evaluation metrics
description: Learn how to compute accuracy, precision, recall, ROC‑AUC and confusion matrices using pure SQL, with formulas, examples and interview relevance
track: sql-data
updated: 2026-12-15
review: passed
---
PAGE:  
Accuracy, precision, recall, ROC‑AUC and confusion matrices are the core metrics for evaluating binary classifiers.  
They can be derived entirely in SQL by aggregating predictions and labels, often with window functions or CTEs, enabling end‑to‑end model assessment inside the data warehouse.

## Explanation  
Accuracy is the proportion of correct predictions:  
`accuracy = (TP + TN) / (TP + TN + FP + FN)`.  
Precision and recall focus on the positive class:  
`precision = TP / (TP + FP)` and `recall = TP / (TP + FN)`.  
ROC‑AUC is the area under the receiver operating characteristic curve, computed by ranking predictions and integrating the true positive rate against the false positive rate; in SQL this often involves cumulative sums over a sorted score column.

A confusion matrix is a 2×2 table of TP, FP, FN, TN. In SQL it can be built by grouping on predicted and actual labels and counting rows, then pivoting or using conditional aggregates.

## Example  
```sql
WITH preds AS (
  SELECT
    actual,
    predicted,
    probability
  FROM model_predictions
)
SELECT
  SUM(CASE WHEN actual = 1 AND predicted = 1 THEN 1 ELSE 0 END) AS TP,
  SUM(CASE WHEN actual = 0 AND predicted = 1 THEN 1 ELSE 0 END) AS FP,
  SUM(CASE WHEN actual = 1 AND predicted = 0 THEN 1 ELSE 0 END) AS FN,
  SUM(CASE WHEN actual = 0 AND predicted = 0 THEN 1 ELSE 0 END) AS TN,
  SUM(CASE WHEN actual = 1 AND predicted = 1 THEN 1 ELSE 0 END) * 1.0 /
  COUNT(*) AS accuracy,
  SUM(CASE WHEN actual = 1 AND predicted = 1 THEN 1 ELSE 0 END) * 1.0 /
  NULLIF(SUM(CASE WHEN predicted = 1 THEN 1 ELSE 0 END), 0) AS precision,
  SUM(CASE WHEN actual = 1 AND predicted = 1 THEN 1 ELSE 0 END) * 1.0 /
  NULLIF(SUM(CASE WHEN actual = 1 THEN 1 ELSE 0 END), 0) AS recall
FROM preds;
```
For ROC‑AUC, use a CTE that orders by `probability` and calculates cumulative TP and FP counts, then apply the trapezoidal rule.

## Why it matters in interviews  
Interviewers often ask candidates to demonstrate end‑to‑end model evaluation without leaving the database.  
Showing SQL solutions for these metrics proves mastery of data manipulation, window functions, and an understanding of evaluation concepts.  
It also highlights the ability to optimise queries for large‑scale datasets, a key skill in production ML pipelines.

## Related terms  
- **Confusion matrix** – the raw TP, FP, FN, TN counts.  
- **ROC curve** – plot of true positive rate vs false positive rate across thresholds.  
- **AUC‑ROC** – numerical area under the ROC curve.  
- **Precision‑Recall curve** – trade‑off between precision and recall over thresholds.  
- **Cross‑validation splits** – using window functions to create folds.  
- **Model calibration** – adjusting predicted probabilities to match observed frequencies.

### Frequently asked questions  
#### What is the difference between accuracy and balanced accuracy?  
Balanced accuracy averages recall over each class, mitigating class imbalance:  
`balanced_accuracy = (recall_positive + recall_negative) / 2`.  
Accuracy can be misleading when one class dominates.  

#### How to compute ROC‑AUC in a single SQL query?  
Order predictions by probability, compute cumulative TP and FP, then sum the trapezoidal areas:  
```sql
WITH ranked AS (
  SELECT
    probability,
    SUM(CASE WHEN actual = 1 THEN 1 ELSE 0 END) OVER (ORDER BY probability DESC) AS cum_tp,
    SUM(CASE WHEN actual = 0 THEN 1 ELSE 0 END) OVER (ORDER BY probability DESC) AS cum_fp,
    SUM(CASE WHEN actual = 1 THEN 1 ELSE 0 END) OVER () AS total_pos,
    SUM(CASE WHEN actual = 0 THEN 1 ELSE 0 END) OVER () AS total_neg
  FROM model_predictions
),
points AS (
  SELECT
    cum_fp / total_neg AS fpr,
    cum_tp / total_pos AS tpr,
    LAG(cum_fp / total_neg) OVER (ORDER BY probability DESC) AS prev_fpr,
    LAG(cum_tp / total_pos) OVER (ORDER BY probability DESC) AS prev_tpr
  FROM ranked
)
SELECT
  SUM((fpr - prev_fpr) * (tpr + prev_tpr) / 2) AS auc
FROM points
WHERE prev_fpr IS NOT NULL;
```
This implements the trapezoidal rule on the ROC curve.  

#### Can I use window functions for AUC calculation?  
Yes, a window function can compute cumulative TP and FP counts over the ordered probability column, enabling the trapezoidal integration without a separate loop.
