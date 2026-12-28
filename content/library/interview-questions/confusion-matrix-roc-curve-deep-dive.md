---
title: Confusion Matrix and ROC Curve Deep Dive
description: Master interview‑ready concepts for confusion matrices, ROC curves, AUC, threshold optimisation and related statistical checks.
track: stats-experimentation
updated: 2026-12-28
review: flagged
---
Machine‑learning roles that routinely probe these topics include senior data scientists, ML engineers and applied researchers. Expect questions ranging from basic definitions to designing threshold‑selection pipelines and validating AUC confidence. Use this page to rehearse concise answers and spot common pitfalls.

## What interviewers are looking for
- Clear definition of each cell in a binary confusion matrix and how derived rates (precision, recall, F1, specificity) are computed.  
- Ability to read and interpret ROC curves, explain the meaning of AUC, and relate it to ranking performance.  
- Understanding of threshold selection trade‑offs, cost‑sensitive metrics and optimisation techniques (Youden’s J, cost matrix, constrained optimisation).  
- Knowledge of statistical uncertainty around AUC (bootstrapping, confidence intervals) and when to prefer PR curves for imbalanced data.  
- Capability to debug mismatched expectations (e.g., high accuracy but low recall) and to design experiments that validate a chosen operating point.

## Interview questions and answers

### 1. What are the four entries of a binary confusion matrix and how do you compute accuracy, precision, recall and specificity?
A confusion matrix for binary classification contains true positives (TP), false positives (FP), true negatives (TN) and false negatives (FN). Accuracy = (TP+TN)/(TP+FP+TN+FN). Precision = TP/(TP+FP). Recall (sensitivity) = TP/(TP+FN). Specificity = TN/(TN+FP). These formulas are deterministic; they do not depend on class prevalence.  

**Follow‑up:** How does class imbalance affect the interpretation of accuracy?

### 2. Explain how an ROC curve is constructed from a classifier’s scores.
Sort the predicted probabilities descending. For each unique threshold, label predictions above the threshold as positive. Compute the true‑positive rate (TPR = recall) and false‑positive rate (FPR = 1‑specificity). Plot TPR versus FPR; the resulting piecewise‑linear curve is the ROC. The curve starts at (0,0) and ends at (1,1).  

**Follow‑up:** Why does the ROC remain unchanged if you apply a monotonic transformation to the scores?

### 3. What does the area under the ROC curve (AUC) represent mathematically?
AUC equals the probability that a randomly chosen positive instance receives a higher score than a randomly chosen negative instance: `P(score⁺ > score⁻)`. It can be computed via the trapezoidal rule on the ROC points or as the Wilcoxon‑Mann‑Whitney statistic.  

**Follow‑up:** How would you estimate a confidence interval for AUC?

### 4. When would you prefer a precision‑recall (PR) curve over an ROC curve?
PR curves are more informative when the positive class is rare because they focus on precision (positive predictive value) and recall, which are directly affected by class imbalance. ROC curves can appear overly optimistic in highly imbalanced settings, as FPR changes little when negatives dominate.  

**Follow‑up:** Cite a resource that summarises the ROC‑PR trade‑off.

### 5. Describe Youden’s J statistic and how it is used to select an operating threshold.
Youden’s J = TPR + TNR − 1 = sensitivity + specificity − 1. It measures the vertical distance between the ROC curve and the diagonal line of no‑skill. The threshold that maximises J gives the point on the ROC farthest from random guessing, balancing sensitivity and specificity equally.  

**Follow‑up:** How would you modify the optimisation if false negatives are ten times costlier than false positives?

### 6. How can you incorporate a cost matrix into threshold optimisation?
Define costs C_FN and C_FP for false negatives and false positives. For each threshold, compute expected cost = C_FN·FN + C_FP·FP (or normalised per sample). Choose the threshold that minimises this expected cost. This approach directly reflects business impact and can be extended to multi‑class settings.  

**Follow‑up:** What statistical test would you use to compare two thresholds’ costs on the same validation set?

### 7. A model shows 0.92 AUC on validation but only 0.68 AUC on a later test set. What could explain the drop and how would you investigate?
Possible causes: data drift (distribution shift), leakage in validation, over‑fitting, or different class prevalence. Investigate by comparing feature distributions (e.g., KS test), checking for leakage in preprocessing, re‑evaluating calibration, and reproducing the validation split with stratified K‑fold. Use a bootstrap confidence interval for AUC on both sets to assess statistical significance.  

**Follow‑up:** Which internal page helps with assessing AUC uncertainty?

### 8. Write a short Python function that returns the optimal threshold maximising F1 score given true labels and predicted probabilities.
```python
import numpy as np

def best_f1_threshold(y_true, y_prob):
    thresholds = np.unique(y_prob)
    best_thr, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        if tp + fp + fn == 0:
            continue
        f1 = 2 * tp / (2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1, best_thr = f1, t
    return best_thr, best_f1
```
The function scans all unique probability values, computes F1, and returns the threshold with the highest score.  

**Follow‑up:** How would you make this computation scalable for millions of predictions?

### 9. Explain how bootstrapping can be used to obtain a confidence interval for AUC.
Resample the test set with replacement B times (e.g., B = 1000). For each bootstrap sample, compute AUC. The empirical distribution of these B AUCs approximates the sampling distribution. Take the 2.5th and 97.5th percentiles for a 95 % confidence interval. This non‑parametric approach does not assume normality.  

**Follow‑up:** Link to a page that details this technique.

### 10. Design an experiment to compare two classifiers where one has higher AUC but the other has higher recall at a fixed false‑positive rate.
1. Choose a target FPR (e.g., 5 %).  
2. For each model, find the threshold that yields this FPR on a held‑out validation set.  
3. Record the corresponding recall (TPR).  
4. Use a paired permutation test on the per‑instance recall differences to assess statistical significance, controlling for multiple comparisons if more models are added.  
5. Report both AUC and the constrained‑recall metric, explaining the business relevance of the chosen FPR.  

**Follow‑up:** Which internal resource covers permutation tests for performance evaluation?

### 11. How would you assess calibration of a binary classifier and why does it matter for threshold selection?
Calibration measures how well predicted probabilities reflect observed frequencies. Plot a calibration curve (reliability diagram) by binning predictions and comparing average predicted probability to empirical positive rate; compute Brier score as a summary. Poor calibration can mislead cost‑sensitive threshold optimisation because expected costs rely on accurate probability estimates.  

**Follow‑up:** What technique can improve calibration post‑hoc?

### 12. A senior ML engineer asks you to reduce the false‑negative rate to below 2 % while keeping the false‑positive rate under 10 %. Outline a practical workflow.
1. Start with a well‑calibrated model; evaluate ROC to locate region where TPR ≥ 0.98 and FPR ≤ 0.10.  
2. Use a grid search over thresholds to find the minimal threshold satisfying both constraints.  
3. If no threshold meets both, adjust the model: apply class weighting or focal loss to boost recall, or add features that separate the hard positives.  
4. Validate on a stratified hold‑out set; compute confidence intervals for FN and FP rates via bootstrapping.  
5. Document the chosen threshold and monitor drift in production.  

**Follow‑up:** Which internal page explains sample‑size calculation for binary classification?

### 13. Compare the interpretation of AUC with that of the Brier score.
AUC assesses ranking ability; it is invariant to monotonic transformations of scores and does not consider calibration. The Brier score is the mean squared error between predicted probabilities and true labels; it penalises both mis‑ranking and mis‑calibration. Lower Brier indicates better probabilistic predictions, while higher AUC indicates better discrimination.  

**Follow‑up:** When would you report Brier score instead of AUC?

### 14. Explain how you would perform threshold optimisation in a multi‑label setting.
Treat each label independently: compute per‑label ROC and select thresholds (e.g., maximise macro‑averaged F1). Alternatively, optimise a global metric such as micro‑averaged F1 using a joint search (e.g., coordinate descent) because thresholds interact through shared predictions. Validate using stratified K‑fold that respects label co‑occurrence.  

**Follow‑up:** What cross‑validation strategy is recommended for imbalanced multi‑label data?

### 15. Discuss the limitations of AUC when evaluating models on highly imbalanced data and propose an alternative metric.
AUC can be overly optimistic because FPR changes little when negatives dominate; a model that predicts all negatives still achieves a low FPR and thus a decent AUC. Precision‑Recall AUC or average precision better reflects performance on the minority class, as precision directly penalises false positives. Additionally, cost‑sensitive metrics or calibrated probability thresholds aligned with business objectives are more actionable.  

**Follow‑up:** Where can you find a cheat sheet summarising ROC‑PR trade‑offs?

## Red flags in answers
- Claiming that a higher AUC always means a better model without mentioning calibration or class imbalance.  
- Providing formulas that omit the denominator (e.g., forgetting TN in specificity).  
- Suggesting a single threshold works for all business scenarios; ignoring cost matrices or prevalence.  
- Confusing ROC AUC with PR AUC or treating them as interchangeable.  
- Mentioning “the best threshold is 0.5” without justification; thresholds depend on the problem.  
- Ignoring statistical uncertainty (no confidence intervals or hypothesis testing) when comparing models.  
- Over‑relying on accuracy for imbalanced problems and not discussing alternative metrics.  
- Failing to address how to detect or handle data drift that could explain performance changes.
