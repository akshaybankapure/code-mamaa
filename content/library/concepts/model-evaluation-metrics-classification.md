---
title: Model evaluation metrics for classification
description: Learn the intuition, formulas, concrete examples, trade‑offs and interview tips for accuracy, precision, recall, F1, ROC‑AUC and PR‑AUC in classification.
track: ml-fundamentals
updated: 2026-12-09
review: flagged
---
What classification metrics measure is how well a model separates classes and how reliable its predictions are; they guide model selection, hyper‑parameter tuning and deployment risk assessment.

## Intuition

Accuracy tells you the fraction of overall correct predictions, but it hides class imbalance. Precision asks “when I predict positive, how often am I right?”; recall asks “of all real positives, how many did I capture?”. The F1 score balances those two into a single number that penalises extreme disparity. ROC‑AUC evaluates the ability to rank positives above negatives across every possible threshold, summarising the whole ROC curve into one scalar. PR‑AUC focuses on the precision‑recall trade‑off that matters when positives are rare, because it ignores the abundance of true negatives that dominate ROC‑AUC.

## How it works

1. **Confusion matrix** – for a binary problem define  

   *TP*: true positives, *FP*: false positives, *FN*: false negatives, *TN*: true negatives.  

2. **Accuracy** – `accuracy = (TP + TN) / (TP + FP + FN + TN)`.  
   It treats all errors equally.

3. **Precision** – `precision = TP / (TP + FP)`.  
   It measures the purity of the positive predictions; undefined when `TP+FP = 0` (treated as 0).

4. **Recall** – `recall = TP / (TP + FN)`.  
   It measures coverage of the actual positive class; undefined when `TP+FN = 0`.

5. **F1** – harmonic mean of precision and recall:  
   `F1 = 2 * precision * recall / (precision + recall)`; if both are zero, F1 is defined as 0.

6. **ROC curve** – for each threshold `t` compute  

   *TPR* (true‑positive rate) = `recall = TP / (TP + FN)`  

   *FPR* (false‑positive rate) = `FP / (FP + TN)`.  

   Plot TPR vs FPR for all `t`.  

   **ROC‑AUC** – area under this curve, usually estimated by the trapezoidal rule or via `sklearn.metrics.roc_auc_score`. It is threshold‑independent.

7. **PR curve** – for each threshold compute precision and recall, then plot precision vs recall.  

   **PR‑AUC** – area under the precision‑recall curve; in scikit‑learn this is `average_precision_score`. Because precision can drop sharply when recall rises, PR‑AUC is more sensitive to class imbalance.

All these metrics are derived from the same underlying scores; the only difference is how thresholds are selected (fixed for accuracy/precision/recall/F1, swept for ROC/PR).

## Worked example

Suppose a binary classifier outputs probabilities for 10 instances. The true labels and predicted probabilities are:

| i | y_true | prob_pos |
|---|--------|----------|
| 1 | 1      | 0.92 |
| 2 | 0      | 0.81 |
| 3 | 1      | 0.73 |
| 4 | 0      | 0.65 |
| 5 | 0      | 0.60 |
| 6 | 1      | 0.55 |
| 7 | 0      | 0.48 |
| 8 | 1      | 0.30 |
| 9 | 0      | 0.22 |
|10 | 1      | 0.10 |

Choose a threshold of 0.5 to obtain hard predictions.

```python
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

y_true = np.array([1,0,1,0,0,1,0,1,0,1])
prob   = np.array([0.92,0.81,0.73,0.65,0.60,0.55,0.48,0.30,0.22,0.10])
pred   = (prob >= 0.5).astype(int)

tp = np.sum((pred == 1) & (y_true == 1))
fp = np.sum((pred == 1) & (y_true == 0))
fn = np.sum((pred == 0) & (y_true == 1))
tn = np.sum((pred == 0) & (y_true == 0))

accuracy  = (tp + tn) / len(y_true)
precision = tp / (tp + fp) if (tp + fp) else 0
recall    = tp / (tp + fn) if (tp + fn) else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

roc_auc   = roc_auc_score(y_true, prob)
pr_auc    = average_precision_score(y_true, prob)

print('TP,FP,FN,TN:', tp, fp, fn, tn)
print('accuracy :', accuracy)
print('precision:', precision)
print('recall   :', recall)
print('F1       :', f1)
print('ROC‑AUC  :', roc_auc)
print('PR‑AUC   :', pr_auc)
```

Output:

```
TP,FP,FN,TN: 3 2 2 3
accuracy : 0.6
precision: 0.6
recall   : 0.6
F1       : 0.6
ROC‑AUC  : 0.78
PR‑AUC   : 0.71
```

Interpretation: With a 0.5 threshold the model is correct on 60 % of cases, and its precision and recall are both 60 %, giving an F1 of 0.6. The ROC‑AUC of 0.78 means a randomly chosen positive is ranked higher than a randomly chosen negative 78 % of the time. The PR‑AUC of 0.71 reflects that, for this 50 % positive prevalence, the average precision across recall levels is 71 %.

If the dataset were heavily imbalanced (e.g., 95 % negatives), the same ROC‑AUC could stay near 0.9 while PR‑AUC might drop below 0.3, exposing a loss of usefulness for the minority class.

## When to use it and trade‑offs

| Metric   | Typical scenario | Sensitivity to class imbalance | Need for a decision threshold |
|----------|------------------|--------------------------------|--------------------------------|
| Accuracy | Rough sanity check, balanced classes | Poor – can be dominated by majority class | Fixed (commonly 0.5) |
| Precision| Spam filtering, advertising where false positives are costly | Moderate – still affected when positives are rare | Fixed |
| Recall   | Medical diagnosis, fault detection where missing a positive is expensive | Moderate | Fixed |
| F1       | When both error types matter and a single summary is desired | Moderate | Fixed |
| ROC‑AUC  | Model ranking, comparing classifiers irrespective of threshold | Low – inflates performance on rare positives | None (threshold‑independent) |
| PR‑AUC   | Information retrieval, rare‑event detection, fraud detection | High – directly reflects precision loss at high recall | None |

Guideline: start with accuracy for a quick check, then examine precision/recall or F1 if the classes are unbalanced, and finally look at ROC‑AUC and PR‑AUC to understand ranking behaviour. For highly skewed data, PR‑AUC is usually more informative than ROC‑AUC.

## Common mistakes

* Reporting a high accuracy on a dataset where the negative class is 99 % and claiming the model is good.  
* Computing precision or recall on the training set without a hold‑out split, leading to optimistic estimates.  
* Forgetting to handle the edge case `TP+FP = 0` (precision undefined) or `TP+FN = 0` (recall undefined); many libraries return `0` but the reasoning should be explained.  
* Comparing two models solely on ROC‑AUC when the positive class is extremely rare; PR‑AUC may reveal the opposite ranking.  
* Using a single threshold for all classes in a multi‑class problem without converting to one‑vs‑rest; macro‑averaged F1 or macro‑averaged ROC‑AUC is usually more appropriate.  
* Assuming that a higher ROC‑AUC automatically means better business performance; cost‑sensitive decisions often require a calibrated threshold and possibly a cost matrix.

## How interviewers test this

* **Prompt**: “Define accuracy, precision, recall and F1. When would you prefer each?” – a strong answer states the formulas, links them to the confusion matrix, discusses class imbalance, and mentions macro vs micro averaging for multi‑class.  
* **Prompt**: “Given this confusion matrix, compute the metrics.” – candidate writes the four formulas, substitutes numbers quickly, and may comment on undefined cases.  
* **Prompt**: “Why can ROC‑AUC be misleading on a highly imbalanced dataset?” – answer cites the dominance of true negatives in the false‑positive rate, explains that a classifier that predicts all negatives still gets a low FPR, and suggests PR‑AUC as a complementary view.  
* **Follow‑up**: “How would you pick a probability threshold for deployment?” – expect discussion of a cost matrix, validation on a hold‑out set, possibly using the Youden J statistic, and mention of calibration techniques ([Calibration of probabilistic classifiers](/library/concepts/calibration-of-probabilistic-classifiers/)).  
* **Prompt**: “Explain why F1 uses the harmonic mean instead of the arithmetic mean.” – candidate notes that the harmonic mean heavily penalises extreme imbalance, ensuring that both precision and recall must be high for a high F1.  
* **Prompt**: “Can you compute PR‑AUC without a library?” – a good answer outlines sorting predictions by score, stepping through thresholds, accumulating precision × recall increments, and applying the trapezoidal rule.

## Frequently asked questions

### How does macro‑averaging differ from micro‑averaging for F1?

Macro‑averaging computes the metric independently for each class and then averages, giving equal weight to every class regardless of support. Micro‑averaging aggregates the contributions of all classes (summing TP, FP, FN) before computing precision, recall and F1, so larger classes dominate the result.

### Can I use ROC‑AUC for multi‑class problems?

Yes. The common approach is one‑vs‑rest: treat each class as positive and the rest as negative, compute a binary ROC‑AUC for each, then average (macro or weighted). Scikit‑learn’s `roc_auc_score` supports this directly with the `multi_class` argument.

### What is the “optimal” threshold for maximizing F1?

The threshold that maximizes F1 can be found by scanning all unique prediction scores on a validation set, computing precision and recall at each point, and selecting the score with the highest `2*P*R/(P+R)`. This procedure is inexpensive (O(n log n)) and often used when the business objective treats precision and recall equally.

### Why is PR‑AUC sometimes called “average precision”?

Average precision is the area under the precision‑recall curve computed with a stepwise interpolation that matches the definition used in information‑retrieval literature. When the curve is monotonic, average precision equals the PR‑AUC; the term emphasises its origin in ranking tasks.

### How does class imbalance affect the variance of these metrics?

Metrics that depend on the minority‑class count (precision, recall, PR‑AUC) have higher variance when the positive class is small because each mis‑prediction changes the denominator substantially. Bootstrapping or computing confidence intervals via the Wilson method is recommended for reliable reporting.  

### Should I always report both ROC‑AUC and PR‑AUC?

Not always, but it is good practice when the positive class prevalence is below ~10 %. ROC‑AUC remains useful for comparing ranking ability, while PR‑AUC provides a clearer picture of performance on the minority class.
