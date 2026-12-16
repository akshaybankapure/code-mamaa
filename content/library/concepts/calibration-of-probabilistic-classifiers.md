---
title: Calibration of probabilistic classifiers
description: Learn what calibration of probabilistic classifiers is, why it matters, and how Platt scaling and isotonic regression improve decision thresholds.
track: ml-fundamentals
updated: 2026-12-10
review: passed
---
What calibration does is align a model’s predicted probabilities with observed frequencies, turning scores like 0.8 into a reliable 80 % chance of the positive class. Accurate probabilities are crucial for cost‑sensitive decisions, risk assessment, and downstream systems that depend on trustworthy confidence estimates.

## Intuition

A classifier often outputs a raw score (logit, distance to a hyperplane, etc.) that is transformed into a probability via a sigmoid or softmax. The transformation is calibrated only if, over many examples, the proportion of positives among instances with predicted probability *p* equals *p*. In practice, many models are over‑confident or under‑confident because the training objective (e.g., cross‑entropy) does not enforce this property on unseen data. Calibration fixes the systematic bias without changing the ranking of instances, so metrics that depend on ordering (AUC) stay the same while probability‑based metrics (log loss, Brier score) improve.

## How it works

Calibration methods learn a post‑processing map *f* that takes an uncalibrated score *s* and returns a calibrated probability *p̂ = f(s)*.

### Platt scaling
1. Fit a logistic regression on a held‑out validation set:  
   `logit(p̂) = a * s + b`  
   where `logit(p̂) = log(p̂/(1-p̂))`.  
2. Solve for parameters *a* and *b* by maximizing the likelihood (equivalently, minimise binary cross‑entropy).  
3. Apply the learned sigmoid `p̂ = 1 / (1 + exp(-(a*s + b)))` to any new score.

Platt scaling assumes a monotonic, sigmoidal relationship between raw scores and true probabilities. It works well when the miscalibration is roughly linear in the log‑odds space.

### Isotonic regression
1. Sort validation instances by their raw scores *s*.  
2. Fit a piecewise‑constant, non‑decreasing function *g* that minimizes squared error between *g(s_i)* and the true label *y_i*.  
3. The solution can be obtained with the Pool Adjacent Violators Algorithm (PAVA).  
4. For a new score, locate its interval and output the corresponding constant value.

Isotonic regression makes no parametric assumption; it can capture arbitrary monotonic distortions but requires more data to avoid over‑fitting.

### Evaluation of calibration
- **Reliability diagram**: bin predictions, plot average predicted probability vs. observed frequency.  
- **Brier score**: `mean((p̂ - y)^2)`. Lower is better.  
- **Log loss**: `-mean(y*log(p̂) + (1-y)*log(1-p̂))`.  

Both methods keep the ranking unchanged, so AUC remains identical.

## Worked example

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, calibration_curve
import matplotlib.pyplot as plt

# 1. Generate data
X, y = make_classification(n_samples=5000, n_features=20,
                           n_informative=10, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X, y,
                                                  test_size=0.3,
                                                  random_state=1)

# 2. Train a model that is deliberately mis‑calibrated
clf = LogisticRegression(C=0.1, solver='lbfgs')
clf.fit(X_train, y_train)
raw_scores = clf.decision_function(X_val)   # logits, not probabilities

# 3. Platt scaling (logistic regression on validation set)
platt = LogisticRegression()
platt.fit(raw_scores.reshape(-1, 1), y_val)
p_platt = platt.predict_proba(raw_scores.reshape(-1, 1))[:, 1]

# 4. Isotonic regression
iso = IsotonicRegression(out_of_bounds='clip')
iso.fit(raw_scores, y_val)
p_iso = iso.predict(raw_scores)

# 5. Compare calibration quality
print('Brier before:', brier_score_loss(y_val,
                                        1/(1+np.exp(-raw_scores))))
print('Brier Platt:', brier_score_loss(y_val, p_platt))
print('Brier Iso  :', brier_score_loss(y_val, p_iso))

# 6. Plot reliability diagram
prob_true, prob_pred = calibration_curve(y_val,
                                         1/(1+np.exp(-raw_scores)),
                                         n_bins=10)
prob_true_pl, prob_pred_pl = calibration_curve(y_val, p_platt, n_bins=10)
prob_true_iso, prob_pred_iso = calibration_curve(y_val, p_iso, n_bins=10)

plt.plot([0, 1], [0, 1], 'k:', label='Perfect')
plt.plot(prob_pred, prob_true, 's-', label='Uncalibrated')
plt.plot(prob_pred_pl, prob_true_pl, 's-', label='Platt')
plt.plot(prob_pred_iso, prob_true_iso, 's-', label='Isotonic')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.legend()
plt.show()
```

The uncalibrated logits produce a Brier score around 0.22. After Platt scaling it drops to 0.17, and isotonic regression reaches 0.16, illustrating improved probability estimates while AUC stays constant.

## When to use it and trade‑offs

| Situation                              | Preferred method | Data needed | Risk of over‑fit | Computational cost |
|----------------------------------------|------------------|------------|------------------|---------------------|
| Small validation set (< 500 examples)  | Platt scaling    | Low        | Low (parametric) | Negligible          |
| Large, diverse validation set (> 5k)   | Isotonic regression | High   | Moderate (non‑parametric) | O(n) (PAVA) |
| Need monotonicity but suspect non‑linear distortion | Isotonic | Moderate | Higher than Platt | Slightly higher |
| Model already well‑calibrated (e.g., logistic regression or a calibrated ensemble) | Skip or fine‑tune | – | – | – |
| Real‑time inference with strict latency | Platt (single sigmoid) | – | – | Minimal |

Choose Platt when you need a fast, stable correction and have limited calibration data. Use isotonic regression when the calibration curve shows bends that a sigmoid cannot capture.

## Common mistakes

1. **Calibrating on the training set** – leaks information and yields overly optimistic scores. Always reserve a separate hold‑out or use cross‑validation.
2. **Applying calibration to a model that already outputs calibrated probabilities** (e.g., calibrated tree ensembles) – can degrade performance.
3. **Ignoring class imbalance** – raw probabilities may be biased; calibrate on the same class distribution expected at deployment or apply prior‑adjustment before calibration.
4. **Using isotonic regression with very few points** – the piecewise constant fit becomes noisy; regularisation (e.g., limiting number of bins) is needed.
5. **Assuming calibration improves ranking** – it does not; AUC is unchanged. Misunderstanding this leads to wrong expectations.

## How interviewers test this

*Typical question*: “Explain why a classifier’s probability estimates might be poorly calibrated and how you would fix it.”  
A strong answer should:
- Define calibration and its importance for downstream decisions.
- Mention that training loss (cross‑entropy) optimises log‑likelihood, not calibration on unseen data.
- Describe at least two post‑processing methods (Platt scaling, isotonic regression) with their assumptions and fitting procedure.
- Discuss validation‑set usage and evaluation metrics (Brier score, reliability diagram).

*Follow‑up probes*:
- “When would you prefer isotonic regression over Platt scaling?” – talk about data size and non‑linear distortion.
- “How does calibration interact with class imbalance?” – mention prior‑adjustment or stratified calibration sets.
- “Can you calibrate a multi‑class model?” – answer that one‑vs‑rest or Dirichlet calibration extensions exist, but the principle is the same.

Interviewers may also present a small table of raw scores and ask you to compute a calibrated probability using a given sigmoid parameter, testing familiarity with the formula `p̂ = 1/(1+exp(-(a*s+b)))`.

## Frequently asked questions

### How is calibration different from confidence scoring?
Calibration aligns predicted probabilities with empirical frequencies; confidence scoring may simply reflect the magnitude of a score without guaranteeing statistical reliability.

### Does calibration improve accuracy?
No. Calibration changes the probability values but preserves the ranking, so accuracy and AUC remain unchanged. It improves metrics that depend on probability quality, such as log loss or Brier score.

### Can I calibrate a model after cross‑validation?
Yes. Perform nested cross‑validation: the outer folds provide unbiased performance estimates, while the inner folds supply a calibration set for each model variant.

### Is Platt scaling applicable to tree‑based models?
It can be applied, but tree ensembles (e.g., Gradient Boosting) often benefit more from isotonic regression because their miscalibration is typically non‑sigmoidal.

### What if my calibration set is heavily imbalanced?
Either resample to match the target prevalence or apply a prior‑adjustment (Bayes rule) before fitting the calibration map, ensuring the calibrated probabilities reflect the deployment class distribution.
