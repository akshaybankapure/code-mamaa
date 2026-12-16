---
title: Model calibration techniques
description: Learn how Platt scaling and isotonic regression adjust classifier outputs, why they matter for interview questions, and practical examples.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Platt scaling and isotonic regression are post‑processing techniques that map raw classifier scores to calibrated probability estimates. They are commonly used to improve the reliability of probabilistic outputs from models such as SVMs or neural nets, especially when the scores are not well‑aligned with true class frequencies.  

## Explanation  
Platt scaling fits a sigmoid function to the validation scores:  
`p = 1 / (1 + exp(A * s + B))`  
where `s` is the raw score and `A, B` are learned by maximum likelihood on a held‑out set. It does not assume any particular distribution of the scores; it fits a logistic regression model to the scores.  

Isotonic regression is a non‑parametric, monotonic mapping that solves:  
`min Σ (y_i - f(s_i))^2` subject to `f(s_i) ≤ f(s_j)` if `s_i ≤ s_j`.  
It uses the pair‑wise ordering of scores and can fit arbitrary shapes, at the cost of higher variance and the need for more data.  

Both methods are evaluated with calibration curves or the Brier score, which measures mean squared error between predicted probabilities and true labels.  

## Example  
```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

svm = SVC(kernel='linear', probability=True, random_state=42)
svm.fit(X_train, y_train)

# Platt scaling
platt = CalibratedClassifierCV(base_estimator=svm, method='sigmoid', cv='prefit')
platt.fit(X_train, y_train)
print(platt.predict_proba(X_test)[:5])
```
The output probabilities will be more aligned with empirical frequencies compared to the raw `SVC` decision function outputs.  

## Why it matters in interviews  
Interviewers often ask how to turn a high‑accuracy but poorly calibrated model into a trustworthy decision tool. Knowing Platt scaling and isotonic regression demonstrates understanding of probabilistic outputs, evaluation metrics like the Brier score, and the trade‑off between parametric simplicity and flexibility.  

## Related terms  
- **Calibration curve** – visual comparison of predicted vs. observed probabilities.  
- **Brier score** – mean squared error of probability predictions.  
- **Platt scaling** – sigmoid mapping of scores to probabilities.  
- **Isotonic regression** – monotonic non‑parametric calibration.  
- **Cross‑entropy loss** – training objective for probabilistic classifiers.  
- **Ensemble methods** – bagging or boosting can affect calibration quality.  

### Frequently asked questions  
#### What is the difference between Platt scaling and isotonic regression?  
Platt scaling fits a parametric sigmoid, requiring fewer data and being less prone to overfitting, while isotonic regression is non‑parametric and can capture arbitrary monotonic relationships but needs more data to avoid high variance.  

#### When should I use isotonic regression over Platt scaling?  
Use isotonic regression when the score distribution is highly non‑linear or when you have a large validation set; otherwise, Platt scaling is simpler and often sufficient.  

#### Can calibration improve a model’s accuracy?  
Calibration does not change the ranking of predictions, so accuracy typically stays the same. It improves the quality of probability estimates, which is critical for decision‑making thresholds and risk‑sensitive applications.
