---
title: Bias in data and models
description: Learn to distinguish statistical, representation, and algorithmic bias, understand their causes, and apply practical mitigation strategies for fair ML systems.
track: ml-fundamentals
updated: 2026-12-10
review: passed
---
What bias in data and models means is that systematic errors can enter a learning pipeline from the data collection process, the way features describe reality, or the learning algorithm itself. It matters because unchecked bias leads to unfair predictions, reduced generalisation, and legal or reputational risk for organisations deploying ML.  

## Intuition  

Statistical bias is the difference between the expected prediction of a model and the true underlying relationship. It is a property of the estimator: a highly biased model consistently overshoots or undershoots the target regardless of the sample.  

Representation bias arises when the training data do not faithfully capture the diversity of the real‑world population. If certain groups are under‑represented, the model learns patterns that reflect the dominant subgroup, causing disparate performance.  

Algorithmic bias is introduced by the learning procedure itself—choice of loss, optimisation, regularisation, or post‑processing—that favours some outcomes over others. Even with perfectly balanced data, a loss that penalises false negatives more than false positives can produce skewed predictions.  

All three interact: a biased estimator trained on a mis‑representative dataset can amplify unfairness, while algorithmic choices can either mitigate or exacerbate the problem.  

## How it works  

### Statistical bias  

For a supervised regression problem, let the true relationship be `y = f(x) + ε` with `E[ε]=0`. A learning algorithm produces an estimator `\hat f`. The bias at a point `x` is  

`bias(x) = E[\hat f(x)] - f(x)`  

where the expectation is over all possible training sets. High bias typically stems from overly simple hypothesis spaces (e.g., linear model for a nonlinear truth).  

### Representation bias  

Define the data distribution as `P_train(x, y)` and the target deployment distribution as `P_real(x, y)`. Representation bias exists when `P_train ≠ P_real`. A common metric is the *distribution shift* measured by the KL divergence  

`KL(P_real || P_train) = Σ_x P_real(x) log(P_real(x)/P_train(x))`  

Large divergence indicates that some sub‑populations are missing or rare in the training set.  

### Algorithmic bias  

Consider a binary classifier with predictions `\hat y ∈ {0,1}` and a loss `L( \hat y, y)`. If the loss weights classes unequally, e.g.,  

`L = w_0 * 1{y=0, \hat y=1} + w_1 * 1{y=1, \hat y=0}`  

with `w_1 > w_0`, the optimiser will preferentially reduce false negatives, potentially inflating false positives for under‑represented groups.  

#### Mitigation formulas  

* Re‑weighting*: assign sample weight `α_i = 1 / P_train(g_i)` where `g_i` is the group label. The weighted empirical risk becomes  

`R_w = (1/N) Σ_i α_i * L(\hat y_i, y_i)`  

* Adversarial debiasing*: minimise  

`min_θ max_φ  E[ L_task( f_θ(x), y) - λ * L_adv( g_φ(f_θ(x)), g ) ]`  

where `g` is the protected attribute and `λ` balances task performance against fairness.  

* Post‑processing calibration*: adjust predicted probabilities `p̂` to satisfy equalised odds by solving a constrained optimisation that aligns true‑positive rates across groups.  

## Worked example  

Suppose we train a logistic regression model to predict loan approval (`y=1` approved) from two features: `income` and `credit_score`. The dataset contains 10 000 applicants, but only 500 belong to a minority group.  

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

# synthetic data
np.random.seed(0)
N = 10000
group = np.random.choice([0, 1], size=N, p=[0.95, 0.05])   # 0 = majority, 1 = minority
income = np.random.normal(50, 15, N) + 10 * group          # minority slightly richer
score = np.random.normal(600, 100, N) - 20 * group        # minority slightly lower score
prob = 1 / (1 + np.exp(-(0.02*income + 0.003*score - 5))) # true underlying odds
y = np.random.binomial(1, prob)

df = pd.DataFrame(dict(income=income, score=score, y=y, group=group))

# baseline model (no mitigation)
model = LogisticRegression(solver='lbfgs')
model.fit(df[['income', 'score']], df['y'])
pred = model.predict(df[['income', 'score']])

cm = confusion_matrix(df['y'], pred)
print('Overall confusion matrix\\n', cm)

# group‑wise recall (true positive rate)
for g in [0, 1]:
    mask = df['group'] == g
    tp = np.sum((pred[mask] == 1) & (df['y'][mask] == 1))
    fn = np.sum((pred[mask] == 0) & (df['y'][mask] == 1))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    print(f'Group {g} recall: {recall:.3f}')
```

Typical output shows overall accuracy ≈ 0.78, but minority group recall drops to ≈ 0.62.  

**Mitigation with re‑weighting**  

```python
# compute inverse frequency weights
weights = np.where(df['group']==0, 1/0.95, 1/0.05)

model_w = LogisticRegression(solver='lbfgs')
model_w.fit(df[['income', 'score']], df['y'], sample_weight=weights)
pred_w = model_w.predict(df[['income', 'score']])

for g in [0, 1]:
    mask = df['group'] == g
    tp = np.sum((pred_w[mask] == 1) & (df['y'][mask] == 1))
    fn = np.sum((pred_w[mask] == 0) & (df['y'][mask] == 1))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    print(f'Weighted group {g} recall: {recall:.3f}')
```

After re‑weighting, minority recall rises to ≈ 0.73 with a modest drop in majority recall, illustrating a trade‑off between overall performance and fairness.  

## When to use it and trade‑offs  

| Situation                                   | Preferred bias type to address | Typical mitigation | Trade‑off impact |
|--------------------------------------------|--------------------------------|--------------------|------------------|
| Simple under‑fitting model (high error)    | Statistical bias               | Increase model capacity, add non‑linear features | May raise variance, need regularisation |
| Training data missing sub‑populations       | Representation bias            | Resample, collect more data, re‑weight | Can increase variance, longer training |
| Loss function penalises one class heavily   | Algorithmic bias               | Cost‑sensitive learning, adversarial debiasing | May reduce task‑specific metric (e.g., AUC) |
| Fairness regulations demand equalised odds | Algorithmic bias (post‑processing) | Calibration, threshold adjustment per group | May lower overall accuracy, requires monitoring |

Choose the mitigation that aligns with business constraints: if regulatory compliance is paramount, accept a modest drop in global performance; if predictive power is the sole goal, focus on reducing statistical bias first.  

## Common mistakes  

* **Equating low overall error with fairness** – a model can achieve 95 % accuracy while systematically misclassifying a protected group.  
* **Applying re‑weighting without checking variance** – extreme weights amplify noise, leading to unstable gradients.  
* **Treating bias as a one‑time fix** – data drift can re‑introduce representation bias after deployment.  
* **Ignoring the interaction between bias types** – fixing statistical bias with a more complex model may worsen representation bias if the new model overfits the majority subgroup.  
* **Using fairness metrics without context** – equalised odds, demographic parity, and calibration serve different legal and business goals; picking the wrong one can give a false sense of fairness.  

## How interviewers test this  

* **Typical question**: “Explain the difference between statistical, representation, and algorithmic bias and give an example of how you would mitigate each.”  
  *Strong answer*: defines each bias concisely, cites a concrete scenario (e.g., linear regression on nonlinear data, under‑represented ethnicity in a hiring model, loss weighting in medical diagnosis), and mentions a specific mitigation (model complexity, data augmentation/re‑weighting, adversarial debiasing).  

* **Follow‑up**: “If you cannot collect more data for the minority group, what alternatives exist?” – Expect discussion of synthetic data generation, importance sampling, or post‑processing calibration.  

* **Coding prompt**: “Implement re‑weighting for a binary classifier and show the effect on group‑wise recall.” – Candidate should write a short script similar to the worked example, explain the weight formula, and interpret results.  

* **Design question**: “How would you monitor bias after deployment?” – Look for a pipeline that logs group‑wise metrics, uses drift detection (e.g., KL divergence), and triggers retraining or threshold adjustment.  

## Frequently asked questions  

### How does statistical bias relate to the bias‑variance trade‑off?  
Statistical bias is one side of the bias‑variance decomposition; reducing bias typically requires a more flexible hypothesis space, which increases variance. Managing both is the essence of the bias‑variance trade‑off ([see bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/)).  

### Can representation bias be fully eliminated by oversampling?  
Oversampling balances class frequencies but does not create new information. It can reduce disparity in metrics but may increase variance and overfit duplicated examples. Collecting authentic, diverse data remains the most robust solution.  

### Why might adversarial debiasing hurt model accuracy?  
The adversary forces the predictor to hide information about the protected attribute, which can remove useful signal correlated with the target. The resulting predictor may be less accurate on the primary task, especially when the attribute is predictive.  

### Is it ever acceptable to ignore algorithmic bias?  
Only if the loss function aligns perfectly with the fairness objective and the deployment context has no regulatory or ethical constraints. In most real‑world settings, algorithmic bias must be examined because loss design often reflects business priorities rather than societal fairness.  

### How do calibration techniques help with algorithmic bias?  
Calibration adjusts predicted probabilities so that they reflect true outcome frequencies across groups, directly addressing disparities in predicted risk. Properly calibrated scores enable fair thresholding and are essential for downstream decision‑making.  

---  

By clearly separating statistical, representation, and algorithmic bias, and by applying targeted mitigation—model redesign, data‑level interventions, or algorithmic adjustments—engineers can build ML systems that are both accurate and equitable.
