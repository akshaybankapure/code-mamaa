---
title: Ensemble methods: bagging vs boosting
description: Learn the theory and practice of bagging vs boosting, comparing Random Forest, AdaBoost, Gradient Boosting, and XGBoost with intuition, formulas, examples...
track: ml-fundamentals
updated: 2026-12-09
review: flagged
---
Ensemble methods combine many weak learners to produce a stronger predictor. Bagging reduces variance by training models on bootstrapped subsets, while boosting reduces bias by sequentially correcting errors. Understanding both families is essential for building accurate, robust models and for answering common interview questions.

## Intuition

*Bagging* (bootstrap aggregating) builds many independent models on different random samples of the training data and averages (regression) or votes (classification) their predictions. The key idea is that averaging uncorrelated errors shrinks variance, much like flipping many coins reduces the chance of a biased outcome.

*Boosting* builds models sequentially. Each new learner focuses on the instances that previous learners mis‑predicted, typically by re‑weighting the training distribution. The ensemble adds the learners together, often with a small learning rate, to turn many weak, high‑bias models into a low‑bias, high‑accuracy predictor.

Random Forest is the canonical bagging algorithm for decision trees. AdaBoost, Gradient Boosting, and XGBoost are the most used boosting variants. AdaBoost adjusts sample weights directly; Gradient Boosting fits the negative gradient of a loss function; XG‑Boost adds regularisation, second‑order Taylor expansion, and efficient tree construction.

## How it works

### Bagging (Random Forest)

1. For *m* = 1 … M (number of trees):
   * Draw a bootstrap sample `D_m` of size *N* from the training set.
   * Grow a decision tree on `D_m`:
     - At each split, consider only a random subset of *p* features (commonly `sqrt(p)` for classification, `p/3` for regression).
     - Grow the tree to purity or a maximum depth; no pruning.
2. Prediction for a new point **x**:
   * Regression: `\hat y = (1/M) * sum_{m=1}^M T_m(x)`
   * Classification: majority vote among `T_m(x)`.

The variance reduction can be expressed as `Var(average) = (1/M) * Var(single) * (1 + (M-1)*rho)`, where `rho` is the average correlation between trees. Random feature selection reduces `rho`.

### AdaBoost (binary classification)

1. Initialise sample weights `w_i = 1/N`.
2. For *t* = 1 … T:
   * Train a weak learner `h_t` on weighted data.
   * Compute weighted error `ε_t = sum_i w_i * I(h_t(x_i) ≠ y_i) / sum_i w_i`.
   * Compute learner weight `α_t = 0.5 * ln((1-ε_t)/ε_t)`.
   * Update weights: `w_i ← w_i * exp(-α_t * y_i * h_t(x_i))`.
   * Normalise `w`.
3. Final classifier: `H(x) = sign( sum_{t=1}^T α_t * h_t(x) )`.

AdaBoost minimises an exponential loss `L = sum_i exp(-y_i * F(x_i))` where `F(x) = sum_t α_t h_t(x)`.

### Gradient Boosting (GBM)

1. Initialise model with a constant prediction `F_0(x) = argmin_γ Σ L(y_i, γ)`.
2. For *t* = 1 … T:
   * Compute pseudo‑residuals `r_i^{(t)} = -[∂L(y_i, F(x_i)) / ∂F(x_i)]_{F=F_{t-1}}`.
   * Fit a regression tree `h_t` to `(x_i, r_i^{(t)})`.
   * Compute leaf values `γ_{jt}` by solving `γ_{jt} = argmin_γ Σ_{i∈R_{jt}} L(y_i, F_{t-1}(x_i) + γ)`.
   * Update model: `F_t(x) = F_{t-1}(x) + η * h_t(x)`, where `η` is the learning rate.
3. Prediction: `\hat y = F_T(x)`.

The algorithm performs gradient descent in function space; each tree approximates the negative gradient of the loss.

### XGBoost (enhanced GBM)

XGBoost adds:

* Second‑order Taylor approximation of loss: `L ≈ Σ [g_i * ΔF_i + 0.5 * h_i * ΔF_i^2]` where `g_i` and `h_i` are first and second derivatives.
* Regularisation term `Ω(h) = γ * T + 0.5 * λ * Σ w_j^2` (γ penalises number of leaves, λ penalises leaf weights).
* Exact/approximate split finding with histogram bins.
* Column‑wise subsampling (`colsample_bytree`) and row subsampling (`subsample`).
* Parallel tree construction and out‑of‑core handling.

The leaf weight for a region `R` is `w* = - Σ g_i / (Σ h_i + λ)`. The gain from a split is `0.5 * [ (Σ_left g)^2 / (Σ_left h + λ) + (Σ_right g)^2 / (Σ_right h + λ) - (Σ_all g)^2 / (Σ_all h + λ) ] - γ`.

## Worked example

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
import xgboost as xgb

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. Random Forest (bagging)
rf = RandomForestClassifier(n_estimators=200, max_features='sqrt', random_state=0)
rf.fit(X_train, y_train)
print('RF acc', accuracy_score(y_test, rf.predict(X_test)))

# 2. AdaBoost (boosting)
ab = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=0)
ab.fit(X_train, y_train)
print('AdaBoost acc', accuracy_score(y_test, ab.predict(X_test)))

# 3. Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1,
                                max_depth=3, random_state=0)
gb.fit(X_train, y_train)
print('GBM acc', accuracy_score(y_test, gb.predict(X_test)))

# 4. XGBoost
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest  = xgb.DMatrix(X_test, label=y_test)
params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'eta': 0.1,
    'max_depth': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'lambda': 1.0,
    'gamma': 0.1,
}
bst = xgb.train(params, dtrain, num_boost_round=200)
pred = (bst.predict(dtest) > 0.5).astype(int)
print('XGB acc', accuracy_score(y_test, pred))
```

The script trains each ensemble on the same data split, prints accuracy, and demonstrates that boosting (GBM, XGBoost) often outperforms bagging on this moderate‑size, high‑dimensional dataset, while AdaBoost may lag if the data contain noisy labels.

## When to use it and trade‑offs

| Method | Strength | Weakness | Typical use‑case |
|--------|----------|----------|------------------|
| Random Forest | Low variance, robust to noisy features, easy to tune | Can be biased if trees are shallow; slower prediction than a single tree | Baselines, high‑dimensional tabular data, interpretability via feature importance |
| AdaBoost | Simple, works well with low‑noise data, focuses on hard examples | Sensitive to outliers; exponential loss can over‑fit noisy labels | Small to medium datasets where weak learners (e.g., decision stumps) are sufficient |
| Gradient Boosting | Strong predictive power, flexible loss functions, handles mixed data | Requires careful regularisation (learning rate, depth); training can be slow | Winning solutions in Kaggle competitions, when you need fine control over bias‑variance |
| XGBoost | Faster training, built‑in regularisation, handles missing values, scalable | More hyperparameters; memory‑intensive for very large datasets | Large‑scale tabular problems, production pipelines where speed and accuracy matter |

Guidelines:

* Start with Random Forest for a quick sanity check.
* If performance plateaus, move to Gradient Boosting or XGBoost and tune `learning_rate`, `max_depth`, `n_estimators`.
* Use AdaBoost only when you have clean data and need a lightweight model.

## Common mistakes

1. **Confusing bagging with boosting** – treating them as interchangeable leads to wrong hyperparameter choices (e.g., using high `max_depth` in AdaBoost, which defeats its bias‑reduction goal).
2. **Ignoring correlation** – building many identical trees (no feature subsampling) yields little variance reduction.
3. **Over‑fitting the number of estimators** – adding trees indefinitely improves training loss but harms generalisation; monitor validation error or use early stopping.
4. **Using default learning rate (1.0) in GBM** – results in noisy fits; typical values are 0.01–0.1.
5. **Neglecting regularisation in XGBoost** – omitting `lambda`, `alpha`, or `gamma` can cause deep trees to over‑fit.
6. **Mismatching loss and task** – applying regression loss to classification data (or vice‑versa) yields meaningless gradients.

## How interviewers test this

* **Conceptual question**: “Explain the difference between bagging and boosting.” A strong answer mentions variance vs bias reduction, independent vs sequential learners, and typical algorithms.
* **Algorithm walk‑through**: “Describe one iteration of AdaBoost.” Expect the candidate to state weight update, error computation, and α calculation.
* **Complexity discussion**: “Compare training time and prediction latency of Random Forest vs XGBoost.” Look for O(M·N·log N) vs O(T·L·log N) explanations and mention parallelism.
* **Practical scenario**: “You have a noisy tabular dataset with 100 k rows and 200 features. Which ensemble would you try first and why?” Good answer cites Random Forest for robustness, then boosting with regularisation if needed.
* **Follow‑ups**: “How does XGBoost’s second‑order approximation improve over classic GBM?” – candidate should discuss curvature information and more accurate leaf weight estimation.
* **Hyper‑parameter tuning**: “What are the most important hyper‑parameters for XGBoost and how would you optimise them?” – mention `eta`, `max_depth`, `subsample`, `colsample_bytree`, `lambda`, and suggest using cross‑validation or Bayesian optimisation.

## Frequently asked questions

### How does bagging reduce variance mathematically?
Averaging *M* uncorrelated estimators reduces variance by a factor of `1/M`. In practice, random feature selection lowers the correlation `ρ` between trees, giving the variance formula `Var_avg = (1/M) * Var_single * (1 + (M‑1)ρ)`.

### Why does AdaBoost focus on mis‑classified points?
AdaBoost minimises exponential loss, whose gradient places higher weight on points with large negative margins (`y_i F(x_i)`). Updating `w_i` with `exp(-α_t y_i h_t(x_i))` increases the influence of errors, forcing the next learner to address them.

### When is XGBoost preferable to plain Gradient Boosting?
When you need faster training on large data, better regularisation, handling of missing values, or built‑in support for parallel tree growth. XGBoost’s second‑order Taylor expansion also yields more accurate leaf weight updates.

### Can bagging be applied to models other than decision trees?
Yes. Any high‑variance learner (e.g., k‑nearest neighbours, neural networks) can be bagged. However, tree‑based bagging is most common because trees are cheap to train and naturally support bootstrap sampling.

### How do learning rate and number of trees interact in boosting?
A smaller learning rate `η` reduces each tree’s contribution, requiring more trees to achieve the same training loss. This often improves generalisation because the model learns more slowly and can avoid over‑fitting. Early stopping based on validation error is a practical way to balance them.
