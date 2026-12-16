---
title: Hyperparameter optimisation techniques
description: Learn the intuition, mechanics, and trade‑offs of grid search, random search, Bayesian optimisation, and Hyperband, with examples and interview tips.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
What hyperparameter optimisation does is automatically search for the combination of model settings that yields the best validation performance. It matters because well‑tuned hyperparameters can close the gap between a decent model and a production‑ready one, often more effectively than additional data or a larger architecture.

## Intuition  

Hyperparameters control aspects of learning that are not directly learned from data: learning‑rate schedules, regularisation strength, tree depth, number of layers, etc. Think of the search space as a landscape where each point is a particular setting and the height is the validation score. Grid search walks the landscape on a regular lattice, random search samples points uniformly, Bayesian optimisation builds a probabilistic model of the landscape to propose promising points, and Hyperband allocates resources adaptively, discarding poor configurations early. The goal is to spend as little compute as possible while finding a near‑optimal peak.

## How it works  

### Grid search  

1. Define a discrete set of values for each hyperparameter, e.g. `C ∈ {0.1,1,10}` and `kernel ∈ {linear,rbf}`.  
2. Form the Cartesian product of all sets – this is the grid.  
3. For each combination:  
   * Train the model on the training folds.  
   * Evaluate on a validation fold (commonly via cross‑validation).  
4. Return the combination with the best average score.  

The total number of trials is the product of the cardinalities. No formula beyond that is needed.

### Random search  

1. Specify a distribution for each hyperparameter (uniform, log‑uniform, categorical).  
2. Sample `N` points independently from these distributions.  
3. Evaluate each point as in grid search.  

Random search does not suffer from the curse of dimensionality as badly because it does not exhaustively cover irrelevant dimensions. The expected number of trials to hit a region of interest scales with its volume, not with the number of dimensions.

### Bayesian optimisation  

1. Initialise with `k` random evaluations (often 5–10).  
2. Fit a surrogate model `p(y|x)` to the observed scores, commonly a Gaussian process (GP) or a Tree‑structured Parzen Estimator (TPE).  
3. Define an acquisition function `a(x)` that balances exploitation (high predicted mean) and exploration (high predicted variance). Typical choices: Expected Improvement `EI(x) = E[max(0, f(x) - f_best)]` or Upper Confidence Bound `UCB(x) = μ(x) + κ·σ(x)`.  
4. Optimise `a(x)` to propose the next hyperparameter vector `x_next`.  
5. Evaluate `x_next`, update the surrogate, and repeat until budget is exhausted.  

Key formulas (GP case):  

* Posterior mean `μ(x) = k(x, X)·K^{-1}·y`  
* Posterior variance `σ²(x) = k(x, x) - k(x, X)·K^{-1}·k(X, x)`  

where `k` is the kernel function, `X` the matrix of observed points, and `y` their scores.

### Hyperband  

Hyperband treats hyperparameter optimisation as a multi‑armed bandit problem with early stopping.

1. Choose a maximum resource `R` (e.g., number of epochs) and a down‑sampling rate `η` (commonly 3 or 4).  
2. For each bracket `s` from `0` to `⌊log_η(R)⌋`:  
   * Set `n = ⌈ (⌊log_η(R)⌋ + 1)·η^s / (s + 1) ⌉` configurations.  
   * Allocate `r = R·η^{-s}` resources to each configuration.  
   * Run successive halving: after each round, keep the top `1/η` fraction and multiply the allocated resources by `η`.  
3. The bracket with the largest `s` explores many configurations briefly; the bracket with `s=0` explores few configurations thoroughly.  

Hyperband’s advantage is that it automatically balances breadth and depth without a surrogate model.

## Worked example  

Suppose we train a gradient‑boosted decision tree on a tabular dataset and want to optimise two hyperparameters: `max_depth ∈ {3,5,7,9}` and `learning_rate ∈ {0.01,0.1,0.3}`.  

```python
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from xgboost import XGBClassifier

param_grid = {
    "max_depth": [3, 5, 7, 9],
    "learning_rate": [0.01, 0.1, 0.3],
}
# Grid search
best_score = -np.inf
best_cfg = None
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for d in param_grid["max_depth"]:
    for lr in param_grid["learning_rate"]:
        model = XGBClassifier(max_depth=d, learning_rate=lr, n_estimators=100,
                              use_label_encoder=False, eval_metric="logloss")
        scores = cross_val_score(model, X, y, cv=kf, scoring="roc_auc")
        mean = scores.mean()
        if mean > best_score:
            best_score, best_cfg = mean, (d, lr)

print("Best grid:", best_cfg, "AUC:", best_score)
```

For random search we replace the nested loops with `np.random.choice` on a log‑uniform distribution for `learning_rate`.  

A Bayesian optimisation snippet using the `optuna` library (which implements TPE) looks like:

```python
import optuna
from sklearn.model_selection import cross_val_score

def objective(trial):
    d = trial.suggest_int("max_depth", 3, 10)
    lr = trial.suggest_loguniform("learning_rate", 1e-3, 0.5)
    model = XGBClassifier(max_depth=d, learning_rate=lr,
                          n_estimators=200, use_label_encoder=False,
                          eval_metric="logloss")
    return cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)
print(study.best_params, study.best_value)
```

Running Hyperband via the `ray[tune]` API:

```python
from ray import tune
from ray.tune import schedulers

config = {
    "max_depth": tune.choice([3,5,7,9]),
    "learning_rate": tune.loguniform(1e-3, 0.5),
    "n_estimators": 1000,   # treated as resource
}
scheduler = tune.schedulers.HyperBandScheduler(max_t=1000, reduction_factor=3)

tune.run(
    tune.with_parameters(
        lambda config: cross_val_score(
            XGBClassifier(max_depth=config["max_depth"],
                         learning_rate=config["learning_rate"],
                         n_estimators=config["n_estimators"],
                         use_label_encoder=False,
                         eval_metric="logloss"),
            X, y, cv=3, scoring="roc_auc"
        ).mean()
    ),
    config=config,
    scheduler=scheduler,
    num_samples=50,
    resources_per_trial={"cpu": 2}
)
```

In this toy scenario, grid search evaluates 12 points, random search 30 random points, Bayesian optimisation typically finds a near‑optimal configuration within 15 trials, and Hyperband discards poor configurations after a few epochs, often reaching comparable performance with less total training time.

## When to use it and trade‑offs  

| Method          | Search space size | Computational budget | Parallelism | Strengths                              | Weaknesses                               |
|-----------------|-------------------|----------------------|------------|----------------------------------------|------------------------------------------|
| Grid search     | Small, discrete   | High (exponential)   | Easy       | Exhaustive, reproducible               | Scales poorly, wasteful in irrelevant dims |
| Random search   | Medium‑large      | Moderate             | Easy       | Finds good configs quickly in high‑dim | No model of the landscape, may miss narrow optima |
| Bayesian opt.   | Continuous/large  | Moderate‑high        | Limited*   | Sample‑efficient, exploits past info   | Surrogate fitting overhead, less parallel |
| Hyperband       | Any (incl. deep nets) | Low‑moderate      | High       | Early stopping saves compute          | Requires a clear notion of “resource” (epochs, data size) |

\* Parallel Bayesian optimisation is possible but each trial depends on the surrogate, so speed‑up is sub‑linear.

## Common mistakes  

1. **Tuning on the test set** – always reserve a hold‑out set that is never touched during optimisation; otherwise reported performance is optimistic.  
2. **Ignoring randomness** – many algorithms (e.g., stochastic gradient descent) have variance; use multiple seeds or cross‑validation to obtain stable estimates.  
3. **Too coarse grids** – a grid that skips orders of magnitude for learning rate can miss the optimum; combine log‑scale sampling with random search.  
4. **Mis‑specifying the resource for Hyperband** – treating number of trees as a resource while also varying `n_estimators` leads to double counting.  
5. **Neglecting the bias‑variance trade‑off** – aggressive regularisation may lower variance but increase bias; optimisation should be guided by validation curves, not a single score. See [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/).  

## How interviewers test this  

*Typical question*: “Explain the differences between grid search, random search, Bayesian optimisation and Hyperband. When would you choose each?”  

A strong answer mentions: exhaustive vs stochastic vs model‑based vs resource‑adaptive strategies; discusses dimensionality, budget, and parallelism; cites concrete scenarios (small discrete space → grid, large continuous space with limited budget → Bayesian, deep learning with many epochs → Hyperband).  

*Follow‑ups*:  
- “How does the choice of acquisition function affect Bayesian optimisation?” – discuss exploitation vs exploration, e.g., EI vs UCB.  
- “What metric would you optimise for an imbalanced classification problem?” – refer to appropriate metric from the [classification metrics cheat sheet](/library/cheat-sheets/classification-metrics/).  
- “How would you avoid overfitting the hyperparameters?” – suggest nested cross‑validation or a separate validation set.  

Interviewers may also present a code snippet and ask the candidate to spot inefficiencies (e.g., using a fixed `n_estimators` with Hyperband).  

## Frequently asked questions  

### How many trials are enough for random search?  
There is no universal number; a rule of thumb is to allocate roughly `10 * d` trials, where `d` is the number of hyperparameters, but always monitor convergence of the validation score.

### Can Bayesian optimisation handle categorical variables?  
Yes. Tree‑structured Parzen Estimators (TPE) model categorical choices as separate probability densities, while GP kernels require one‑hot encoding or specialised kernels.

### Does Hyperband guarantee the globally optimal configuration?  
No. Hyperband only guarantees that, given the same resource budget, it will not perform worse than random search on average. It can miss configurations that need many resources to show their merit.

### Should I combine Bayesian optimisation with early stopping?  
Combining them is possible (e.g., BOHB) but adds complexity. Pure Bayesian optimisation assumes full evaluations; early stopping introduces noise that the surrogate must model.

### How does hyperparameter optimisation interact with regularisation?  
Regularisation hyperparameters (L1/L2 strength, dropout rate) directly affect the bias‑variance balance. Tuning them jointly with model capacity (e.g., depth) helps locate a sweet spot, as discussed in [L1 vs L2 regularization](/library/compare/l1-vs-l2-regularization/).  

---  

By
