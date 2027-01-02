---
title: Permutation feature importance vs. SHAP values
description: Learn the differences between permutation feature importance and SHAP values, covering intuition, algorithms, cost, assumptions, and interview tips.
track: stats-experimentation
updated: 2026-12-22
review: passed
---
What are permutation feature importance and SHAP values, and why do they matter? Both methods quantify how each input variable contributes to a model’s predictions, enabling debugging, trust‑building, and feature selection. Understanding their trade‑offs helps you choose the right tool for a given project and answer interview questions with confidence.  

## Intuition  

Permutation importance treats the model as a black box. If you randomly shuffle one feature across the validation set, the model can no longer rely on the original relationship between that feature and the target. The resulting drop in performance tells you how much the model depended on that feature.  

SHAP (SHapley Additive exPlanations) stems from cooperative game theory. Each feature is a “player” that contributes to the model’s output. The Shapley value is the average marginal contribution of a feature across all possible subsets of features. Intuitively, SHAP answers: “If we build the model with every possible combination of other features, how much does adding this feature change the prediction on average?” This yields a consistent, locally accurate attribution for every individual prediction.  

## How it works  

### Permutation feature importance  

1. **Select a performance metric** (e.g., accuracy, ROC‑AUC, RMSE).  
2. **Compute baseline score** on a hold‑out set: `score_baseline = metric(y_true, y_pred)`.  
3. **For each feature `j`:**  
   a. Create a copy of the validation data.  
   b. Randomly permute column `j`, breaking its association with the target while preserving its marginal distribution.  
   c. Generate predictions with the unchanged model on the permuted data.  
   d. Compute the metric again: `score_perm_j = metric(y_true, y_pred_perm)`.  
   e. Importance = `score_baseline – score_perm_j`.  
4. Optionally repeat steps 3a‑3e several times and average to reduce variance.  

Key formula (in plain text):  
`importance_j = metric(y_true, f(X)) – metric(y_true, f(X_perm_j))`  

where `f` is the trained model and `X_perm_j` is the dataset with column `j` shuffled.  

### SHAP values  

1. **Define the model output function** `f(x)` (e.g., probability of class 1).  
2. **For a given instance `x` and feature set `S` (subset of all features):** compute the marginal contribution of feature `i` as  
   `Δ_i(S) = f(x_{S∪{i}}) – f(x_S)`.  
   Here `x_S` denotes the input where features not in `S` are replaced by a background value (often the dataset mean or a sample of training points).  
3. **Shapley value for feature `i`** is the average of `Δ_i(S)` over all possible subsets `S` that do not contain `i`:  
   `ϕ_i = Σ_{S⊆N\{i}} (|S|! (|N|‑|S|‑1)! / |N|!) * Δ_i(S)`  
   where `N` is the set of all features. The combinatorial coefficient ensures each ordering of features is weighted equally.  
4. **Practical computation** uses approximations: Kernel SHAP (model‑agnostic, weighted linear regression on sampled coalitions), Tree SHAP (exact for tree ensembles), or Deep SHAP (leverages DeepLIFT for neural nets).  

SHAP values satisfy **additivity**: the sum of attributions equals the difference between the model output and the expected output under the background distribution (`f(x) = φ_0 + Σ_i φ_i`). Permutation importance does not have this property; it provides a global importance score rather than a per‑prediction decomposition.  

## Worked example  

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import shap

# Synthetic binary classification data
X, y = shap.datasets.adult()
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=0
)

# Train a random forest
model = RandomForestClassifier(n_estimators=100, random_state=0)
model.fit(X_train, y_train)

# ---- Permutation importance ----
def perm_importance(model, X, y, metric):
    baseline = metric(y, model.predict_proba(X)[:, 1])
    importances = {}
    for col in X.columns:
        X_perm = X.copy()
        X_perm[col] = np.random.permutation(X_perm[col].values)
        score = metric(y, model.predict_proba(X_perm)[:, 1])
        importances[col] = baseline - score
    return importances

perm_imp = perm_importance(model, X_val, y_val, roc_auc_score)
print("Top permutation features:", sorted(perm_imp, key=perm_imp.get, reverse=True)[:5])

# ---- SHAP values (Tree SHAP) ----
explainer = shap.TreeExplainer(model, X_train)
shap_values = explainer.shap_values(X_val)[1]   # class 1
# Mean absolute SHAP value per feature
shap_imp = np.abs(shap_values).mean(axis=0)
shap_imp_series = pd.Series(shap_imp, index=X_val.columns)
print("Top SHAP features:", shap_imp_series.sort_values(ascending=False).head())
```

The script prints two ranked lists. In many cases the top features overlap, but SHAP often surfaces interactions that permutation may miss because it evaluates each feature in isolation.  

## When to use it and trade‑offs  

| Aspect | Permutation importance | SHAP values |
|--------|------------------------|-------------|
| **Model access** | Black‑box; works with any fitted estimator | Requires model‑specific explainer for efficiency (Tree SHAP, Deep SHAP) or Kernel SHAP (slow) |
| **Computational cost** | O(p × k) model evaluations (p = features, k = repeats) | Exact for trees in O(T·L) per sample (T = number of trees, L = max depth); exponential in the number of features in the general (model‑agnostic) case; approximations add overhead |
| **Interpretability** | Global, single number per feature; no per‑instance insight | Both global (mean |ϕ|) and local (ϕ_i for each prediction) |
| **Assumptions** | Features are independent; shuffling breaks only the target relationship | Relies on additive feature contributions; respects feature dependence when the background distribution captures it |
| **Robustness to correlated features** | Can underestimate importance of correlated groups (importance is shared) | Attributions can still be affected by correlation; the distribution of credit among correlated features may be ambiguous and depends on the chosen background |
| **Ease of implementation** | Simple, few lines of code | Requires additional libraries, careful background selection |

Use permutation when you need a quick, model‑agnostic sanity check and computational budget is tight. Choose SHAP when you need consistent local explanations, when feature interactions matter, or when you must present attributions to stakeholders.  

## Common mistakes  

1. **Evaluating on training data** – both methods assume an out‑of‑sample set; using the training set inflates importance because the model has already memorised patterns.  
2. **Ignoring feature correlation** – shuffling a correlated feature can artificially lower its importance; the remedy is to group correlated variables or use conditional permutation.  
3. **Choosing an inappropriate background for SHAP** – a background that does not reflect the data distribution leads to misleading attributions; use a representative subset of the training data.  
4. **Treating SHAP values as causal** – they explain model behaviour, not underlying causal relationships.  
5. **Neglecting randomness** – permutation importance varies with each shuffle; failing to repeat and average yields noisy rankings.  

## How interviewers test this  

*Typical question*: “Explain the difference between permutation feature importance and SHAP values. When would you prefer one over the other?”  

A strong answer should:  
- Define each method succinctly.  
- Mention that permutation is model‑agnostic, cheap, and provides a global importance score, while SHAP offers additive, locally accurate attributions and can be exact for tree models.  
- Discuss computational complexity (O(p × k) vs. O(T·L) per sample for Tree SHAP, with exponential worst‑case for model‑agnostic SHAP).  
- Highlight assumptions about feature independence and the impact of correlated variables.  
- Give a concrete scenario (e.g., rapid model debugging vs. explaining individual loan decisions).  

*Follow‑up probes*:  
- “How would you handle highly correlated features when using permutation importance?” → talk about conditional permutation or grouping.  
- “What background dataset would you choose for SHAP and why?” → suggest a random sample of the training set or the mean for tabular data.  
- “Can you compute confidence intervals for these importance scores?” → reference bootstrap approaches or specialized methods for feature‑importance uncertainty.  

## Frequently asked questions  

### How does permutation importance handle categorical variables?  
It shuffles the categorical column just like any other column, preserving the original category frequencies. For high‑cardinality categories, the shuffled values may create unlikely combinations, slightly inflating the measured drop.  

### Why are SHAP values additive?  
SHAP enforces the property `f(x) = φ_0 + Σ_i φ_i`, where `φ_0` is the expected model output under the background distribution. This follows directly from the Shapley value definition, guaranteeing that the sum of attributions exactly reconstructs the prediction.  

### Can I use permutation importance with cross‑validation?  
Yes. Compute the importance on each validation fold and average across folds. This reduces variance and aligns with standard cross‑validation practice.  

### Is SHAP always more accurate than permutation importance?  
Not necessarily. Accuracy depends on the model type and the quality of the background distribution. For linear models, permutation may give identical rankings, while for deep nets Kernel SHAP can be noisy and expensive.  

### How do I choose the number of repetitions for permutation importance?  
A common practice is 5–10 repeats; more repeats reduce variance but increase runtime linearly. You can monitor the standard deviation of importance scores and stop when it stabilises.  

---  

Understanding both permutation feature importance and SHAP values equips you to diagnose models, communicate insights, and answer interview challenges with depth and precision.
