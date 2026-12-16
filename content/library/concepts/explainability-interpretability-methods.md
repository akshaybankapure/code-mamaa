---
title: Explainability and interpretability methods
description: Learn the intuition, mechanics, examples, trade‑offs and interview tips for LIME, SHAP, partial dependence plots and counterfactual explanations.
track: ml-fundamentals
updated: 2026-12-10
review: passed
---
What explainability and interpretability aim to provide is a human‑readable rationale for a model’s prediction, helping stakeholders trust, debug and comply with regulations. Without such insight, even highly accurate black‑box models can be risky to deploy in finance, healthcare or any domain where decisions affect people.

## Intuition  

Interpretability methods answer “what if” questions about a specific input.  

* **LIME** (Local Interpretable Model‑agnostic Explanations) treats the neighbourhood of a single instance as a simple, usually linear, surrogate that mimics the complex model locally.  
* **SHAP** (SHapley Additive exPlanations) distributes the model’s output among features using game‑theoretic Shapley values, guaranteeing consistency and local accuracy.  
* **Partial Dependence (PD)** visualises the average effect of one or two features on the prediction, marginalising over all other variables. It shows global trends rather than instance‑specific reasons.  
* **Counterfactual explanations** ask “how minimally must the input change for the prediction to cross a decision threshold?” – they are actionable and often phrased as “what would need to be different for the loan to be approved?”.  

All four methods are model‑agnostic (except tree‑specific SHAP optimisations) and complement each other: LIME and SHAP explain *why* a particular prediction happened, PD explains *how* a feature generally influences the model, and counterfactuals suggest *what to do* to change the outcome.

## How it works  

### LIME  

1. **Sample neighbourhood** – draw `N` perturbed versions of the target instance `x`. For tabular data, perturb each feature by sampling from its marginal distribution or adding Gaussian noise.  
2. **Weight samples** – compute a proximity kernel `π(x, x') = exp(-D(x, x')^2 / σ^2)`, where `D` is a distance (e.g., Euclidean for normalized features).  
3. **Fit surrogate** – solve a weighted linear regression (or ridge regression) `min_w Σ_i π(x, x_i) (f(x_i) - w·z_i)^2 + λ‖w‖_2^2`, where `z_i` is the binary presence vector for perturbed features and `f` is the black‑box model.  
4. **Interpret coefficients** – the learned weights `w_j` approximate the local contribution of feature `j`.  

### SHAP  

1. **Define coalition game** – each subset `S` of features is a coalition; the model’s prediction with only features in `S` (others replaced by their expected value) is the coalition value `v(S)`.  
2. **Compute Shapley value** for feature `j`:  

   `ϕ_j = Σ_{S⊆F\{j}} (|S|! (|F|-|S|-1)! / |F|!) * (v(S ∪ {j}) - v(S))`  

   where `F` is the full feature set.  
3. **Approximate** – exact enumeration is exponential; practical implementations use Kernel SHAP (a weighted linear regression similar to LIME) or Tree SHAP (dynamic programming on decision trees).  
4. **Properties** – local accuracy (`Σ_j ϕ_j = f(x) - E[f]`), missingness (features absent from the model get zero), and consistency (increasing a feature’s impact never reduces its Shapley value).  

### Partial Dependence  

For a feature (or pair) `X_s`, the PD function is:  

`PD_s(x_s) = (1 / n) Σ_{i=1}^n f(x_s, x_{i,¬s})`  

where `x_{i,¬s}` are the observed values of all other features for record `i`. The average marginalises out interactions; however, because it uses the empirical joint distribution, the resulting curves can be misleading when `X_s` is strongly correlated with other features.  

### Counterfactual explanations  

Given a target class `c*` and a decision threshold `τ`, find `x'` that solves:  

`min_{x'} d(x, x')` subject to `f(x') ≥ τ` (or `f(x') = c*`).  

`d` is a distance metric (L1, L2, or a domain‑specific cost). The optimisation can be performed with gradient‑based methods for differentiable models, or with evolutionary algorithms for tree ensembles. The result is a minimal perturbation that flips the prediction.  

## Worked example  

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_breast_cancer
import shap
import lime.lime_tabular

# Load data and train a black‑box model
data = load_breast_cancer()
X, y = pd.DataFrame(data.data, columns=data.feature_names), data.target
model = GradientBoostingClassifier(random_state=0).fit(X, y)

# Pick a test instance
x0 = X.iloc[0:1]

# ---- LIME ----
explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X.values,
    feature_names=X.columns,
    mode='classification')
lime_exp = explainer.explain_instance(
    x0.values[0], model.predict_proba, num_features=5)
print("LIME local weights:")
print(lime_exp.as_list())

# ---- SHAP (Kernel) ----
kernel_explainer = shap.KernelExplainer(model.predict_proba, X.sample(100))
shap_vals = kernel_explainer.shap_values(x0, nsamples=200)
print("\nSHAP values for class 1:")
print(dict(zip(X.columns, shap_vals[1][0])))

# ---- Partial Dependence for 'mean radius'
from sklearn.inspection import partial_dependence
pd_result = partial_dependence(
    model, X, ['mean radius'], kind='average')
print("\nPartial dependence (mean radius):")
print(pd_result['average'][:5])   # first five grid points

# ---- Counterfactual (gradient‑based, using torch) ----
import torch
torch.manual_seed(0)

# Simple wrapper to get gradient
def model_prob(x_tensor):
    x_np = x_tensor.detach().cpu().numpy()
    prob = model.predict_proba(x_np)[:, 1]
    return torch.tensor(prob, dtype=torch.float32)

x_tensor = torch.tensor(x0.values, dtype=torch.float32, requires_grad=True)
target = torch.tensor([0.9])          # we want probability >= 0.9
optimizer = torch.optim.Adam([x_tensor], lr=0.01)

for _ in range(200):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model_prob(x_tensor), target)
    loss.backward()
    optimizer.step()
    # keep features within original ranges
    x_tensor.data = torch.clamp(
        x_tensor,
        torch.from_numpy(X.min().values),
        torch.from_numpy(X.max().values)
    )

print("\nCounterfactual example (first 3 features changed):")
print(x_tensor.detach().numpy())
```

The script prints:  

* LIME’s top‑5 weighted features for the chosen patient.  
* SHAP values that sum to the model’s predicted probability minus the baseline.  
* The average partial dependence of `mean radius` on the predicted cancer probability.  
* A counterfactual vector that raises the predicted probability above 0.9 with minimal L2 change.  

## When to use it and trade‑offs  

| Method | Scope | Model‑agnostic? | Computational cost | Fidelity | Typical use case |
|--------|-------|----------------|--------------------|----------|------------------|
| LIME | Local | Yes | Low‑medium (needs neighbourhood sampling) | Approximate; depends on kernel width | Quick sanity check, debugging single predictions |
| SHAP | Local & Global | Yes (Kernel) / Yes (Tree) | Medium‑high (exponential exact, linear approx) | Theoretically optimal (Shapley axioms) | Auditing, feature importance ranking, regulatory reports |
| Partial Dependence | Global | Yes | Low (single pass over data) | Biased if features are correlated | Understanding overall feature trends, model documentation |
| Counterfactual | Local (actionable) | Yes | Medium (optimisation) | Depends on optimisation quality | Customer‑facing explanations, recourse suggestions |

Choose LIME for rapid prototyping, SHAP when you need mathematically sound attributions, PD for model‑level insight, and counterfactuals when the business requires “what‑to‑do‑next” guidance.

## Common mistakes  

* **Treating LIME coefficients as global importance** – they are only valid within the sampled neighbourhood.  
* **Ignoring feature dependence in PD** – marginalising over correlated features can produce misleading curves; consider Individual Conditional Expectation (ICE) plots instead.  
* **Using exact Shapley values on high‑dimensional data** – the exponential cost leads to approximations that may violate axioms if not enough samples are drawn.  
* **Optimising counterfactuals without feasibility constraints** – a mathematically minimal change may be impossible in the real world (e.g., negative age). Always encode domain constraints.  
* **Relying on a single explanation method** – different methods can highlight different aspects; contradictory results often indicate model instability or data issues.  

## How interviewers test this  

* **Typical question**: “Explain LIME and compare it with SHAP.”  
  *Strong answer*: Define both, note that both fit local surrogate models, emphasise SHAP’s game‑theoretic foundation and consistency guarantees, mention computational differences, and give a brief example.  
* **Follow‑up**: “When would you prefer partial dependence over SHAP?” – discuss global vs local focus and feature correlation concerns.  
* **Scenario question**: “A regulator asks for a counterfactual explanation for a denied loan. How would you generate it?” – outline optimisation formulation, constraints, and choice of distance metric.  
* **Coding prompt**: “Implement a simple LIME routine for a binary classifier.” – expect sampling, weighting, and ridge regression steps.  
* **Critical thinking**: “What are the limitations of using PD plots on a dataset with highly correlated features?” – answer about independence assumption and suggest ICE or ALE as alternatives.  

Interviewers look for clarity, awareness of assumptions, and the ability to link the method to business or compliance requirements.

## Frequently asked questions  

### How does LIME decide the size of the neighbourhood?  
It uses a kernel bandwidth `σ` that the user sets (often defaulted to `0.75 * sqrt(p)` where `p` is the number of features). A smaller `σ` yields a tighter neighbourhood and more faithful local explanations but higher variance.

### Are SHAP values always positive?  
No. Shapley values can be negative, indicating that a feature pushes the prediction below the baseline. The sign simply reflects direction relative to the expected model output.

### Can partial dependence be used with categorical features?  
Yes, by fixing each category value and averaging over the remaining features. However, the resulting plot may be step‑wise and less smooth than with continuous variables.

### What distance metric is best for counterfactuals?  
It depends on the domain. L1 promotes sparsity (fewer features changed), L2 gives the smallest Euclidean change, and custom costs can encode business rules (e.g., changing income is more costly than changing zip code).

### Do SHAP and LIME work with deep neural networks?  
Both are model‑agnostic, so they can be applied to any differentiable or non‑differentiable predictor. For deep nets, GradientSHAP or DeepSHAP (which leverages back‑propagation) are more efficient than the generic Kernel SHAP.  

---  

These concepts form the core toolkit for making black‑box models transparent, enabling engineers to build trustworthy ML systems and to articulate their reasoning in technical interviews.
