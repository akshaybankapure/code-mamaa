---
title: Explainability techniques for black‑box models
description: Learn key interview questions on SHAP, LIME, partial dependence plots and model‑agnostic vs model‑specific explainability, with answers and red‑flags.
track: ml-fundamentals
updated: 2026-12-24
review: flagged
---
Explainability techniques for black‑box models are frequently probed for ML engineer, data‑science lead and AI‑product roles. Expect questions ranging from basic concepts to designing an explainability pipeline for production. Use this page to rehearse answers, spot common pitfalls, and plan follow‑up study.

## What interviewers are looking for
- Clear distinction between model‑agnostic and model‑specific methods.  
- Understanding of how SHAP and LIME approximate local contributions and their assumptions.  
- Ability to interpret partial dependence plots (PDP) and identify when they are misleading.  
- Awareness of trade‑offs: fidelity vs. computational cost, global vs. local insight.  
- Experience integrating explainability into monitoring, debugging, and regulatory compliance.

## Interview questions and answers

### 1. What is the difference between model‑agnostic and model‑specific explainability methods?
**Answer:** Model‑agnostic techniques treat the trained predictor as a black box; they only require input‑output pairs and can be applied to any algorithm (e.g., LIME, SHAP kernel, PDP). Model‑specific methods exploit internal structure—such as tree‑based SHAP values, feature importances from linear models, or attention weights in transformers—to compute explanations more efficiently and often with exact rather than approximated values. The choice hinges on deployment constraints and the need for fidelity.  
**Follow-up:** When would you prefer a model‑specific method over a model‑agnostic one?

### 2. Explain how LIME approximates a model’s behaviour locally.
**Answer:** LIME samples perturbed instances around a target point, obtains the black‑box predictions, and fits a simple interpretable model (typically linear regression with L1 regularisation) weighted by proximity to the original instance. The coefficients of this surrogate model serve as local feature contributions. Because the surrogate is trained on a synthetic neighbourhood, the explanation is only valid near the instance and can vary with the sampling seed.  
**Follow-up:** How would you assess the stability of LIME explanations?

### 3. Describe the core idea behind SHAP values and why they satisfy desirable properties.
**Answer:** SHAP (SHapley Additive exPlanations) attributes a contribution to each feature based on the Shapley value from cooperative game theory. It averages marginal contributions over all possible feature orderings, guaranteeing efficiency (sum equals model output), symmetry (identical features receive equal credit), and null player (irrelevant features get zero). For tree‑based models, the TreeSHAP algorithm computes exact values in polynomial time, while the kernel version approximates them for any model.  
**Follow-up:** What is the computational complexity of exact Shapley values for a model with *p* features?

### 4. When might a partial dependence plot be misleading, and how can you mitigate it?
**Answer:** PDPs average predictions over the marginal distribution of other features, assuming independence. If features are correlated, the plot can show unrealistic feature combinations, leading to biased effect estimates. Mitigation strategies include using accumulated local effects (ALE) plots, which condition on the joint distribution, or restricting the plot to a subset of the data where the correlated features are held constant.  
**Follow-up:** Compare ALE and PDP in terms of interpretability and computational cost.

### 5. How would you explain a model’s prediction to a non‑technical stakeholder using SHAP?
**Answer:** I would generate a force plot for the specific instance, showing the base value (average model output) and stacking positive and negative feature contributions that push the prediction higher or lower. I’d translate each contribution into plain language, e.g., “The high income increased the churn probability by 8 %”. Emphasise that the explanation reflects the model’s learned patterns, not causal relationships, and that the sum of contributions equals the predicted probability.  
**Follow-up:** How would you handle a stakeholder’s request for causal interpretation?

### 6. Design a monitoring system that detects drift in model explanations.
**Answer:** Deploy a nightly batch that recomputes SHAP values for a random sample of recent predictions. Track summary statistics (mean absolute SHAP per feature, distribution of top‑k contributing features) and compare them to a baseline using Kolmogorov‑Smirnov tests. Alert when the divergence exceeds a pre‑defined threshold, indicating potential data or concept drift. Pair this with traditional performance metrics and a dashboard linking explanation drift to feature distribution changes.  
**Follow-up:** Which drift detection method would you choose for high‑dimensional SHAP vectors and why?

### 7. In a credit‑scoring model, regulators require “global” interpretability. Which technique would you propose and why?
**Answer:** I would use model‑specific feature importances for the underlying tree ensemble (e.g., gain or permutation importance) combined with global SHAP summary plots. TreeSHAP provides exact additive contributions for every feature across the dataset, allowing regulators to see which variables drive risk overall. The summary plot visualises both magnitude and direction, satisfying the need for a transparent, audit‑ready explanation.  
**Follow-up:** How does permutation importance differ from SHAP importance, and what are its limitations?

### 8. Explain how you would debug a model that gives inconsistent LIME explanations across runs.
**Answer:** First, set a fixed random seed for the neighbourhood sampling to isolate stochasticity. Verify that the perturbation kernel respects the data distribution; inappropriate sampling can create out‑of‑distribution points, causing variance. Check the locality kernel bandwidth—too wide dilutes the local signal. If instability persists, consider switching to SHAP kernel or ALE, which have lower variance for the same model.  
**Follow-up:** What role does the choice of distance metric play in LIME’s weighting scheme?

### 9. Compare the computational trade‑offs of SHAP kernel vs. TreeSHAP.
**Answer:** SHAP kernel approximates Shapley values by sampling coalitions and solving a weighted linear regression; its runtime scales roughly O(M · p) where M is the number of samples, making it costly for large *p*. TreeSHAP exploits the tree structure to compute exact values in O(T · p) where T is the number of leaves, often orders of magnitude faster for gradient‑boosted trees. However, TreeSHAP is unavailable for non‑tree models, where kernel SHAP is the only generic option.  
**Follow-up:** How would you choose M (the number of samples) for kernel SHAP in practice?

### 10. You have a deep neural network for image classification. Which explainability method would you use and what are its limitations?
**Answer:** Gradient‑based saliency maps (e.g., Integrated Gradients) are model‑specific and provide pixel‑level attribution by accumulating gradients along a baseline path. They are fast and work with any differentiable network. Limitations include sensitivity to noise, lack of robustness to small input perturbations, and difficulty interpreting diffuse attributions for complex scenes. For higher‑level reasoning, one might complement with model‑agnostic methods like LIME on super‑pixel segments, acknowledging the increased computational cost.  
**Follow-up:** How does Integrated Gradients address the “gradient saturation” problem?

### 11. How would you incorporate explainability into a CI/CD pipeline for an ML model?
**Answer:** Add a stage that, after model training, computes a fixed set of explanation artifacts: global SHAP summary, PDPs for top features, and a sample of local LIME explanations. Store these artifacts as versioned artifacts alongside the model binary. Run regression tests that compare key metrics (e.g., mean absolute SHAP per feature) against thresholds derived from the previous version; fail the pipeline if explanations drift beyond tolerance. This ensures that model updates do not unintentionally alter decision logic.  
**Follow-up:** What challenges arise when the underlying data schema changes?

### 12. Discuss the ethical considerations of using post‑hoc explanations for high‑stakes decisions.
**Answer:** Post‑hoc methods approximate the model’s reasoning and can be misleading if presented as truth, potentially giving a false sense of fairness. They may hide biases encoded in the data, especially when explanations are averaged (PDP) or based on surrogate models (LIME). Ethical practice requires communicating the limitations, validating explanations against domain knowledge, and, where possible, preferring intrinsically interpretable models for high‑stakes contexts. Documentation and stakeholder education are essential.  
**Follow-up:** How would you audit explanations for hidden bias?

### 13. Provide a Python snippet that generates a SHAP summary plot for a trained XGBoost model.
```python
import shap, xgboost as xgb, pandas as pd

# X_train: DataFrame of features, y_train: target
dtrain = xgb.DMatrix(X_train, label=y_train)
model = xgb.train({"objective": "binary:logistic"}, dtrain, num_boost_round=100)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)

shap.summary_plot(shap_values, X_train, plot_type="dot")
```
**Follow-up:** How would you modify the code to compute SHAP values for a validation set without retraining?

### 14. What is an accumulated local effects (ALE) plot and when is it preferable to a PDP?
**Answer:** ALE plots estimate the average marginal effect of a feature by integrating local differences over the feature’s distribution, conditioning on the joint distribution of other features. They avoid the independence assumption of PDPs and are computationally cheaper than full ICE curves. ALE is preferable when features are correlated or when the model exhibits strong interactions that make PDP averages unrepresentative.  
**Follow-up:** How do you interpret the sign of an ALE curve?

### 15. Design an experiment to compare the fidelity of LIME vs. SHAP explanations for a given model.
**Answer:** Sample a held‑out set of instances. For each instance, compute LIME and SHAP local attributions. Reconstruct the model output by summing the base value and the attributions; calculate the absolute reconstruction error for each method. Aggregate errors (e.g., mean absolute error) across instances. Additionally, measure runtime and variance across multiple LIME runs. The method with lower reconstruction error and acceptable runtime demonstrates higher fidelity.  
**Follow-up:** How would you account for randomness in LIME when reporting results?

## Red flags in answers
- Claiming LIME or SHAP provide *causal* explanations without qualification.  
- Stating that PDPs always show the true effect of a feature, ignoring feature dependence.  
- Confusing global feature importance with local attribution and mixing the two concepts.  
- Mentioning only one explainability method and dismissing others as “not useful”.  
- Providing vague statements like “explainability is just visualisation” without discussing fidelity, assumptions, or regulatory relevance.
