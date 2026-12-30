---
title: Model Explainability with SHAP and LIME
description: Learn how SHAP and LIME generate explanations, their assumptions, interpretation tips, and interview‑ready Q&A for senior ML roles.
track: ml-coding
updated: 2026-12-30
review: flagged
---
Model‑explainability questions appear for ML engineers, data scientists, and LLM‑focused roles. Interview depth ranges from basic concepts for junior positions to detailed debugging and design discussions for senior engineers. Use this page to rehearse concise answers, anticipate follow‑ups, and spot red‑flags in your own responses.  

## What interviewers are looking for  

- Clear definition of SHAP and LIME, including the game‑theoretic and local‑linear foundations.  
- Understanding of the assumptions each method makes about feature independence and model linearity.  
- Ability to compute or approximate values manually for small examples.  
- Insight into when explanations are trustworthy and how to validate them.  
- Experience integrating SHAP/LIME into pipelines, handling high‑dimensional data, and communicating results to non‑technical stakeholders.  

## Interview questions and answers  

### 1. What is the core idea behind SHAP values and how do they relate to Shapley values from cooperative game theory?  

**Answer:** SHAP (SHapley Additive exPlanations) treats each feature as a player in a cooperative game where the model’s prediction is the payout. The Shapley value for a feature is the average marginal contribution of that feature across all possible subsets of features. Formally, for feature *i*: `phi_i = sum_{S⊆F\\{i}} (|S|! (|F|-|S|-1)! / |F|!) * (f(S∪{i}) - f(S))`, where *F* is the full feature set and *f* is the model. SHAP approximates these values efficiently (e.g., KernelSHAP, TreeSHAP) while preserving the three Shapley axioms: efficiency, symmetry, and additivity.  

**Follow-up:** How does TreeSHAP achieve linear time complexity for tree ensembles?  

### 2. Explain how LIME generates local explanations for a black‑box model.  

**Answer:** LIME (Local Interpretable Model‑agnostic Explanations) approximates the black‑box model with an interpretable surrogate (usually a weighted linear model) in the neighbourhood of a specific instance. It samples perturbed versions of the instance, obtains predictions from the original model, and weights each sample by its proximity to the original (often using an exponential kernel). The surrogate is fitted by minimizing a locally weighted loss, yielding coefficients that indicate feature importance locally. LIME assumes the model is approximately linear in the sampled neighbourhood.  

**Follow-up:** What are the implications of the choice of kernel width on explanation stability?  

### 3. Compare the assumptions each method makes about feature independence.  

**Answer:** SHAP’s KernelSHAP assumes feature independence when estimating `f(S)` by marginalising out missing features, which can bias values if features are correlated. TreeSHAP avoids this by using the tree structure to compute exact contributions without independence assumptions. LIME also assumes independence when generating perturbed samples, typically by sampling each feature independently from its marginal distribution; correlated features can lead to unrealistic samples and misleading coefficients.  

**Follow-up:** How would you modify LIME to respect known feature correlations?  

### 4. Provide a simple numeric example (three binary features) and compute the SHAP value for one feature using the definition.  

**Answer:** Consider a model `f(x) = 2*x1 + 3*x2 + x3`. For instance `x = (1,0,1)`. The feature set *F* = {1,2,3}. Compute `phi_1`. Subsets without feature 1: `{}` and `{2}`, `{3}`, `{2,3}`.  
- `f({}) = 0` (all features missing).  
- `f({1}) = 2`.  
- `f({2}) = 3*0 = 0`.  
- `f({3}) = 1`.  
- `f({1,2}) = 2 + 0 = 2`.  
- `f({1,3}) = 2 + 1 = 3`.  
- `f({2,3}) = 0 + 1 = 1`.  
- `f({1,2,3}) = 2+0+1 = 3`.  

Marginal contributions of feature 1:  
- Subset `{}`: `2-0 = 2`. Weight = `0!2! / 3! = 2/6 = 1/3`.  
- Subset `{2}`: `2-0 = 2`. Weight = `1!1! / 3! = 1/6`.  
- Subset `{3}`: `3-1 = 2`. Weight = `1!1! / 3! = 1/6`.  
- Subset `{2,3}`: `3-1 = 2`. Weight = `2!0! / 3! = 2/6 = 1/3`.  

`phi_1 = 2*(1/3 + 1/6 + 1/6 + 1/3) = 2*1 = 2`. The SHAP value equals the model coefficient because the model is linear and additive.  

**Follow-up:** How would the calculation change if features were not independent?  

### 5. When might SHAP explanations be misleading, and how can you detect or mitigate this?  

**Answer:** SHAP can be misleading when the model relies on feature interactions that are not captured by additive explanations, or when the independence assumption is violated for KernelSHAP. High‑dimensional sparse data can also produce noisy attributions. Detection strategies include: comparing SHAP with alternative methods (e.g., LIME), checking consistency across multiple runs, and visualising interaction values (`shap.InteractionValues`). Mitigation involves using model‑specific exact methods (TreeSHAP for trees, DeepSHAP for neural nets) and conditioning on correlated features via conditional expectation or using `shap.sample` with a realistic data distribution.  

**Follow-up:** What is the role of SHAP interaction values in addressing feature interaction concerns?  

### 6. Describe a workflow to integrate SHAP explanations into a production monitoring pipeline.  

**Answer:** A typical pipeline:  
1. **Batch compute** SHAP values for a daily sample of predictions using the same version of the model.  
2. **Aggregate** per‑feature importance (mean absolute SHAP) and store in a time‑series database.  
3. **Monitor** drift by comparing current importance distribution to a baseline (e.g., via KS test).  
4. **Alert** if significant shifts occur, indicating possible data drift or model degradation.  
5. **Dashboard** visualises per‑instance waterfall plots for high‑risk cases.  
Using the [model drift detection techniques for production](/library/concepts/model-drift-detection-production/) page helps define statistical thresholds.  

**Follow-up:** How would you handle the computational cost of SHAP in real‑time inference?  

### 7. How does LIME handle categorical variables, and what pitfalls should you watch for?  

**Answer:** LIME encodes categorical variables using one‑hot or ordinal encoding before perturbation. During sampling, it flips each binary column independently, which can create impossible combinations (e.g., two mutually exclusive categories active simultaneously). This leads to unrealistic neighbourhood samples and biased coefficients. To avoid this, define a custom sampling function that respects the original categorical schema, or use `lime.lime_tabular.LimeTabularExplainer` with `categorical_features` parameter so it samples whole categories rather than individual dummy columns.  

**Follow-up:** Can you extend LIME to image data, and what changes are required?  

### 8. A model predicts loan default with 0.85 AUC but exhibits poor calibration. How would you use SHAP or LIME to investigate this issue?  

**Answer:** Compute SHAP values for a validation set and examine the relationship between SHAP‑based risk scores and predicted probabilities. If high‑impact features consistently push predictions toward extreme probabilities, it may indicate over‑confident regions. Plotting SHAP dependence plots alongside calibration curves can reveal whether certain feature values correlate with miscalibration. LIME can be applied to miscalibrated instances to see which local features drive over‑confident predictions. After diagnosing, apply calibration methods such as isotonic regression ([Model Calibration Techniques for Probabilistic Classifiers](/library/interview-questions/model-calibration-techniques/)).  

**Follow-up:** How would you evaluate whether calibration improves downstream business metrics?  

### 9. Explain how you would validate that a SHAP explanation is faithful for a deep neural network.  

**Answer:** For a DNN, use DeepSHAP (a combination of DeepLIFT and Shapley values) to obtain attributions. Validate fidelity by:  
1. **Feature removal test:** Zero out top‑k important features (according to SHAP) and measure the drop in prediction; a larger drop suggests higher fidelity.  
2. **Randomisation test:** Randomly permute model weights and recompute SHAP; attributions should degrade toward uniformity.  
3. **Consistency check:** Compare with gradient‑based methods (Integrated Gradients) and ensure similar ranking for key features.  
4. **Human sanity check:** Verify that attributions align with domain knowledge.  

**Follow-up:** What are the limitations of the feature removal test in high‑dimensional spaces?  

### 10. Design a system that provides on‑demand LIME explanations for a real‑time recommendation API. Outline components and latency considerations.  

**Answer:** Architecture:  
- **API layer** receives a request, forwards the instance to the model server for prediction.  
- **Explanation service** runs asynchronously: it spawns a lightweight LIME worker that samples `n` perturbed instances (e.g., `n=500`), queries the model server for predictions, fits a weighted linear model, and returns coefficients.  
- **Cache** stores recent explanations keyed by user‑item pair to avoid recomputation.  
- **Latency budget:** LIME is computationally heavy; to stay under 200 ms, limit `n`, use parallel prediction calls, and pre‑compute explanations for high‑traffic items. Optionally, use a surrogate model (e.g., a shallow tree) trained to mimic LIME outputs for ultra‑fast responses.  

**Follow-up:** How would you ensure the explanations remain consistent after model updates?  

### 11. What are the trade‑offs between using SHAP versus LIME for explaining a gradient‑boosted tree model?  

**Answer:** SHAP (TreeSHAP) provides exact, additive attributions in O(T·L) time (T trees, L leaf depth) and satisfies Shapley axioms, making it reliable for tree ensembles. LIME is model‑agnostic and can be applied without tree‑specific code, but its surrogate linear model may misrepresent non‑linear interactions and requires many model evaluations, leading to higher latency. SHAP yields global consistency across instances; LIME explanations can vary with sampling randomness. However, LIME can handle arbitrary input types (e.g., text, images) where TreeSHAP is not applicable.  

**Follow-up:** In what scenario would you prefer LIME despite the availability of TreeSHAP?  

### 12. How can you use SHAP interaction values to detect feature synergy in a model? Provide a brief example.  

**Answer:** SHAP interaction values decompose the total contribution into main effects and pairwise interaction effects: `phi_{i,j}` captures the additional contribution when both features *i* and *j* are present together beyond their individual effects. To detect synergy, compute the matrix of interaction values for a set of instances and identify pairs with consistently large positive `phi_{i,j}`. Example: In a credit‑scoring model, the interaction between `income` and `employment_length` may be high, indicating that long employment amplifies the effect of high income on creditworthiness. Visualising a heatmap of mean absolute interaction values helps surface such synergies.  

**Follow-up:** How would you incorporate interaction insights into feature engineering?  

### 13. A stakeholder asks for a single “most important feature” for each prediction. Discuss the risks of providing this answer using SHAP or LIME.  

**Answer:** Reporting only the top feature ignores the additive nature of SHAP/LIME explanations, where multiple features jointly determine the prediction. It can oversimplify and mislead stakeholders, especially when interactions are significant. Moreover, the top feature may change dramatically with small perturbations, reducing reliability. A better approach is to present a concise waterfall plot showing the top‑k contributors and their signed impacts, or to aggregate explanations across similar instances to convey a more stable importance pattern.  

**Follow-up:** How would you quantify the stability of the top‑k feature set across perturbations?  

### 14. Explain how you would debug a situation where LIME explanations are highly inconsistent between runs for the same instance.  

**Answer:** Inconsistency usually stems from stochastic sampling. Steps:  
1. **Set a fixed random seed** for the LIME explainer to ensure reproducibility.  
2. **Increase the number of samples** (`num_samples`) to reduce variance.  
3. **Inspect the kernel width**; a too‑narrow kernel creates a very local neighbourhood, amplifying sampling noise.  
4. **Check preprocessing** – if the pipeline includes randomness (e.g., dropout during inference), disable it.  
5. **Validate feature scaling** – inconsistent scaling can cause the distance metric to behave unpredictably.  

**Follow-up:** What diagnostic plot would you generate to visualise the neighbourhood density?  

### 15. Propose a method to combine SHAP and LIME explanations to improve interpretability for a multimodal model (text + image).  

**Answer:** Use modality‑specific explainers: apply LIME with super‑pixel perturbations for the image branch and SHAP (e.g., KernelSHAP) on the token embeddings for the text branch. Align the two sets of attributions by mapping them to a common relevance score (e.g., normalising absolute values to sum to 1). Fuse the scores at the decision‑level (e.g., weighted average based on each modality’s contribution to the final logit). Present a combined visual where highlighted image regions and highlighted tokens are displayed together, giving stakeholders a unified view of what drove the prediction across modalities.  

**Follow-up:** How would you evaluate whether the fused explanation improves user trust?
