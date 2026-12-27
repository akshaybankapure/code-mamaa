---
title: Robustness to Distribution Shift
description: Learn how senior ML engineers detect, mitigate, and evaluate covariate shift and concept drift, with interview‑ready questions and red‑flag cues.
track: ml-system-design
updated: 2026-12-27
review: passed
---
Models in production often encounter data that differs from the training distribution. Interviewers probe candidates on covariate shift, concept drift, and related robustness techniques when hiring for ML system design, data‑science leadership, or LLM‑engineering roles. The depth ranges from basic definitions for junior engineers to end‑to‑end design and monitoring strategies for senior staff. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.  

## What interviewers are looking for  

- Clear distinction between covariate shift (input distribution changes) and concept drift (target distribution changes).  
- Ability to articulate statistical tests and monitoring metrics that surface distribution shift.  
- Practical experience with mitigation tactics: re‑weighting, domain adaptation, online learning, and uncertainty‑aware models.  
- Knowledge of evaluation protocols that simulate shift (e.g., temporal hold‑outs, stress‑test suites).  
- Understanding of system‑level implications: data versioning, model‑serving pipelines, and alerting.  

## Interview questions and answers  

### 1. What is covariate shift and how does it differ from concept drift?  
**Answer:** Covariate shift occurs when the marginal distribution of inputs, `p(x)`, changes while the conditional distribution `p(y|x)` remains stable. In contrast, concept drift means that `p(y|x)` itself evolves, often because the underlying relationship between features and labels has changed. Detecting covariate shift can rely on input‑space statistics; concept drift requires monitoring label‑space performance or calibrated probabilities.  
**Follow‑up:** How would you test whether a real‑world change is covariate shift or concept drift?  

### 2. Which statistical test would you use to detect a shift in a high‑dimensional feature space?  
**Answer:** A common choice is the Maximum Mean Discrepancy (MMD) test, which compares two samples by embedding them in a reproducing kernel Hilbert space and measuring the distance between their means. It scales to high dimensions because the kernel implicitly captures complex interactions. Alternatives include the Kolmogorov–Smirnov test on projected dimensions or the Wasserstein distance for distributional similarity.  
**Follow‑up:** What are the computational trade‑offs of MMD versus a simple univariate KS test?  

### 3. Explain how importance weighting can correct for covariate shift.  
**Answer:** Importance weighting re‑weights training examples by the ratio `w(x) = p_target(x) / p_source(x)`. When the model minimizes the weighted empirical risk, the expectation under the source distribution approximates the target risk, assuming `p(y|x)` is unchanged. In practice, `w(x)` is estimated with density‑ratio methods such as Kernel Mean Matching or a probabilistic classifier trained to distinguish source from target samples.  
**Follow‑up:** What risks arise if the estimated weights have high variance?  

### 4. Describe a practical pipeline to monitor for concept drift in a production classification service.  
**Answer:** Deploy a monitoring service that logs incoming features, predictions, and true labels (when available). Compute a rolling window of calibration error (e.g., Expected Calibration Error) and a drift metric such as Population Stability Index on key features. Trigger alerts when calibration degrades beyond a threshold or when the PSI exceeds a preset value. Combine this with automated retraining jobs that pull the latest labeled data from the feature store.  
**Follow‑up:** How would you handle delayed label availability in this pipeline?  

### 5. How does a Bayesian Neural Network help with detecting distribution shift?  
**Answer:** Bayesian Neural Networks (BNNs) produce a posterior distribution over weights, yielding predictive uncertainty that decomposes into epistemic (model) and aleatoric (data) components. Under covariate shift, epistemic uncertainty typically rises because the model sees inputs far from the training manifold. Monitoring the average predictive variance can therefore flag out‑of‑distribution samples. See [Bayesian Neural Networks for Uncertainty Estimation](/library/concepts/bayesian-neural-networks-uncertainty-estimation/).  
**Follow‑up:** What are the scalability challenges of BNNs in large‑scale systems?  

### 6. What is domain adaptation and when would you prefer it over simple re‑training?  
**Answer:** Domain adaptation aims to align source and target feature distributions without requiring many labeled target examples. Techniques include adversarial feature alignment, discrepancy minimisation (e.g., CORAL), or moment matching. It is preferable when labeling cost is high, the target domain is continuously evolving, or when you need to preserve source‑domain performance while adapting. Simple re‑training may be wasteful if only a small shift has occurred.  
**Follow‑up:** Can you give an example where adversarial domain adaptation fails?  

### 7. Provide a Python snippet that computes the Population Stability Index (PSI) for a single numeric feature.  
**Answer:**  
```python
import numpy as np

def psi(source, target, bins=10):
    # Compute raw counts for each bin
    src_counts, edges = np.histogram(source, bins=bins, density=False)
    tgt_counts, _ = np.histogram(target, bins=edges, density=False)

    # Convert counts to probabilities (proportions)
    src_prob = src_counts / src_counts.sum()
    tgt_prob = tgt_counts / tgt_counts.sum()

    # Avoid division by zero / log of zero
    src_prob = np.where(src_prob == 0, 1e-6, src_prob)
    tgt_prob = np.where(tgt_prob == 0, 1e-6, tgt_prob)

    # PSI formula
    return np.sum((src_prob - tgt_prob) * np.log(src_prob / tgt_prob))

# example usage
psi_val = psi(train_feature, prod_feature)
print(f"PSI = {psi_val:.3f}")
```  
A PSI below 0.1 indicates negligible shift; 0.1–0.25 suggests moderate shift; above 0.25 warrants investigation.  
**Follow‑up:** How would you extend this to multivariate PSI?  

### 8. How can online learning mitigate concept drift, and what are its limitations?  
**Answer:** Online learning updates model parameters incrementally as each new labeled example arrives, allowing the model to track gradual changes in `p(y|x)`. Algorithms such as stochastic gradient descent with a decaying learning rate or adaptive methods (e.g., Adam) can quickly incorporate recent trends. Limitations include susceptibility to noisy labels, catastrophic forgetting of earlier concepts, and the need for a reliable stream of labeled data. Strategies like replay buffers or elastic weight consolidation can alleviate forgetting.  
**Follow‑up:** Compare this approach to periodic batch retraining in terms of latency and resource usage.  

### 9. What role does model calibration play in detecting distribution shift?  
**Answer:** Calibration measures how well predicted probabilities reflect true frequencies. Under covariate shift, a well‑calibrated model on the training distribution often becomes miscalibrated on the target distribution, leading to over‑confident errors. Monitoring calibration metrics such as Expected Calibration Error (ECE) or Brier score over time can therefore serve as an indirect drift detector. Re‑calibrating with temperature scaling on recent data can restore reliability without full retraining.  
**Follow‑up:** How would you perform temperature scaling in a live service without disrupting inference latency?  

### 10. Design a robust A/B test to evaluate a drift‑mitigation strategy for a recommendation model.  
**Answer:** Randomly split traffic into control (current model) and treatment (model with mitigation, e.g., importance weighting). Ensure the split is stratified by key user segments to avoid confounding. Run the experiment for a period that captures the expected drift cycle (e.g., two weeks for weekly seasonality). Track primary business metrics (CTR, conversion) and secondary robustness metrics (ECE, PSI). Use a sequential testing framework to stop early if the treatment degrades performance. Document the data version and feature store snapshot used for each arm.  
**Follow‑up:** How would you handle the case where the treatment arm introduces higher latency?  

### 11. Explain how feature stores can help manage distribution shift.  
**Answer:** A feature store provides versioned, immutable feature snapshots tied to a timestamp. By storing both raw and engineered features for each training batch, you can reproduce the exact input distribution used to train a model and compare it to the live feature distribution. This enables precise drift diagnostics, reproducible back‑testing, and safe rollbacks. Integration with monitoring pipelines also allows automatic alerts when the live feature version diverges from the latest training version. See [Feature Store Design and Usage](/library/interview-questions/feature-store-design-and-usage/).  
**Follow‑up:** What challenges arise when feature schemas evolve over time?  

### 12. When would you choose a domain‑generalisation approach over explicit drift detection?  
**Answer:** Domain generalisation builds models that are invariant to a range of possible shifts by training on multiple source domains or using regularisers that penalise domain‑specific features. It is suitable when shifts are frequent, unpredictable, or when label feedback is scarce, making detection and reaction too slow. Examples include robust language models that encounter new slang or vision systems facing varying lighting conditions. However, it may sacrifice peak performance on any single domain.  
**Follow‑up:** Can you name a regularisation technique that encourages domain‑invariant representations?  

## Red flags in answers  

- Claiming that “more data always solves drift” without discussing label latency or distribution mismatch.  
- Confusing covariate shift with label shift or ignoring the conditional `p(y|x)` change.  
- Recommending only offline retraining and ignoring real‑time monitoring or alerting.  
- Mentioning complex methods (e.g., adversarial domain adaptation) without acknowledging training instability or hyper‑parameter sensitivity.  
- Stating that a single metric (e.g., accuracy drop) is sufficient to detect drift, neglecting calibration, uncertainty, or feature‑level statistics.  
- Overlooking system‑level concerns such as data version control, feature store integration, or serving latency impact.
