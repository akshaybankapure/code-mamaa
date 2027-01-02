---
title: Multiple Hypothesis Testing Corrections
description: Learn interview‑ready concepts, questions and red‑flags for Bonferroni, Holm‑Bonferroni, Benjamini‑Hochberg and other multiple‑testing corrections.
track: stats-experimentation
updated: 2026-12-29
review: passed
---
Multiple hypothesis testing is a staple for senior data scientists, ML engineers and experiment leads. Interviews may probe basic definitions, practical implementation in A/B tests, or design of large‑scale pipelines that control family‑wise error rate (FWER) or false discovery rate (FDR). Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.

## What interviewers are looking for
- Clear definition of FWER vs. FDR and when each is appropriate.  
- Ability to derive and apply Bonferroni, Holm‑Bonferroni, and Benjamini‑Hochberg formulas.  
- Understanding of assumptions (independence, positive dependence) and their impact.  
- Practical experience integrating corrections into A/B testing or model‑selection workflows.  
- Awareness of alternative methods (e.g., Storey q‑value, permutation‑based adjustments) and when to choose them.  

## Interview questions and answers

### 1. What is the family‑wise error rate and how does it differ from the false discovery rate?
**Answer:** FWER is the probability of making *any* Type I error among a set of hypotheses, i.e. `P(V ≥ 1)`. FDR is the expected proportion of false rejections among all rejections, `E[V / R]` with `V` false positives and `R` total rejections. FWER is stricter; controlling it guarantees that the chance of at least one false claim stays below α, while FDR allows some false positives in exchange for higher power, which is useful when testing thousands of features.  
**Follow-up:** When would you prefer controlling FDR over FWER in an online experiment platform?

### 2. State the Bonferroni correction and explain its conservatism.
**Answer:** For *m* hypotheses, reject hypothesis *i* if its p‑value `p_i ≤ α / m`. The correction guarantees `FWER ≤ α` by applying a union bound. It is conservative because the bound can be far from the true joint probability, especially when tests are positively correlated; power drops sharply as *m* grows.  
**Follow-up:** How does the Šidák correction modify this bound under independence?

### 3. Describe the Holm–Bonferroni step‑down procedure and why it is uniformly more powerful than Bonferroni.
**Answer:** Sort p‑values `p_(1) ≤ … ≤ p_(m)`. Find the smallest *k* such that `p_(k) > α / (m‑k+1)`. Reject all hypotheses with indices `< k`. Each step uses a less stringent threshold because the denominator shrinks as we move down the list, preserving FWER ≤ α while rejecting more hypotheses on average.  
**Follow-up:** What changes, if any, are needed when the tests are dependent?

### 4. Explain the Benjamini–Hochberg (BH) procedure for controlling FDR.
**Answer:** Order p‑values `p_(1) ≤ … ≤ p_(m)`. Find the largest *k* with `p_(k) ≤ (k/m)·α`. Reject all hypotheses `i ≤ k`. The threshold scales with rank, allowing more rejections as we move to larger *k*. Under independence (or positive regression dependence), BH guarantees `FDR ≤ α`.  
**Follow-up:** How would you adapt BH for arbitrary dependence?

### 5. How does the Storey q‑value approach differ from the classic BH method?
**Answer:** Storey estimates the proportion π₀ of true nulls and replaces the BH denominator *m* with `π₀·m`, yielding a less conservative threshold: `p_(k) ≤ (k/(π₀·m))·α`. π₀ is typically estimated from the tail of the p‑value distribution. This can increase power while still controlling the FDR in expectation.  
**Follow-up:** What are the risks of mis‑estimating π₀?

### 6. In an A/B test with 20 variants, you observe several nominally significant metrics. How would you apply a correction, and what practical steps would you take to communicate the results?
**Answer:** Use Holm–Bonferroni to retain FWER control while preserving power across the 20 tests. Compute adjusted thresholds, flag variants that survive, and report both raw and adjusted p‑values. Communicate that the correction guards against false claims due to multiple looks, and provide confidence intervals for effect sizes (see [effect size metrics for classification](/library/concepts/effect-size-metrics-classification/)).  
**Follow-up:** If the metrics are correlated, would you choose a different method?

### 7. Write a short Python function that implements the BH procedure and returns a boolean mask of rejected hypotheses.
**Answer:**
```python
import numpy as np

def benjamini_hochberg(pvals, alpha=0.05):
    p = np.asarray(pvals)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    below = sorted_p <= thresholds
    if not below.any():
        return np.zeros(m, dtype=bool)
    k = np.max(np.where(below))
    reject = np.zeros(m, dtype=bool)
    reject[order[:k + 1]] = True
    return reject
```
The function respects the monotonicity of the BH rule and works for any α.  
**Follow-up:** How would you modify it to use the Storey π₀ estimate?

### 8. A data scientist claims that applying Bonferroni to 10,000 gene‑expression tests is “too strict” and suggests using BH instead. What arguments would you make to evaluate this claim?
**Answer:** With 10,000 tests, Bonferroni’s α/10,000 threshold makes detection of modest effects unlikely, so power is severely reduced. BH controls the expected proportion of false discoveries, which is more appropriate when the goal is to generate a list of candidate genes for follow‑up. However, if any false positive could be costly (e.g., clinical decision), FWER control may still be required. The decision hinges on the downstream cost of false discoveries versus missed true effects.  
**Follow-up:** How would you assess the dependence structure among the gene tests before choosing a method?

### 9. Describe a permutation‑based method to obtain adjusted p‑values for multiple comparisons.
**Answer:** Compute the test statistic for each hypothesis on the observed data, then repeatedly permute the labels (or residuals) to generate the null distribution of the *maximum* statistic across all hypotheses. For each observed statistic, the adjusted p‑value is the proportion of permutations where the max statistic exceeds it. This controls the FWER under arbitrary dependence because it uses the joint null distribution.  
**Follow-up:** What are the computational trade‑offs compared with analytic corrections?

### 10. In a model‑selection pipeline you evaluate 30 hyperparameter configurations on the same validation set. How would you control for multiple testing, and why might standard corrections be insufficient?
**Answer:** Treat each configuration as a hypothesis test of “performance > baseline”. Apply Holm–Bonferroni to retain FWER control. However, because the configurations are not independent (they share training data and often similar hyperparameters), the correction can be overly conservative. A better approach is to use nested cross‑validation and report confidence intervals, or apply a permutation‑based max‑t method (see [multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/)).  
**Follow-up:** How does the “winner’s curse” relate to this scenario?

### 11. Explain the concept of “q‑value” and how it can be used to rank discoveries.
**Answer:** The q‑value of a test is the minimum FDR at which that test would be called significant. It is computed by estimating the FDR for each p‑value threshold and then taking the monotone decreasing envelope. Ranking by q‑value provides a principled order of confidence: lower q‑values imply stronger evidence while controlling the expected proportion of false discoveries among all reported findings.  
**Follow-up:** How would you report q‑values in a regulatory setting where FWER is mandated?

### 12. A senior engineer proposes using a hierarchical Bayesian model to share information across tests instead of applying a frequentist correction. What are the advantages and potential drawbacks?
**Answer:** Hierarchical Bayes naturally shrinks effect estimates toward a common prior, reducing false positives without a hard α threshold, and yields posterior probabilities of each hypothesis being true. It handles dependence and varying power across tests. Drawbacks include model misspecification risk, computational cost, and the need for careful prior elicitation; stakeholders may also require frequentist guarantees for compliance.  
**Follow-up:** How would you validate the Bayesian model’s calibration?

### 13. Design an experiment to compare two feature‑selection methods that each produce a list of 500 variables. Which multiple‑testing correction would you apply to assess overlap significance?
**Answer:** Use a hypergeometric test for overlap, yielding a p‑value for the observed intersection. Since you might test multiple thresholds (e.g., top‑k for k=100,200,…,500), apply BH to the set of p‑values to control FDR across thresholds. Report adjusted p‑values and effect size (e.g., odds ratio). This balances Type I error control with the exploratory nature of the comparison.  
**Follow-up:** How would you account for the fact that the two lists are derived from the same data set?

## Red flags in answers
- Claiming Bonferroni “always” gives the best control without mentioning its conservatism.  
- Mixing up FWER and FDR definitions or providing the wrong formula for BH thresholds.  
- Stating that BH works under any dependence; the guarantee requires independence or positive regression dependence.  
- Ignoring the need to adjust for correlation when many tests are highly dependent.  
- Providing code that does not enforce monotonicity of the BH rejection set.  
- Suggesting permutation tests without acknowledging the heavy computational burden for large *m*.  
- Over‑relying on Bayesian methods without discussing prior sensitivity or regulatory constraints.
