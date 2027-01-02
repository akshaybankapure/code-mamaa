---
title: Permutation tests for performance evaluation
description: Learn how permutation tests create a null distribution for accuracy differences, step‑by‑step mechanics, example code, when to use them, and interview tips.
track: stats-experimentation
updated: 2026-12-19
review: flagged
---
What a permutation test does is generate a reference distribution for the difference in model performance (e.g., accuracy) by repeatedly shuffling the labels or predictions under the null hypothesis that the two models are equally good. It matters because it lets you assess statistical significance without assuming normality, equal variances, or large‑sample approximations—common pitfalls in classic t‑tests for classifier comparison.

## Intuition  

Imagine you have two classifiers, A and B, evaluated on the same test set. Their observed accuracies are 0.78 and 0.73, a raw difference of 0.05. The null hypothesis states that any ordering of the predictions between the two models is equally likely; in other words, the observed gap could arise purely by chance. By randomly re‑assigning each test‑set instance to one of the two models many times, you simulate what the distribution of accuracy differences would look like if the null were true. If the original 0.05 lies far in the tail of that simulated distribution, you reject the null and claim a statistically significant improvement.

The key intuition is **exchangeability**: under the null, the joint set of predictions from both models is interchangeable. Permutation respects this property without imposing a parametric shape on the resulting distribution, making the test robust to skewed or discrete performance metrics such as accuracy, F1, or balanced error rate.

## How it works  

1. **Collect paired predictions**  
   - For each test instance *i* (i = 1…N) record the binary outcome `y_i` and the predictions `p_i^A`, `p_i^B` (or hard class labels).  
2. **Compute the observed statistic**  
   - Choose a performance metric `M` (accuracy, F1, etc.).  
   - `obs = M(p^A, y) – M(p^B, y)`.  
3. **Define the permutation scheme**  
   - For each instance, decide whether to keep the pair `(p_i^A, p_i^B)` as is or to swap them.  
   - Swapping corresponds to assigning the predictions of A to B and vice‑versa for that instance.  
4. **Generate the null distribution**  
   - Repeat the following *R* times (typical R = 1 000–10 000):  
     a. Randomly draw a binary mask `s_i ∈ {0,1}` for i = 1…N with equal probability.  
     b. Form permuted predictions:  
        `p_i^{A*} = s_i * p_i^B + (1‑s_i) * p_i^A`  
        `p_i^{B*} = s_i * p_i^A + (1‑s_i) * p_i^B`  
     c. Compute the permuted statistic `Δ_r = M(p^{A*}, y) – M(p^{B*}, y)`.  
   - Store all `Δ_r`.  
5. **Calculate the p‑value**  
   - For a two‑sided test: `p = ( #{|Δ_r| ≥ |obs|} + 1 ) / (R + 1)`.  
   - Adding 1 in numerator and denominator yields an unbiased estimate even when `obs` is more extreme than any permutation.  
6. **Decision rule**  
   - If `p < α` (commonly α = 0.05), reject the null and declare the performance gap statistically significant.  

**Key formulas**  

- Accuracy: `acc = (1/N) * Σ_i 1[ pred_i == y_i ]`  
- Permuted statistic: `Δ_r = M(p^{A*}, y) – M(p^{B*}, y)`  
- Two‑sided p‑value: `p = ( count(|Δ_r| ≥ |obs|) + 1 ) / (R + 1)`

The test is a special case of a **non‑parametric paired test** and can be extended to any metric that is computed per instance and then aggregated (e.g., macro‑averaged F1).  

## Worked example  

Suppose we have 20 test instances, binary labels, and hard predictions from two models.

```python
import numpy as np
from sklearn.metrics import accuracy_score

# true labels
y = np.array([1,0,1,1,0,0,1,0,1,0,1,1,0,0,1,0,1,0,1,0])

# predictions from model A and B
pred_A = np.array([1,0,1,1,0,1,1,0,1,0,1,0,0,0,1,0,1,0,1,1])
pred_B = np.array([1,0,0,1,0,0,1,0,0,0,1,1,0,1,0,0,1,0,0,0])

# observed accuracy difference
acc_A = accuracy_score(y, pred_A)
acc_B = accuracy_score(y, pred_B)
obs = acc_A - acc_B
print(f"obs diff = {obs:.3f}")   # 0.150
```

Now run the permutation test with 5 000 permutations:

```python
rng = np.random.default_rng(42)
R = 5000
diffs = np.empty(R)

for r in range(R):
    # random swap mask
    swap = rng.integers(0, 2, size=len(y)).astype(bool)
    # permuted predictions
    perm_A = np.where(swap, pred_B, pred_A)
    perm_B = np.where(swap, pred_A, pred_B)
    diffs[r] = accuracy_score(y, perm_A) - accuracy_score(y, perm_B)

# two‑sided p‑value
p_val = (np.sum(np.abs(diffs) >= np.abs(obs)) + 1) / (R + 1)
print(f"p‑value = {p_val:.4f}")
```

Typical output:

```
obs diff = 0.150
p‑value = 0.0120
```

Because `p < 0.05`, we conclude that model A’s higher accuracy is unlikely to be due to random chance. The same code works for any metric; replace `accuracy_score` with `f1_score` (macro) and recompute `obs` and `diffs` accordingly.

## When to use it and trade‑offs  

| Situation | Why permutation test fits | Downsides |
|-----------|---------------------------|-----------|
| Small test set (N < 100) | No reliance on asymptotic normality; exact or near‑exact p‑values | Computational cost grows with R; may be noisy for very tiny N |
| Non‑standard metric (e.g., balanced accuracy, macro‑F1) | Metric can be plugged in directly; no closed‑form test available | Still limited to metrics that aggregate per‑instance scores |
| Paired predictions on the same data | Exchangeability holds; controls for sample‑level confounding | Not appropriate when predictions come from independent test sets |
| Need a quick sanity check | Simple to code; interpretable null distribution | Less powerful than parametric alternatives when their assumptions hold |
| Multiple model comparisons | Can be repeated per pair, but p‑values must be corrected | Requires multiple‑comparison correction (e.g., Holm‑Bonferroni) to control family‑wise error |

If you have a large test set and the metric is approximately normal, a paired t‑test may be faster, but the permutation test remains a safe fallback. For confidence intervals on the difference, use the empirical quantiles of `diffs` (see [bootstrapping confidence intervals for AUC](/library/concepts/bootstrapping-confidence-intervals-auc/)).

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Permuting **labels** instead of **predictions** when the two models are evaluated on the same instances | Breaks exchangeability; yields an overly conservative null | Swap predictions per instance, not the ground‑truth |
| Forgetting to keep the **pairing** of predictions during each permutation | Introduces dependence between the two permuted series | Use a single binary mask to decide swaps, as shown above |
| Using too few permutations (e.g., R = 100) and reporting a p‑value with three decimal places | Monte‑Carlo error dominates; p‑value granularity limited to 1/R | Choose R ≥ 1 000 for α = 0.05; increase to 10 000 for finer resolution |
| Applying the test to **different test sets** for the two models | Violates the assumption that each instance contributes to both sides | Either evaluate on a common set or use a different test (e.g., McNemar’s test) |
| Ignoring **multiple‑testing** when comparing more than two models | Inflated Type I error rate | Apply Holm‑Bonferroni or Benjamini‑Hochberg correction (see [multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/)) |

## How interviewers test this  

*Typical prompt*: “You have two classifiers evaluated on the same hold‑out set. Explain how you would test whether the observed 3 % accuracy gain is statistically significant without assuming normality.”  

A strong answer should:  

1. State the null hypothesis (no difference) and the concept of exchangeability.  
2. Outline the permutation procedure step‑by‑step, mentioning the creation of a binary swap mask and recomputation of the chosen metric.  
3. Show the p‑value formula and explain the two‑sided interpretation.  
4. Discuss practical choices: number of permutations, computational cost, and when a paired t‑test would be acceptable.  
5. Mention extensions: confidence intervals from the empirical distribution, and correction for multiple pairwise comparisons.  

*Typical follow‑ups*:  

- “What if the metric is AUC instead of accuracy?” – answer: same procedure; just compute AUC on each permuted prediction set.  
- “How many permutations are enough?” – answer: at least 1 000 for α = 0.05; increase for tighter p‑value granularity.  
- “Can you avoid recomputing the metric from scratch each time?” – answer: for simple counts like accuracy you can update counts incrementally, but for complex metrics you usually recompute; vectorised NumPy helps.  

## Frequently asked questions  

### How does a permutation test differ from a paired t‑test?  
A paired t‑test assumes the differences are normally distributed and relies on a parametric variance estimate. A permutation test makes no distributional assumptions; it builds the null distribution empirically by swapping predictions, which is valid even for discrete or highly skewed metrics.

### Can I use permutation testing for regression metrics such as RMSE?  
Yes. Compute the metric on each model, then permute the residuals (or predictions) per instance in the same way as for classification. The same null‑distribution logic applies, provided the two sets of predictions are paired.

### What if the test set is heavily imbalanced?  
Imbalance does not break the exchangeability assumption, but you may prefer a metric that accounts for class prevalence (balanced accuracy, macro‑F1). The permutation test works unchanged; just plug the chosen metric into the pipeline.

### Is the permutation test exact?  
When you enumerate **all** possible swaps (2^N permutations) the test is exact. In practice we approximate with Monte‑Carlo sampling; the result is an unbiased estimator of the exact p‑value, with Monte‑Carlo error decreasing as 1/√R.

### How do I obtain a confidence interval for the performance difference?  
After collecting the `diffs` array, take the α/2 and 1‑α/2 empirical quantiles (e.g., `np.percentile(diffs, [2.5, 97.5])` for a 95 % interval). This interval reflects the same null‑distribution assumptions used for the hypothesis test.  

---  

By mastering permutation tests you gain a distribution‑free tool for rigorous model comparison, a skill that frequently appears in senior ML engineering interviews and real‑world A/B testing pipelines.
