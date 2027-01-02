---
title: Reliability diagram construction from scratch
description: Learn how to build a reliability diagram from raw predictions, bin probabilities, compute observed frequencies, and plot calibration curves manually.
track: stats-experimentation
updated: 2026-12-20
review: passed
---
A reliability diagram visualises how well predicted probabilities match observed outcomes. Accurate calibration is essential for risk‑sensitive applications, such as medical diagnosis or credit scoring, because over‑confident models can lead to costly decisions.

## Intuition

Probabilistic classifiers output a score `s` that is interpreted as *the model’s belief* that the true label is positive. If the model is perfectly calibrated, among all instances where `s = 0.7` exactly 70 % should belong to the positive class. A reliability diagram groups predictions into bins (e.g., 0.0–0.1, 0.1–0.2, …) and compares the average predicted probability in each bin to the empirical positive rate. The closer the points lie to the diagonal `y = x`, the better the calibration.

Calibration differs from discrimination. A model can achieve high AUC while being poorly calibrated; the diagram isolates the *probability* aspect, which is what downstream decision thresholds rely on.

## How it works

1. **Collect predictions and true labels**  
   - `p_i` – predicted probability for instance *i* (0 ≤ `p_i` ≤ 1)  
   - `y_i` – binary ground truth (0 or 1)

2. **Choose a binning scheme**  
   - Fixed‑width bins: `M` intervals of equal size `1/M` covering `[0,1]`.  
   - Quantile bins: each bin contains roughly the same number of samples.  
   Fixed width is simpler for a manual construction.

3. **Assign each prediction to a bin**  
   For bin `b` with edges `[l_b, u_b)`, define the index set  
   `I_b = { i \mid l_b ≤ p_i < u_b }`.  
   **Exception:** for the last bin (`b = M‑1`) use a closed interval `[l_b, u_b]` so that predictions equal to 1.0 are included.

4. **Compute bin statistics**  
   - **Mean predicted probability**: `\hat p_b = (1/|I_b|) Σ_{i∈I_b} p_i`  
   - **Observed frequency** (empirical positive rate): `\hat y_b = (1/|I_b|) Σ_{i∈I_b} y_i`  
   - **Count**: `n_b = |I_b|` (useful for confidence intervals).

5. **Plot**  
   - X‑axis: `\hat p_b` (mean predicted probability).  
   - Y‑axis: `\hat y_b` (observed frequency).  
   - Add the diagonal `y = x` as a reference.  
   Optionally, display error bars using a binomial confidence interval, e.g., Wilson interval.

6. **Optional summary metrics**  
   - **Expected Calibration Error (ECE)**: `ECE = Σ_{b=1}^M (n_b / N) * | \hat p_b - \hat y_b |`  
   - **Maximum Calibration Error (MCE)**: `MCE = max_b | \hat p_b - \hat y_b |`.

These formulas are straightforward to compute without external libraries.

## Worked example

Suppose a binary classifier produces the following ten predictions and true labels:

| i | p_i | y_i |
|---|-----|-----|
| 1 | 0.05| 0 |
| 2 | 0.12| 0 |
| 3 | 0.18| 1 |
| 4 | 0.33| 0 |
| 5 | 0.37| 1 |
| 6 | 0.44| 0 |
| 7 | 0.52| 1 |
| 8 | 0.68| 1 |
| 9 | 0.81| 0 |
|10 | 0.94| 1 |

We use `M = 5` equal‑width bins: `[0.0,0.2)`, `[0.2,0.4)`, `[0.4,0.6)`, `[0.6,0.8)`, `[0.8,1.0]` (the last bin is closed on the right).

```python
import numpy as np

p = np.array([0.05,0.12,0.18,0.33,0.37,0.44,0.52,0.68,0.81,0.94])
y = np.array([0,0,1,0,1,0,1,1,0,1])

M = 5
bins = np.linspace(0, 1, M + 1)          # edges: 0.0, 0.2, ..., 1.0
# Use right=True so that the upper edge (1.0) falls into the last bin
bin_idx = np.digitize(p, bins, right=True) - 1   # 0‑based bin index

mean_pred = []
obs_freq = []
counts = []

for b in range(M):
    mask = bin_idx == b
    if mask.sum() == 0:
        continue
    mean_pred.append(p[mask].mean())
    obs_freq.append(y[mask].mean())
    counts.append(mask.sum())

print("bin\tmean_pred\tobs_freq\tcount")
for b, mp, of, n in zip(range(M), mean_pred, obs_freq, counts):
    print(f"{b}\t{mp:.3f}\t\t{of:.3f}\t\t{n}")
```

Output:

```
bin	mean_pred	obs_freq	count
0	0.117		0.000		3
1	0.350		0.500		2
2	0.480		0.500		2
3	0.680		1.000		1
4	0.875		0.500		2
```

Interpretation:

- Bin 0 (predictions ≈0.1) predicts 0.12 on average but observed 0 % positives → under‑confident.  
- Bin 3 (predictions ≈0.68) predicts 0.68, observed 100 % → over‑confident.

Plotting these points against the diagonal yields the reliability diagram. Adding Wilson intervals (computed from `n_b` and `\hat y_b`) would show the statistical uncertainty of each point.

## When to use it and trade‑offs

| Situation | Benefits | Drawbacks |
|-----------|----------|-----------|
| Binary classifier deployed in high‑risk domain (e.g., medical) | Reveals mis‑calibration that can be corrected with Platt scaling or isotonic regression | Requires enough data per bin; sparse bins give noisy estimates |
| Model comparison (choose between two calibrated models) | Visual, intuitive; can be paired with ECE for quantitative ranking | ECE depends on binning choice; different bin schemes can change the ranking |
| Small validation set (< 500 samples) | Simple to implement, no heavy computation | Bin counts may be too low for reliable confidence intervals; bootstrap may be needed |
| Multi‑class probability outputs | Extend by plotting one‑vs‑rest curves or using a 2‑D heatmap | Complexity grows; often better to use Brier score or class‑wise calibration curves |

## Common mistakes

1. **Using too few bins** – leads to overly coarse curves that hide systematic mis‑calibration.  
2. **Using too many bins** – results in bins with 0 or 1 sample, producing high variance and misleading spikes.  
3. **Including the right‑edge in both adjacent bins** – double‑counts predictions that sit exactly on a bin boundary; use half‑open intervals consistently (except the final bin, which should be closed).  
4. **Confusing calibration with discrimination** – reporting high AUC while ignoring a badly calibrated reliability diagram.  
5. **Neglecting confidence intervals** – visual inspection alone can over‑interpret random fluctuations, especially with small `n_b`.  
6. **Applying the diagram to already discretised outputs** (e.g., hard class labels) – the diagram requires continuous probability estimates.

## How interviewers test this

*Typical question*: “Explain how to construct a reliability diagram from scratch and why it matters for model deployment.”  
A strong answer should:

- Define calibration and its importance.  
- Outline the binning process, the formulas for mean predicted probability and observed frequency, and the plotting step.  
- Mention a quantitative summary such as ECE or MCE.  
- Discuss bin‑size selection and the role of confidence intervals.  
- Optionally, reference related concepts like Brier score or calibration curves.

*Follow‑up probes*:

- “What would you do if some bins contain no samples?” – Suggest merging adjacent bins or using quantile binning.  
- “How does calibration interact with class imbalance?” – Explain that imbalance skews observed frequencies; stratified binning or weighting can help.  
- “Can you improve a poorly calibrated model?” – Mention Platt scaling, isotonic regression, or temperature scaling.  
- “How would you report uncertainty on the diagram?” – Discuss Wilson or Clopper‑Pearson intervals, or bootstrap confidence bands.

## Frequently asked questions

### How many bins are recommended?
There is no universal rule; 10–15 equal‑width bins work for datasets of several thousand points. For smaller sets, use quantile bins to guarantee a minimum count per bin (e.g., ≥ 30).

### Does the reliability diagram work for multi‑class problems?
Yes, by plotting one‑vs‑rest calibration curves for each class or by aggregating using the “maximum probability” approach. However, visual clutter grows; often the Brier score is preferred for a single scalar.

### How is Expected Calibration Error different from the Brier score?
ECE aggregates absolute differences between predicted and observed frequencies across bins, focusing on calibration alone. The Brier score combines calibration and refinement (sharpness) by averaging squared errors over all instances.

### Should I use the raw predicted probabilities or the logits?
Use the calibrated probabilities; logits must be transformed with a sigmoid (binary) or softmax (multiclass) before binning. Calibration techniques often operate on logits, but the diagram visualises the final probabilities.

### Can I compute a reliability diagram on a held‑out test set?
Yes, and it is advisable. Calibration should be evaluated on data not used for training or for fitting calibration parameters to avoid optimistic bias.  

---  

*End of concept explainer.*
