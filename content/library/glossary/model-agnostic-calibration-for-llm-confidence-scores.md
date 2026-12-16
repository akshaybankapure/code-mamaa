---
title: Model‑agnostic calibration for LLM confidence scores
description: Learn how temperature scaling and isotonic regression adjust LLM softmax outputs for reliable confidence, with formulas, code, and interview relevance.
track: llm-genai
updated: 2026-12-12
review: flagged
---
Model‑agnostic calibration for LLM confidence scores  
A calibration method adjusts raw probability outputs from a language model so that predicted probabilities match empirical accuracy. For large language models (LLMs), calibration is often applied to the softmax logits after decoding, using techniques such as temperature scaling or isotonic regression.  

## Explanation  
Softmax outputs \(p_i = \exp(z_i) / \sum_j \exp(z_j)\) are interpreted as probabilities but are frequently overconfident. Temperature scaling introduces a scalar \(T > 0\) and rescales logits: \(p_i^{(T)} = \exp(z_i / T) / \sum_j \exp(z_j / T)\). Optimising \(T\) on a validation set minimises cross‑entropy, producing a single‑parameter, model‑agnostic adjustment.  

Isotonic regression is a non‑parametric, monotonic mapping \(f\) that reorders predicted probabilities to match observed frequencies. Given pairs \((p_i, y_i)\) where \(y_i\) is 0/1, the algorithm finds \(f\) that minimises \(\sum_i (f(p_i) - y_i)^2\) subject to \(f\) being non‑decreasing. It can correct non‑linear miscalibration but requires more data and can overfit if the validation set is small.  

Both methods preserve the ranking of tokens, so top‑k selection remains unchanged, but they adjust the confidence values used for downstream decisions such as thresholding or uncertainty estimation.  

## Example  
Suppose an LLM outputs logits for three tokens: \([2.0, 1.0, 0.1]\).  
Softmax gives \(p = [0.659, 0.242, 0.099]\).  

1. **Temperature scaling**:  
```python
import numpy as np
logits = np.array([2.0, 1.0, 0.1])
T = 1.5  # learned from validation
scaled = np.exp(logits / T) / np.sum(np.exp(logits / T))
print(scaled)  # [0.520, 0.337, 0.143]
```
2. **Isotonic regression** (sklearn example):  
```python
from sklearn.isotonic import IsotonicRegression
y_true = np.array([1, 0, 0])  # ground truth
iso = IsotonicRegression(out_of_bounds='clip')
calibrated = iso.fit_transform(p, y_true)
print(calibrated)  # e.g., [0.70, 0.30, 0.30]
```
The calibrated probabilities better reflect empirical accuracy on the validation set.  

## Why it matters in interviews  
Interviewers often ask how to make LLM outputs trustworthy for safety‑critical applications. Demonstrating knowledge of temperature scaling shows understanding of a simple, widely used calibration technique that is model‑agnostic. Discussing isotonic regression reveals awareness of non‑parametric alternatives and their trade‑offs. Both methods are relevant to topics such as RAG interview questions and LLM inference optimisation.  

## Related terms  
- **Temperature scaling** – single‑parameter softmax adjustment.  
- **Isotonic regression** – non‑parametric monotonic mapping for calibration.  
- **Calibration error** – metric (e.g., ECE) quantifying misalignment.  
- **Softmax** – normalisation converting logits to probabilities.  
- **Decoding algorithms for text generation** – beam, top‑k, nucleus sampling.  

## Frequently asked questions  
### What is the difference between temperature scaling and temperature annealing?  
Temperature scaling is a post‑processing calibration step applied after training, whereas temperature annealing refers to adjusting the temperature during sampling to control diversity.  

### Can temperature scaling be applied to token‑level or sentence‑level probabilities?  
Yes, temperature scaling operates on any logits vector; it is commonly applied at the token level but can be aggregated for sentence‑level confidence by averaging or taking the maximum.  

### Why might isotonic regression overfit the validation set?  
Because it fits a piecewise‑constant function to the data, it can adapt too closely to noise if the validation set is small, leading to poor generalisation to new data.
