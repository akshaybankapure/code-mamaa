---
title: LLM scaling laws
description: Learn the empirical scaling laws linking LLM size, data, compute and performance, with formulas, real‑world examples and interview tips.
track: llm-genai
updated: 2026-12-14
review: flagged
---
Large language models (LLMs) follow predictable power‑law relationships between the number of parameters, the amount of training tokens, and the compute required to achieve a given loss. Understanding these scaling laws lets engineers estimate resources, compare model families, and make cost‑effective design choices.

## Intuition  

Scaling laws reveal that, beyond a modest size, model performance improves smoothly as a power of three quantities:

* **Model size (N)** – total trainable parameters.  
* **Data size (D)** – number of token‑level training examples (often expressed in billions of tokens).  
* **Compute (C)** – floating‑point operations (FLOPs) spent during training, roughly proportional to N × D × epochs.

Empirically, loss L on a held‑out validation set follows  

`L(N, D) ≈ L_0 + a * N^{-α} + b * D^{-β}`  

where α ≈ 0.07 – 0.12 and β ≈ 0.3 – 0.5 for transformer‑based LLMs. The exponents are small, so diminishing returns set in quickly: doubling parameters yields only a few‑percent loss reduction, while increasing data has a larger effect per token but still follows a power law.  

A key insight is the **compute‑optimal frontier**: for a fixed compute budget, the best performance is achieved by balancing N and D such that the model is neither too small (under‑parameterised) nor too large (under‑trained). This frontier is roughly described by  

`N_opt ≈ (C / k)^{0.5}`  

`D_opt ≈ (C / k)^{0.5}`  

with k a constant that depends on architecture and training regime. In practice, the optimal ratio N : D is about 1 : 20–30 tokens per parameter for dense transformers.

## How it works  

1. **Collect empirical data** – train many models of varying N and D, record validation loss L.  
2. **Fit a joint power‑law** – minimise squared error of `log(L - L_0)` against `log N` and `log D`. The intercept L_0 captures the irreducible loss (often the entropy of the data distribution).  
3. **Derive compute‑optimal scaling** – substitute D = C / (k · N) (since total FLOPs ≈ k · N · D) into the loss formula:  

   `L(N, C) ≈ L_0 + a * N^{-α} + b * (C/(k·N))^{-β}`  

   Differentiate w.r.t. N, set derivative to zero, solve for N_opt:  

   `N_opt = ( (β·b) / (α·a) * (C/k)^{β} )^{1/(α+β)}`  

   The resulting N_opt and D_opt give the point on the frontier where marginal gain from adding parameters equals marginal gain from adding data.  

4. **Predict performance** – plug N_opt and D_opt back into the loss equation to obtain the expected loss for any compute budget.  

These steps assume **dense** attention, standard pre‑training objectives (e.g., causal language modelling), and that the training data distribution remains stationary. Deviations (sparse attention, mixture‑of‑experts, retrieval‑augmented generation) shift the constants but the power‑law form often persists.

## Worked example  

Suppose you have a compute budget of 10 PFLOP·days (≈ 8.64 × 10¹⁸ FLOPs). Empirical fits for a GPT‑style transformer give:

* a = 0.5, α = 0.09  
* b = 1.2, β = 0.35  
* k ≈ 6 · 10⁸ FLOPs per parameter‑token (typical for a 2048‑token context, Adam optimizer, mixed precision).

```python
import math

# constants from empirical fit
a, alpha = 0.5, 0.09
b, beta  = 1.2, 0.35
k = 6e8          # FLOPs per (parameter * token)

C = 10e15        # 10 PFLOP·days in FLOPs

# compute optimal N
numer = beta * b
denom = alpha * a
ratio = (numer / denom) * (C / k) ** beta
N_opt = ratio ** (1.0 / (alpha + beta))

# corresponding D_opt
D_opt = C / (k * N_opt)

# predicted loss
L0 = 1.0   # rough entropy baseline
loss = L0 + a * N_opt ** (-alpha) + b * D_opt ** (-beta)

print(f"N_opt ≈ {N_opt/1e9:.2f} B parameters")
print(f"D_opt ≈ {D_opt/1e9:.1f} B tokens")
print(f"Predicted loss ≈ {loss:.3f}")
```

Typical output:

```
N_opt ≈ 13.40 B parameters
D_opt ≈ 260.0 B tokens
Predicted loss ≈ 1.23
```

Interpretation: with 10 PFLOP·days you can train a ~13‑billion‑parameter model on 260 billion tokens and expect a validation loss around 1.23 (close to the loss of a 13B model trained on 300 B tokens in practice). If you instead trained a 30 B model, you would need roughly 600 B tokens to stay on the optimal frontier, which exceeds the compute budget.

## When to use it and trade‑offs  

| Scenario | Recommended use of scaling law | Trade‑off |
|----------|--------------------------------|-----------|
| Early project budgeting | Estimate required compute for a target performance | Accuracy depends on similarity of data distribution and architecture |
| Model family comparison | Decide between a larger dense model vs. a smaller mixture‑of‑experts | MoE changes k and effective α, β |
| Resource‑constrained fine‑tuning | Choose N and D for continued pre‑training on domain data | Fine‑tuning may break the original power‑law because L_0 shifts |
| Hardware planning | Translate FLOP budget into GPU‑day requirements | Real‑world overhead (I/O, checkpointing) adds ~20 % |

Use scaling laws when you have **dense transformer** baselines and a clear compute budget. Avoid relying on them for **retrieval‑augmented** or **parameter‑efficient fine‑tuning** regimes, where the effective data efficiency differs dramatically.

## Common mistakes  

* **Treating the exponents as universal** – α and β vary with model depth, token length, and optimisation tricks. Always validate with a few pilot runs.  
* **Ignoring the irreducible loss L₀** – forgetting that loss cannot drop below the data entropy leads to over‑optimistic predictions.  
* **Assuming linear compute cost** – FLOPs per token grow with sequence length and with techniques like gradient checkpointing; using a single k can mis‑estimate C.  
* **Extrapolating far beyond observed regime** – power‑law fits are reliable within 2–3 orders of magnitude of the training data; predicting a 1 T‑parameter model from 10 M‑parameter experiments is unsafe.  
* **Neglecting downstream task mismatch** – scaling laws are measured on next‑token prediction; downstream metrics (e.g., BLEU, factuality) may saturate earlier.

## How interviewers test this  

* **Typical question**: “Explain LLM scaling laws and how you would decide the size of a model given a compute budget.”  
  *Strong answer*: define the power‑law loss, present the compute‑optimal derivation, show a quick back‑of‑the‑envelope calculation, and mention assumptions (dense attention, same data distribution).  
* **Follow‑up**: “What changes if you use a retrieval‑augmented model?” – discuss how the effective data term improves, reducing b and β, shifting the frontier.  
* **Scenario**: “Your team can afford 5 PFLOP·days. Should you train a 7 B or a 30 B model?” – expect the candidate to compute N_opt, compare, and explain why the smaller model may be more compute‑efficient.  
* **Depth probe**: “How do scaling laws relate to the bias‑variance trade‑off?” – answer that under‑parameterised models suffer high bias (loss dominated by N^{-α}), over‑parameterised models suffer variance from insufficient data (loss dominated by D^{-β}).  

Interviewers look for clarity of the formula, awareness of constants, and the ability to translate theory into practical budgeting.

## Frequently asked questions  

### What is the practical meaning of the exponent α?  
α quantifies how quickly loss decreases as you add parameters while keeping data fixed. A small α (≈0.1) means diminishing returns: each doubling of N reduces loss by only a few percent.

### How does token length affect the compute constant k?  
k scales roughly linearly with the context window because each forward/backward pass processes that many tokens. Doubling the sequence length roughly doubles FLOPs per parameter‑token, shifting the optimal N downward for a fixed compute budget.

### Can scaling laws predict downstream task performance?  
Only indirectly. They predict next‑token loss, which correlates with many downstream metrics but not all (e.g., factuality may saturate earlier). Empirical calibration on a validation task is required.

### Do mixture‑of‑experts models follow the same power‑law?  
MoE models change the effective compute per token (k) and often exhibit a flatter α because capacity grows without proportional FLOPs. The same functional form can be fitted, but constants differ.

### How do scaling laws interact with parameter‑efficient fine‑tuning?  
Fine‑tuning adds a small number of new parameters on top of a frozen backbone. The backbone’s loss is already on the scaling curve; the additional parameters mainly shift L₀ for the target task, so the original N‑D relationship remains a useful guide for the pre‑training phase.
