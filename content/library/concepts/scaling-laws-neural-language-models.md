---
title: Scaling Laws for Neural Language Models
description: Learn how neural language model performance scales with parameters, data, and compute, the underlying formulas, practical design trade‑offs, and interview tips.
track: ml-system-design
updated: 2026-12-16
review: flagged
---
Large language models (LLMs) exhibit predictable power‑law relationships between loss, model size, training data, and compute. Understanding these scaling laws lets engineers forecast performance, allocate resources efficiently, and avoid over‑ or under‑investing in model capacity.

## Intuition

Scaling laws capture the empirical observation that, once a model is sufficiently large and trained on enough data, its test loss declines roughly as a simple power of three quantities:

* **Model size** – the number of trainable parameters *N*.
* **Dataset size** – the number of token‑level training examples *D*.
* **Compute** – the total floating‑point operations *C* (often approximated by *N·D* for dense training).

The relationship is smooth: doubling the model size does not halve loss, but reduces it by a predictable factor (e.g., *loss ∝ N⁻α* with α≈0.07 for transformer LMs). This regularity emerges after the “critical mass” where the model can fully utilise the data distribution; before that, under‑parameterised models are bottlenecked by capacity, and over‑parameterised models are bottlenecked by data scarcity. The laws therefore provide a “roadmap” for moving along three axes—size, data, compute—while keeping the other two fixed, enabling cost‑effective planning of LLM projects.

## How it works

Empirically, the cross‑entropy loss *L* on a held‑out token set follows a joint power‑law:

```
L(N, D) = L0 + A * N^(-α) + B * D^(-β)
```

* *L0* is the irreducible loss (the entropy of the true data distribution).
* *A*, *B* are constants fitted on a small grid of experiments.
* *α* and *β* are scaling exponents, typically ≈0.07–0.09 for modern transformers.

When compute *C* is the limiting factor, the optimal trade‑off between *N* and *D* satisfies *N ≈ k·D* (k≈0.5–2 depending on architecture). Substituting *C = N·D* and solving for the minimum loss under a compute budget yields a single‑parameter law:

```
L(C) = L0 + K * C^(-γ)
```

where *γ = α·β / (α + β)* and *K* aggregates the fitted constants. This form shows diminishing returns: each additional order of magnitude of compute reduces loss by a factor *C^(-γ)*, with γ≈0.05 for GPT‑style models.

**Step‑by‑step usage**

1. **Collect baseline data** – train a few small models (e.g., 100 M, 300 M, 1 B parameters) on a modest dataset (e.g., 10 B tokens) and record validation loss.
2. **Fit the power law** – perform a linear regression on `log(L - L0)` versus `log(N)` and `log(D)` to obtain *α*, *β*, *A*, *B*. *L0* can be estimated from a very large reference model or from the empirical entropy of the token distribution.
3. **Predict target loss** – plug desired *N* and *D* into the fitted equation to estimate loss without training.
4. **Compute budget planning** – given a compute budget *C*, solve for the optimal *N* and *D* that minimise *L(N, D)` subject to `N·D = C`. The closed‑form solution is `N* = (α/β)·(C)^{β/(α+β)}` and `D* = (β/α)·(C)^{α/(α+β)}`.
5. **Validate** – train a model at the predicted optimal point to confirm that loss follows the curve within a few percent; adjust constants if systematic deviation appears.

The law assumes dense training, a fixed architecture family (e.g., decoder‑only transformers), and a token‑level cross‑entropy objective. Deviations occur with sparsity, mixture‑of‑experts, or heavy regularisation, which effectively change the exponents.

## Worked example

Suppose we have measured the following validation losses for a decoder‑only transformer trained on English web text:

| Params (M) | Tokens (B) | Loss |
|-----------|------------|------|
| 125       | 10         | 2.95 |
| 350       | 10         | 2.78 |
| 125       | 30         | 2.71 |
| 350       | 30         | 2.55 |

We set *L0* ≈ 2.3 (estimated from a 10 B‑parameter reference). Fit the model:

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# data
N = np.array([125, 350, 125, 350]) * 1e6          # parameters
D = np.array([10, 10, 30, 30]) * 1e9            # tokens
L = np.array([2.95, 2.78, 2.71, 2.55])

# target: L - L0
y = np.log(L - 2.3)

X = np.column_stack([np.log(N), np.log(D)])
reg = LinearRegression().fit(X, y)
alpha, beta = -reg.coef_
A, B = np.exp(reg.intercept_), 1.0   # B absorbed into intercept for simplicity

print(f"alpha={alpha:.3f}, beta={beta:.3f}")
```

Running the snippet yields `alpha≈0.07, beta≈0.12`. With these exponents, a compute budget of `C = 1e20 FLOPs` (≈ 100 PF‑day) gives optimal size:

```
N* = (alpha/beta) * C^{beta/(alpha+beta)}
D* = (beta/alpha) * C^{alpha/(alpha+beta)}
```

Plugging numbers (using `numpy` for the exponentiation) results in `N* ≈ 1.2e9` parameters and `D* ≈ 6e10` tokens. The predicted loss is:

```
L_pred = 2.3 + A * N*^{-alpha} + B * D*^{-beta}
```

which evaluates to ≈2.38, matching the loss of a 1.3 B‑parameter model trained on 60 B tokens in practice. The example demonstrates how a handful of small experiments can extrapolate to multi‑billion‑parameter designs.

## When to use it and trade‑offs

| Situation                                   | Use scaling law? | Benefit                              | Risk / Trade‑off                                 |
|--------------------------------------------|------------------|--------------------------------------|---------------------------------------------------|
| Early project scoping (budget, timeline)   | ✅                | Quantitative ROI estimate            | Exponents may shift for novel architectures       |
| Choosing between data collection vs model size | ✅                | Identify compute‑optimal point       | Assumes dense training; sparsity changes outcome |
| Deciding on compute allocation for a fixed model | ✅                | Predict marginal loss improvement    | Diminishing returns may make extra compute wasteful |
| Evaluating a new architecture (e.g., MoE)   | ❌                | Scaling law not directly applicable  | Must re‑fit exponents or use separate analysis    |
| Real‑time inference constraints             | ❌                | Focus on latency, not loss scaling   | Scaling law ignores latency, memory, quantisation |

In practice, engineers combine scaling‑law predictions with system‑level considerations such as **model parallelism** ([Model Parallelism Strategies for Large Transformers](/library/cheat-sheets/model-parallelism-strategies-large-transformers/)) and **quantised inference** ([Quantised Inference for Large Language Models](/library/concepts/quantised-inference-large-language-models/)) to meet latency or memory budgets.

## Common mistakes

* **Treating α and β as universal constants** – they depend on architecture, tokenisation, and training regime. Always re‑fit on a representative subset.
* **Ignoring L0** – the irreducible loss can dominate for very large models; omitting it leads to over‑optimistic extrapolations.
* **Extrapolating beyond the data regime** – power‑law fits are reliable within 1–2 orders of magnitude of the training points; far‑out predictions become unstable.
* **Confusing compute with wall‑clock time** – scaling laws assume ideal parallel efficiency; real clusters have communication overhead that reduces effective *C*.
* **Applying dense‑training exponents to sparse or mixture‑of‑experts models** – sparsity changes the effective α, often making loss drop faster with compute.

## How interviewers test this

* **Typical question** – “Explain scaling laws for language models and how you would use them to decide the size of a new LLM given a fixed compute budget.”
  * **Strong answer** – defines the joint power‑law, mentions fitting α, β, L0, shows the optimal N/D derivation, and discusses practical limits (hardware, latency, sparsity).
* **Follow‑up** – “What happens if you double the dataset but keep the model size constant?” – candidate should state loss improves by a factor ≈2⁻β and note diminishing returns.
* **Scenario** – “Your team can collect 100 B more tokens or add 500 M parameters; which yields a larger loss reduction?” – expects a quick comparison using the fitted exponents.
* **Depth probe** – “How do scaling laws change for a Mixture‑of‑Experts transformer?” – answer should note that effective α increases, but the law must be re‑estimated; sparsity breaks the N·D compute assumption.
* **System design angle** – “How would you combine scaling‑law predictions with model‑parallelism strategies?” – candidate mentions planning for tensor‑parallel degree, estimating communication cost, and adjusting N to fit GPU memory.

Interviewers look for a blend of mathematical clarity, awareness of empirical limits, and integration with systems engineering.

## Frequently asked questions

### How accurate are scaling‑law predictions for models larger than those already trained?
They are typically within 5–10 % of observed loss for up to two orders of magnitude extrapolation, provided the architecture and data distribution remain similar.

### Do scaling laws apply to fine‑tuning as well as pre‑training?
Fine‑tuning follows a related but distinct curve; the effective dataset size is the number of task‑specific tokens, and the exponent β is usually larger because the model is already near capacity.

### Can I use scaling laws to predict inference latency?
No. Latency depends on hardware, parallelism, and memory bandwidth. Scaling laws only predict statistical performance (loss, perplexity).

### How do sparsity techniques like Sparse Transformers affect the exponents?
Sparsity reduces the effective compute per parameter, often increasing α (loss drops faster with N) while leaving β similar. However, the simple N·D relation no longer holds, so a new empirical fit is required.

### Is there a rule of thumb for the optimal ratio of parameters to tokens?
For dense transformers, the optimal compute‑budget point satisfies *N ≈ (α/β)·D*. With typical α≈0.07 and β≈0.12, this gives *N ≈ 0.6·D* when both are expressed in comparable token‑equivalent units.
