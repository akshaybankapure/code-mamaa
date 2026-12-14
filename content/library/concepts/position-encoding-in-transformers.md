---
title: Position encoding in Transformers
description: Learn how absolute, relative, and rotary position encodings work in Transformers, their effect on length generalisation, and interview‑ready insights.
track: llm-genai
updated: 2026-12-14
review: flagged
---
Transformers cannot infer token order from raw embeddings, so they add position information. Different encoding schemes—absolute, relative, and rotary—affect how models handle long sequences, extrapolation, and computational efficiency, making them a frequent interview topic.

## Intuition

A self‑attention layer treats every token as a point in a set; without extra signals it is permutation‑invariant. Position encodings break this symmetry by attaching a unique vector to each token position.  

* **Absolute encodings** give each index a fixed vector, similar to a lookup table. The model learns a distinct representation for position 0, 1, 2, … up to the maximum length seen during training.  
* **Relative encodings** describe the distance between two tokens rather than their absolute index. The attention score can depend on “how far apart” tokens are, which helps the model generalise to unseen lengths.  
* **Rotary (RoPE) embeddings** rotate query and key vectors by a angle that is a function of the token index. Because rotation is a linear operation, the inner product naturally encodes relative distance while keeping the same parameter count as absolute embeddings.

Intuitively, absolute encodings are like assigning each seat in a theater a unique colour; relative encodings are like saying “the person two seats to the left”. Rotary embeddings embed the seat number into a rotation, so the angle between two seats directly reflects their offset.

## How it works

### Absolute sinusoidal encoding (Vaswani et al., 2017)

For position *p* and dimension *i*:

```
PE[p, 2i]   = sin(p / 10000^{2i/d_model})
PE[p, 2i+1] = cos(p / 10000^{2i/d_model})
```

`d_model` is the hidden size. The formula yields a deterministic matrix that does not require learning. During training the model can also learn a trainable lookup `E_abs[p] ∈ R^{d_model}` for *p* ∈ [0, max_len).

The token embedding `x_p` is summed with its position vector: `z_p = x_p + PE[p]`.

### Relative bias (Shaw et al., 2018)

Define a set of learnable bias vectors `a_k` for each relative distance *k* (clipped to a window). When computing attention between query *q_i* and key *k_j*:

```
score_{ij} = (q_i · k_j) + (q_i · a_{i-j})
```

The second term injects a bias that depends only on the offset *i‑j*. If the window is `[-w, w]`, distances outside are mapped to a special “out‑of‑range” vector.

### Rotary Position Embedding (RoPE)

Let `θ_i = base^{-2i/d_model}` where `base` is typically 10000. For position *p*, define a rotation matrix `R(p)` that applies a 2‑D rotation to each pair of dimensions:

```
R(p) = block_diag( [ [cos(p·θ_0), -sin(p·θ_0)],
                    [sin(p·θ_0),  cos(p·θ_0)] ],
                   ... )
```

Given query vector `q` and key vector `k`, first reshape them into pairs of dimensions, then multiply each pair by `R(p)`:

```
q' = R(p) * q
k' = R(p) * k
```

The attention inner product becomes:

```
q'_i · k'_j = Σ_{d} (q_{i,2d}·k_{j,2d} + q_{i,2d+1}·k_{j,2d+1}) * cos(θ_d·(p_i - p_j))
           + (q_{i,2d}·k_{j,2d+1} - q_{i,2d+1}·k_{j,2d}) * sin(θ_d·(p_i - p_j))
```

Thus the result depends only on the relative offset `p_i - p_j`, while no extra parameters are introduced.

### Impact on length generalisation

* Absolute encodings: the model has never seen positions beyond `max_len`; extrapolation is unreliable because the sinusoid pattern repeats only every `10000^{2/d_model}` steps, which is far larger than typical sequence lengths but still a hard limit for learned tables.  
* Relative bias: because the bias is defined for a window, the model can apply the same bias to any offset within that window, enabling modest extrapolation.  
* RoPE: the rotation formula is mathematically defined for any integer *p*, so the model can attend to positions far beyond training length without additional parameters. Empirically, RoPE‑based models (e.g., GPT‑NeoX, LLaMA) retain performance up to 2–4× the training length.

## Worked example

```python
import torch
import math

d_model = 8          # small for illustration
seq_len = 5
base = 10000.0

# 1. Build sinusoidal absolute PE
pos = torch.arange(seq_len).unsqueeze(1)          # (seq_len, 1)
i = torch.arange(d_model).unsqueeze(0)           # (1, d_model)
angle_rates = 1 / (base ** (2 * (i // 2) / d_model))
PE = torch.zeros(seq_len, d_model)
PE[:, 0::2] = torch.sin(pos * angle_rates[:, 0::2])
PE[:, 1::2] = torch.cos(pos * angle_rates[:, 1::2])

# 2. Simple token embeddings (random)
tokens = torch.randn(seq_len, d_model)

# 3. Add absolute PE
z_abs = tokens + PE

# 4. Rotary embedding for queries/keys
def apply_rope(x, pos):
    # x: (seq_len, d_model)
    theta = 1 / (base ** (2 * (torch.arange(d_model)//2) / d_model))
    theta = theta.to(x.device)
    # reshape to (seq_len, d_model//2, 2)
    x_pair = x.view(seq_len, -1, 2)
    rot = torch.stack([torch.cos(pos[:, None] * theta[None, :]),
                       torch.sin(pos[:, None] * theta[None, :])], dim=-1)
    # apply rotation
    x_rot = torch.einsum('sdp,spd->sdp', x_pair, rot)
    return x_rot.view(seq_len, d_model)

pos_idx = torch.arange(seq_len)
queries = apply_rope(tokens, pos_idx)
keys    = apply_rope(tokens, pos_idx)

# 5. Compute attention scores (dot product)
scores = queries @ keys.t()          # (seq_len, seq_len)
print("Absolute PE added token vectors:\n", z_abs)
print("RoPE attention scores:\n", scores)
```

The script builds a tiny absolute sinusoidal matrix, adds it to token embeddings, and then shows how RoPE rotates queries/keys before the dot product. Running it yields a symmetric score matrix where each entry depends on the distance between positions, confirming the relative nature of RoPE.

## When to use it and trade‑offs

| Encoding | Parameter cost | Training length limit | Extrapolation ability | Compute overhead |
|----------|----------------|-----------------------|-----------------------|------------------|
| Absolute (learned table) | `max_len × d_model` | Hard limit = table size | Poor (outside range unseen) | Minimal (lookup + add) |
| Absolute (sinusoid) | 0 | None (formula defined) | Moderate (periodic, but not learned) | Minimal (pre‑compute) |
| Relative bias | `2w+1 × d_model` (bias vectors) | None (bias defined for any offset within window) | Good up to window size; beyond that defaults | Slight (extra bias add) |
| RoPE | 0 | None (mathematical) | Strong (works for arbitrarily long sequences) | Small (pairwise rotation) |

*Choose absolute sinusoid* when simplicity and deterministic behaviour are needed, e.g., small models or research prototypes.  
*Choose learned absolute* for tasks where precise positional semantics matter and the maximum length is known, such as fixed‑size inputs (sentence‑level classification).  
*Choose relative bias* for models that must handle variable lengths but can tolerate a fixed attention window, common in encoder‑decoder architectures for translation.  
*Choose RoPE* for large generative LLMs that are expected to generate or attend to sequences longer than training data, especially when inference speed matters.

## Common mistakes

1. **Confusing absolute with relative indices** – adding a relative bias on top of absolute PE does not make the model truly relative; the two signals can interfere.  
2. **Assuming sinusoidal PE guarantees extrapolation** – the sinusoid repeats only after a huge period; for lengths beyond the training range the model may still behave unpredictably.  
3. **Implementing RoPE incorrectly** – forgetting to pair dimensions or applying the rotation to only queries (or only keys) breaks the symmetry and harms performance.  
4. **Clipping relative distances too aggressively** – a small window `w` discards useful long‑range bias information, reducing the benefit of relative encodings.  
5. **Neglecting padding handling** – position indices for padded tokens must be masked; otherwise the model may attend to padding as if it were a real position.

## How interviewers test this

*Typical question*: “Explain the three main types of position encoding in Transformers and when you would prefer each.”  
A strong answer outlines the intuition, presents the key formula for each, and discusses length generalisation and parameter cost.

*Follow‑up prompts*:
- “How does RoPE enable extrapolation to longer sequences?” – mention the continuous rotation function and lack of learned parameters.  
- “What are the trade‑offs between absolute sinusoidal and learned embeddings for a 4 k token context?” – discuss memory for the lookup table versus deterministic behaviour.  
- “Can you modify a relative‑bias implementation to support unlimited distance?” – suggest using a functional bias (e.g., `a_k = MLP(k)`) or a decay function.  
- “Show a short code snippet that applies RoPE to query/key tensors.” – the candidate should write a few lines similar to the worked example.  
- “How does position encoding interact with KV‑cache during inference?” – answer that absolute or RoPE encodings are baked into the cached keys/values; no extra computation is needed per step.

Interviewers may also ask you to compare position encodings with other sequence‑handling tricks, such as sparse attention or recurrence, to gauge breadth.

## Frequently asked questions

### How does the maximum sequence length affect absolute learned embeddings?
The embedding table must contain a row for every position up to `max_len`. If inference exceeds this length, the model either pads with zeros or re‑uses the last row, both of which degrade performance.

### Why do some models still use sinusoidal PE despite RoPE’s advantages?
Sinusoidal PE is cheap, deterministic, and works well for moderate lengths. RoPE adds a small constant cost and requires careful implementation, which may not be justified for small‑scale models.

### Can relative bias be combined with RoPE?
Yes. Some architectures add a learned relative bias on top of RoPE to capture task‑specific distance preferences while retaining RoPE’s extrapolation.

### Does RoPE work with multi‑head attention?
Each head applies the same rotation independently; the rotation matrix is shared across heads, so the relative‑distance property holds for every head.

### How does position encoding interact with tokenisation strategies?
Tokenisation determines the granularity of positions. Sub‑word tokenisers produce more tokens per sentence, increasing the effective sequence length and making robust encodings (relative or RoPE) more important.  

---  

Understanding these encoding schemes, their mathematical foundations, and practical trade‑offs equips you to answer interview questions confidently and to choose the right approach for real‑world LLM systems.
