---
title: Multimodal transformer architectures
description: Learn how vision and language tokens are fused in multimodal transformers like CLIP and LLaVA, with formulas, code, and interview relevance
track: llm-genai
updated: 2026-12-12
review: passed
---
A multimodal transformer fuses visual and textual tokens by projecting each modality into a shared embedding space and feeding the concatenated sequence into a standard transformer encoder. The model learns cross‑modal attention that aligns image patches with words.  

## Explanation  
In a vision‑language model, an image is split into patches, each patch is flattened and linearly projected to a token vector `v_i in R^d`. Text is tokenised into word or sub‑word tokens `t_j in R^d`. Both token sets are concatenated: `[v_1,...,v_n, t_1,...,t_m]`. Positional encodings are added separately for vision and language tokens to preserve order. The resulting sequence is passed through transformer layers that compute self‑attention across all tokens, allowing visual tokens to attend to language tokens and vice versa. The fusion can be early (concatenation before any transformer layers) or late (separate encoders followed by a cross‑modal interaction layer).  

A common fusion formula in CLIP‑style models is the dot‑product similarity between the final pooled image embedding `z_v` and text embedding `z_t`:  
`sim(z_v, z_t) = (z_v @ z_t.T) / (||z_v|| * ||z_t||)`  
The model is trained with a contrastive loss that pulls matching pairs together and pushes mismatches apart.  

## Example  
```python
import torch
from torch import nn

# dummy image patches (4 patches, dim 64)
v = torch.randn(4, 64)
# dummy text tokens (6 tokens, dim 64)
t = torch.randn(6, 64)

# simple linear projection to shared dim 128
proj = nn.Linear(64, 128)
v_proj = proj(v)
t_proj = proj(t)

# concatenate and add positional encodings
pos_enc = nn.Parameter(torch.randn(10, 128))
tokens = torch.cat([v_proj, t_proj], dim=0) + pos_enc[:10]

# transformer encoder
transformer = nn.TransformerEncoder(
    nn.TransformerEncoderLayer(d_model=128, nhead=4), num_layers=2)
out = transformer(tokens.unsqueeze(1)).squeeze(1)

# pooled image and text embeddings
z_v = out[:4].mean(dim=0)
z_t = out[4:].mean(dim=0)

# cosine similarity
sim = torch.nn.functional.cosine_similarity(z_v, z_t, dim=0)
print(sim.item())
```
The code shows early fusion: all tokens are processed together.  

## Why it matters in interviews  
Interviewers will ask how multimodal transformers handle modality alignment and what training objectives enable cross‑modal understanding. Understanding the projection, concatenation, and contrastive loss is essential for explaining design choices in CLIP, LLaVA, or similar models.  

## Related terms  
- **Contrastive loss** – objective that pulls matching image‑text pairs together.  
- **Cross‑modal attention** – attention that spans tokens from different modalities.  
- **Vision‑language pre‑training** – training regime that jointly optimises image and text representations.  
- **Tokenisation strategies in LLMs** – methods for converting text to sub‑word tokens.  
- **Multimodal fusion techniques** – approaches for combining modalities (early, late, cross‑modal).  
- **Prompt engineering fundamentals** – designing prompts to guide multimodal models.  

## Frequently asked questions  
### What is the difference between early and late fusion in multimodal transformers?  
Early fusion concatenates vision and language tokens before any transformer layers, allowing joint attention from the start. Late fusion encodes each modality separately and merges them later, often via a cross‑modal interaction layer.  

### How does CLIP differ from LLaVA in token fusion?  
CLIP uses separate encoders for image and text, each producing a pooled embedding that is compared via a contrastive loss. LLaVA adds a language‑only decoder on top of a shared encoder, enabling generation conditioned on visual context.  

### Why is positional encoding split by modality?  
Separate positional encodings preserve the relative order within each modality while allowing the transformer to learn cross‑modal relationships. Mixing them could confuse the model about which tokens belong to which modality.
