---
title: Few‑shot learning mechanisms
description: Learn metric learning, prototypical networks, and prompt‑based adaptation for few‑shot learning, covering intuition, formulas, examples, trade‑offs, and...
track: ml-fundamentals
updated: 2026-12-11
review: flagged
---
Few‑shot learning enables models to recognise new classes or tasks from only a handful of labelled examples, reducing data collection costs and accelerating deployment. It matters because many real‑world problems—medical diagnosis, niche language processing, or emerging product categories—lack large curated datasets, yet still require accurate predictions.

## Intuition  

Metric learning reshapes the embedding space so that samples from the same class lie close together while different‑class samples are pushed apart. Prototypical networks build on this idea: each class is represented by the mean (prototype) of its support examples in the embedding space, and query points are classified by their distance to these prototypes. Prompt‑based adaptation applies a similar principle to large language models (LLMs). Instead of fine‑tuning all parameters, a short textual prompt (or a few learned “soft” prompt vectors) conditions the model to perform a new task, effectively providing a few‑shot “instruction” that steers the pretrained knowledge.

All three mechanisms share a common goal: leverage a strong, generic representation learned on abundant data and adapt it to a new, data‑scarce setting with minimal additional parameters or examples.

## How it works  

### Metric learning  

1. **Embedding function** `fθ : X → ℝ^d` (often a CNN or transformer) maps raw inputs to a d‑dimensional space.  
2. **Loss** encourages intra‑class compactness and inter‑class separation. A popular choice is the contrastive loss:  

   `L = y * ||fθ(x_i)-fθ(x_j)||^2 + (1-y) * max(0, margin - ||fθ(x_i)-fθ(x_j)||)^2`  

   where `y=1` for same‑class pairs, `0` otherwise.  
3. Training proceeds with stochastic gradient descent (see [gradient descent variants and convergence](/library/concepts/gradient-descent-variants-convergence/)).  

### Prototypical networks  

1. **Support set** `S = {(x_k, y_k)}` contains `N` classes with `K` examples each (N‑way K‑shot).  
2. Compute class prototypes:  

   `c_n = (1/K) * Σ_{(x,y)∈S, y=n} fθ(x)`  

3. For a query `x_q`, compute distances `d_n = ||fθ(x_q) - c_n||`.  
4. Convert distances to class probabilities with a softmax over the negative distances:  

   `p(y=n|x_q) = exp(-d_n) / Σ_{j=1}^N exp(-d_j)`  

5. Train by minimizing the cross‑entropy between `p` and the true query label.  

### Prompt‑based adaptation for LLMs  

Two main families:  

* **Discrete prompts** – a natural‑language instruction plus a few labelled examples (e.g., “Translate English to French: …”). The model processes the concatenated prompt and query in a single forward pass.  
* **Soft prompts** – learnable vectors `P ∈ ℝ^{L×d}` (L prompt tokens, d model dimension) that are prepended to the input embedding sequence. Only `P` is updated; the base model weights stay frozen.  

Training objective is usually the same language modelling loss (e.g., cross‑entropy) computed on the target task’s few‑shot examples. Because only a tiny parameter subset is tuned, optimisation is fast and over‑fitting is mitigated.

## Worked example  

### Prototypical network on a synthetic 2‑D dataset  

```python
import torch, torch.nn.functional as F
from torch import nn
import numpy as np
import matplotlib.pyplot as plt

# Simple 2‑D embedding network (linear for illustration)
class Embed(nn.Module):
    def __init__(self, dim=2):
        super().__init__()
        self.fc = nn.Linear(2, dim)

    def forward(self, x):
        return self.fc(x)

def prototype(features, labels, n_classes):
    prototypes = []
    for c in range(n_classes):
        prototypes.append(features[labels == c].mean(0))
    return torch.stack(prototypes)

# Generate 3‑way 5‑shot data
np.random.seed(0)
means = np.array([[0,0], [5,0], [2.5,4.33]])
X = np.vstack([np.random.randn(5,2)+m for m in means])
y = np.array([0]*5 + [1]*5 + [2]*5)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y)

model = Embed()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(200):
    opt.zero_grad()
    z = model(X)                     # embed all support points
    protos = prototype(z, y, 3)      # compute 3 prototypes
    # Use same points as queries for simplicity
    dists = torch.cdist(z, protos)   # shape (15,3)
    log_p = F.log_softmax(-dists, dim=1)
    loss = F.nll_loss(log_p, y)
    loss.backward()
    opt.step()

print('Final loss:', loss.item())
```

The script learns a linear map that clusters each class around its prototype. After training, a query point `x_q` is classified by computing its distance to the three learned prototypes and applying the softmax over negative distances.

### Soft‑prompt tuning with GPT‑2 (pseudo‑code)

```python
import torch
from transformers import GPT2Tokenizer, GPT2Model

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2Model.from_pretrained('gpt2')
model.eval()                         # freeze base model

L, d = 5, model.config.hidden_size
soft_prompt = torch.randn(L, d, requires_grad=True)   # initialise randomly
optimizer = torch.optim.Adam([soft_prompt], lr=1e-3)

def forward_with_prompt(text):
    ids = tokenizer.encode(text, return_tensors='pt')
    inputs = model.wte(ids)                     # token embeddings
    # prepend soft prompt
    inputs = torch.cat([soft_prompt.unsqueeze(0), inputs], dim=1)
    out = model(inputs)[0]                      # hidden states
    # language modelling head (omitted for brevity)
    return out

# dummy few‑shot examples
examples = ["Q: 2+2? A: 4", "Q: capital of France? A: Paris"]
for _ in range(100):
    optimizer.zero_grad()
    loss = 0
    for ex in examples:
        logits = forward_with_prompt(ex)
        # compute cross‑entropy against the known answer tokens
        loss += F.cross_entropy(logits.view(-1, model.config.vocab_size),
                                tokenizer.encode(ex.split('A:')[1], return_tensors='pt').view(-1))
    loss.backward()
    optimizer.step()
print('Prompt tuning loss:', loss.item())
```

Only the 5 × 768 soft‑prompt parameters are updated, yet the model learns to answer the two exemplars correctly and can generalise to similar queries.

## When to use it and trade‑offs  

| Scenario | Preferred method | Data regime | Compute cost | Pros | Cons |
|----------|------------------|------------|--------------|------|------|
| New visual categories with a handful of labelled images | Prototypical networks (metric learning) | N‑way K‑shot, K≤5 | Low‑to‑moderate (embedding forward + distance) | Simple, interpretable prototypes; works with any embedding | Sensitive to embedding quality; distance metric choice matters |
| Text classification where collecting many examples is expensive | Prompt‑based adaptation (soft prompts) | Few examples, possibly zero‑shot | Very low (only prompt vectors trained) | Leverages massive pretrained LLM knowledge; no risk of catastrophic forgetting | Limited expressivity; may need careful prompt engineering |
| Cross‑modal tasks (e.g., image‑captioning) with scarce paired data | Combine metric learning for visual encoder + prompt for language decoder | Few paired examples | Higher (dual networks) | Aligns modalities in a shared space; flexible | Requires careful joint training; may suffer from modality imbalance |

Metric learning and prototypical networks excel when a good generic embedding exists (e.g., ImageNet‑pretrained CNN). Prompt‑based adaptation shines for language tasks where the pretrained model already encodes extensive world knowledge.

## Common mistakes  

* **Using Euclidean distance on non‑normalised embeddings** – leads to scale‑sensitivity; cosine similarity is often more stable.  
* **Training prototypes on the same examples used for evaluation** – inflates performance; always separate support and query sets.  
* **Fine‑tuning the entire LLM after adding a soft prompt** – defeats the purpose of parameter‑efficient adaptation and can cause catastrophic forgetting.  
* **Neglecting the bias‑variance trade‑off** – few‑shot settings have high variance; regularisation (e.g., weight decay, dropout) or meta‑learning can mitigate it. See [bias-variance trade-off explained](/library/concepts/bias-variance-tradeoff/).  
* **Assuming a single distance metric works for all domains** – image embeddings may benefit from Mahalanobis distance learned jointly with the encoder.

## How interviewers test this  

* **Conceptual question**: “Explain how prototypical networks perform classification in a few‑shot setting.” A strong answer mentions support set, prototype computation as class means, distance‑based softmax, and the reliance on a learned embedding.  
* **Derivation prompt**: “Write the loss function for a contrastive metric‑learning model and explain each term.” Expect the candidate to present the contrastive loss, define the margin, and discuss the role of positive/negative pairs.  
* **Design scenario**: “You have 10 labelled images of a new product. Which few‑shot technique would you choose and why?” Look for justification based on data size, availability of a pretrained encoder, and computational budget.  
* **Follow‑up**: “How would you adapt prototypical networks to handle class imbalance?” Good answers mention weighted distance, prototype re‑normalisation, or using a balanced sampling strategy during episode construction.  
* **Coding snippet**: “Implement prototype computation in PyTorch.” Candidates should write a concise `torch.mean` over a mask or use `torch_scatter` for batched episodes.  

Interviewers may also probe understanding of prompt engineering: “What is the difference between discrete and soft prompts, and when would you prefer each?” Look for discussion of interpretability vs. parameter efficiency.

## Frequently asked questions  

### How does metric learning differ from standard classification?  
Metric learning does not learn a fixed classifier; it learns an embedding where similarity reflects class membership. Classification is performed by a downstream rule (e.g., nearest‑prototype) rather than a learned weight matrix.

### Why are class prototypes defined as means rather than medoids?  
The mean minimises squared Euclidean distance under the assumption of isotropic Gaussian clusters, leading to a closed‑form solution and smooth gradients. Medoids are non‑differentiable and harder to optimise jointly with the encoder.

### Can prototypical networks handle regression tasks?  
In principle, yes: replace the softmax over distances with a distance‑weighted average of target values. However, performance is less studied, and alternative meta‑learning approaches (e.g., MAML) are more common for regression.

### Do soft prompts work for non‑language models?  
The idea of learned prompt vectors can be transferred to any architecture that accepts a token‑wise embedding sequence, such as vision transformers. In vision, “visual prompts” are added to patch embeddings to steer the model.

### How many soft‑prompt tokens are typically needed?  
Empirically, 5–20 tokens suffice for many NLP tasks; more tokens increase capacity but also risk over‑fitting the few‑shot data. Hyperparameter optimisation techniques (see [hyperparameter optimisation techniques](/library/concepts/hyperparameter-optimisation-techniques/)) can be used to tune this length.
