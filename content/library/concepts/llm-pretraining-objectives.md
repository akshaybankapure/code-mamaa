---
title: LLM pre‑training objectives
description: Learn the maths and intuition behind causal, masked, and denoising pre‑training objectives for LLMs, see loss formulas, dataset scales, trade‑offs, and...
track: llm-genai
updated: 2026-12-14
review: passed
---
## Intuition  

* **Causal language modelling (CLM)** treats text as a left‑to‑right stream. The model sees tokens *t₁ … t_{i‑1}* and must predict *t_i*. This mirrors generation: at inference time the model conditions on its own past outputs.  
* **Masked language modelling (MLM)** hides a subset of tokens in a full sentence and asks the model to fill them in using both left and right context. The task encourages bidirectional understanding, which is useful for classification or retrieval but does not match the autoregressive generation pattern.  
* **Denoising objectives** (e.g., T5’s span‑corruption, BART’s token‑level noise) corrupt the input with a richer set of operations—masking, token deletion, sentence permutation, or infilling. The model learns to reconstruct the original sequence, combining bidirectional context with a generation‑style decoder.

All three objectives are instances of maximum likelihood estimation (MLE) on a corrupted version of the data. The choice of corruption defines the conditional distribution *p_θ(y|x̃)* that the model learns to approximate.

## How it works  

1. **Define a corruption function 𝒞** that maps a raw token sequence *x = (t₁,…,t_N)* to a corrupted pair *(x̃, y)*.  
   * CLM: 𝒞(x) = (x̃ = (t₁,…,t_{i‑1}), y = t_i) for every position *i*.  
   * MLM: 𝒞 randomly selects a mask set *M* (typically 15 % of tokens).  
     * x̃_j = `[MASK]` if j ∈ M, else t_j.  
     * y_j = t_j for j ∈ M, ignored otherwise.  
   * Denoising: 𝒞 may replace spans with a sentinel token, shuffle sentences, or drop tokens. The output *y* is the concatenation of all original spans in order.  

2. **Compute the conditional log‑likelihood** for each training example:  

   `ℓ(θ; x̃, y) = Σ_{k∈target} log p_θ(y_k | x̃, y_{<k})`  

   where *target* is the set of positions the model must predict (single token for CLM/MLM, possibly multiple tokens for denoising).  

3. **Loss function** – the negative log‑likelihood (NLL) summed over the batch:  

   `L(θ) = - 1/|B| Σ_{(x̃,y)∈B} ℓ(θ; x̃, y)`  

   In practice we use cross‑entropy, which is the NLL with a softmax over the vocabulary:  

   `CE_i = - log softmax(z_i)_{y_i}`  

   where *z_i* are the logits for position *i*.  

4. **Optimization** – standard AdamW with a learning‑rate schedule (e.g., cosine decay with warm‑up). Gradient checkpointing is often enabled to fit very large corpora.  

5. **Dataset scale** – modern LLM pre‑training uses tens to hundreds of billions of tokens. For CLM, the effective number of training pairs equals the token count (each token is a prediction). For MLM, the number of predictions is ≈ 0.15 × token count. Denoising objectives can increase the prediction count per token because each corrupted span yields multiple target tokens.

## Worked example  

Suppose we have a short sentence and we train a tiny transformer with a CLM objective.

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# toy vocab: 0=PAD, 1=the, 2=cat, 3=sat, 4=on, 5=mat
vocab_size = 6
seq = torch.tensor([1, 2, 3, 4, 5])          # "the cat sat on mat"
model = nn.Embedding(vocab_size, 8)          # very small "model"
proj  = nn.Linear(8, vocab_size)             # logits layer

# causal shift: inputs are all tokens before the target
inputs = seq[:-1].unsqueeze(0)                # shape (1,4)
targets = seq[1:].unsqueeze(0)               # shape (1,4)

emb = model(inputs)                           # (1,4,8)
logits = proj(emb)                            # (1,4,6)

loss = F.cross_entropy(logits.view(-1, vocab_size),
                       targets.view(-1),
                       reduction='mean')
print(loss.item())
```

The script creates a single training example, shifts the sequence to obtain inputs and targets, computes logits, and evaluates the cross‑entropy loss. In a real CLM pre‑training loop the same steps are applied to batches of billions of tokens, and the loss is back‑propagated to update all transformer layers.

For an MLM example, the same sentence would be masked at 15 % probability, e.g. `the [MASK] sat on mat`, and the loss would be computed only on the masked position.

## When to use it and trade‑offs  

| Objective | Directionality | Typical downstream fit | Compute per token | Sample efficiency | Generation match |
|-----------|----------------|-----------------------|-------------------|-------------------|-------------------|
| CLM       | Unidirectional (left‑to‑right) | Autoregressive generation, chat, code completion | O(1) per token (no extra masking) | Lower (each token predicts once) | Exact |
| MLM       | Bidirectional | Classification, retrieval, sentence embeddings | Slightly higher (masking + ignore‑index) | **Lower** (only 15 % of tokens predict) | Mismatch – needs extra fine‑tuning |
| Denoising | Hybrid (encoder‑decoder) | Summarisation, translation, instruction following | Higher (encoder + decoder passes) | Higher (more targets per corrupted span) | Close – decoder learns generation |

*Choose CLM when the primary use case is free‑form generation.*  
*Choose MLM for tasks that benefit from deep bidirectional context and where a separate fine‑tuning head will be added.*  
*Choose denoising when you need a strong encoder‑decoder model that can both understand and generate, at the cost of extra compute.*

## Common mistakes  

1. **Masking the same token multiple times in a batch** – leads to duplicated loss contributions and biased gradients. Shuffle the mask indices per example.  
2. **Using MLM loss on a decoder‑only architecture** – the decoder expects causal masks; feeding bidirectional context without proper attention masks causes information leakage.  
3. **Under‑estimating the effective batch size** – because MLM predicts only a fraction of tokens, the *gradient* batch size is smaller than the token batch size; learning‑rate schedules must be adjusted accordingly.  
4. **Neglecting position encoding for corrupted spans** – in denoising tasks, sentinel tokens must have distinct positional IDs; otherwise the model cannot differentiate span boundaries.  
5. **Evaluating with perplexity on a masked objective** – perplexity assumes a full‑distribution over every token; for MLM you must compute *masked perplexity* that ignores unmasked positions.  

## How interviewers test this  

*Typical question*: “Explain the difference between causal language modelling and masked language modelling. When would you pick one over the other?”  
A strong answer: define both objectives, write the loss formula, discuss directionality, dataset efficiency, and downstream alignment. Mention that CLM matches generation but MLM yields richer representations for discriminative tasks.  

*Follow‑up*: “How does a denoising objective like T5’s span‑corruption differ from standard MLM?” – answer should cover span masking, sentinel tokens, encoder‑decoder split, and the effect on training dynamics.  

*Coding prompt*: “Write a PyTorch snippet that creates the input‑target pairs for a causal LM from a batch of token IDs.” – expect the shift operation shown earlier.  

*Design question*: “If you have 100 B tokens and limited GPU memory, which objective would you choose to maximise downstream performance on a QA task?” – look for trade‑off reasoning, possibly hybrid pre‑training or curriculum mixing.  

Interviewers also probe understanding of evaluation: “Why is perplexity not directly comparable between CLM and MLM?” – answer should note masked‑perplexity and the differing prediction counts.

## Frequently asked questions  

### What is the formal relationship between CLM loss and perplexity?  
Perplexity is `exp( cross_entropy )`. For CLM the cross‑entropy is computed over every token, so `perplexity = exp( L_CLM )`. It directly measures the average branching factor the model assigns to the true next token.

### Can you combine MLM and CLM in a single pre‑training run?  
Yes, it is possible to train a model with a mixture of objectives by weighting the respective losses. Models such as **ELECTRA** combine an MLM‑trained generator with a discriminator that performs replaced‑token detection; they do **not** use a CLM‑style loss for the generator. Mixing true CLM and MLM objectives requires explicit loss weighting and careful schedule design.

### How does the mask ratio affect training speed and quality?  
Higher mask ratios increase the number of predictions per batch, improving sample efficiency, but they also make the task harder and can degrade representation quality. Empirically 15 %–20 % works well for BERT‑style MLM; denoising models often mask longer spans at 30 %–40 % token coverage.

### Why do encoder‑decoder denoising models need two separate attention masks?  
The encoder attends bidirectionally to the corrupted input, while the decoder must attend causally to its own generated tokens and cross‑attend to the encoder output. Separate masks enforce the correct information flow and prevent leakage of future decoder tokens.

### Does the choice of tokenisation strategy impact the pre‑training objective?  
Yes. Subword tokenisers (e.g., BPE, SentencePiece) produce longer sequences, increasing the number of prediction steps for CLM. For MLM, longer sequences mean more maskable positions, which can affect the optimal mask ratio. See [Tokenisation strategies in LLMs](/library/concepts/tokenisation-strategies-in-llms/).  

---  

Understanding these objectives, their loss formulations, and practical trade‑offs is essential for designing efficient LLM pre‑training pipelines and for answering interview questions with confidence.
