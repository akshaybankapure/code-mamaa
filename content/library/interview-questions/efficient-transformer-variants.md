---
title: Efficient Transformer Variants (e.g., Performer, Longformer)
description: Learn interview‑ready questions and model answers on efficient Transformer variants like Performer and Longformer, focusing on reducing quadratic attention...
track: llm-genai
updated: 2026-12-26
review: flagged
---
Efficient attention mechanisms are common topics for senior ML engineer, LLM researcher, and inference‑optimisation roles. Candidates may be probed on theory, implementation trade‑offs, and system‑level debugging. Use this page to rehearse concise answers, anticipate follow‑ups, and spot red‑flags before the interview.  

## What interviewers are looking for  

- Clear articulation of why standard self‑attention is O(N²) and its practical limits.  
- Understanding of the core ideas behind Performer (random feature attention) and Longformer (sliding‑window + global tokens).  
- Ability to compare memory‑, compute‑, and accuracy trade‑offs of sparse/linear attention.  
- Experience debugging attention‑mask bugs, KV‑cache interactions, and numerical stability issues.  
- Design sense for choosing or hybridising efficient attention for a given sequence length, hardware, and latency budget.  

## Interview questions and answers  

### 1. Why does vanilla self‑attention have quadratic complexity, and what practical problems does this cause?  
**Answer:** In self‑attention each token computes a dot product with every other token, producing an N × N similarity matrix; both the matrix construction and the softmax are O(N²) in time and memory. For long sequences (e.g., >4 k tokens) this exceeds GPU memory limits and leads to latency that scales poorly, making real‑time generation or processing of long documents infeasible.  

**Follow-up:** How does the KV cache used during inference affect this complexity?  

### 2. Explain the main idea of the Performer’s “linear attention” and how it approximates the softmax kernel.  
**Answer:** Performer replaces the softmax kernel `exp(q·kᵀ)` with a positive‑definite random feature map φ such that `exp(q·kᵀ) ≈ φ(q)·φ(k)ᵀ`. Because φ(q) and φ(k) are vectors of fixed dimension r, the attention sum can be reordered as `φ(q)·(∑_k φ(k)ᵀv_k)`, yielding O(N r) time and O(N r) memory, i.e., linear in sequence length. The approximation error decreases with larger r and with orthogonal random projections.  

**Follow-up:** What are common failure modes when r is too small?  

### 3. Describe Longformer’s attention pattern and how it achieves O(N) complexity.  
**Answer:** Longformer combines a local sliding‑window attention (each token attends to w tokens on each side) with a small set of global tokens that attend to all positions and are attended by all. The windowed part costs O(N w) and the global part costs O(N g) where g ≪ N, so overall complexity is linear. This pattern preserves locality for language modeling while allowing occasional long‑range interactions needed for tasks like QA.  

**Follow-up:** How would you modify the pattern for a document‑level summarisation task?  

### 4. Compare Performer and Longformer in terms of accuracy‑efficiency trade‑offs on typical language modeling benchmarks.  
**Answer:** Performer’s kernel approximation introduces bias that can degrade perplexity on tasks requiring precise token‑to‑token dependencies, especially with small projection dimension. Longformer’s deterministic sparse pattern retains exact softmax within the window, often yielding perplexities close to the full model for moderate lengths, while still offering linear scaling. Empirically, Longformer tends to outperform Performer on downstream QA and classification, whereas Performer may be preferable when extreme length (≥100 k) is required and some accuracy loss is acceptable.  

**Follow-up:** Which variant would you choose for a 32 k token document retrieval system and why?  

### 5. How does the choice of positional encoding interact with sparse attention mechanisms?  
**Answer:** Sparse patterns break the assumption that every token can directly attend to every other token, so absolute positional encodings (e.g., sinusoidal) may not provide enough relative information for distant tokens. Longformer often uses learned absolute embeddings combined with a “global attention” token to convey document‑level position. Performer can pair the random feature map with rotary embeddings (RoPE) that encode relative positions directly into q/k vectors, preserving distance information even when attention is approximated.  

**Follow-up:** What issues arise if you keep the original sinusoidal encoding unchanged in a sliding‑window model?  

### 6. A model using Longformer shows occasional “attention leakage” where a global token attends to padding tokens. How would you debug it?  
**Answer:** First verify the attention mask passed to the model: ensure padding positions are set to `-inf` before softmax. In Longformer, global attention masks are separate from the sliding‑window mask, so confirm both are correctly combined. Print the attention scores for a failing batch to see non‑zero values on padding indices. If the mask is correct, check whether the KV cache is being reused across batches without clearing padding entries, which can re‑introduce stale attention weights.  

**Follow-up:** How would you modify the inference pipeline to prevent stale KV entries from affecting subsequent prompts?  

### 7. Implement a simple linear‑attention layer using random feature maps in PyTorch.  
**Answer:**  
```python
import torch, math

class PerformerLinearAttention(torch.nn.Module):
    def __init__(self, dim, proj_dim=64):
        super().__init__()
        self.w_q = torch.nn.Linear(dim, proj_dim, bias=False)
        self.w_k = torch.nn.Linear(dim, proj_dim, bias=False)
        self.w_v = torch.nn.Linear(dim, dim, bias=False)
        self.proj_dim = proj_dim

    def _phi(self, x):
        # orthogonal random matrix for stable features
        w = torch.randn(self.proj_dim, x.shape[-1], device=x.device)
        return torch.exp(- (x**2).sum(-1, keepdim=True) / 2) * torch.cos(x @ w.T)

    def forward(self, x):
        q = self._phi(self.w_q(x))          # (B, N, r)
        k = self._phi(self.w_k(x))          # (B, N, r)
        v = self.w_v(x)                     # (B, N, D)

        # compute denominator: sum_k phi(k)
        denom = 1.0 / (q @ k.sum(dim=1).unsqueeze(-1) + 1e-6)   # (B, N, 1)

        # compute numerator: phi(q) * (phi(k)^T v)
        kv = (k.transpose(1, 2) @ v)       # (B, r, D)
        out = (q @ kv) * denom.squeeze(-1) # (B, N, D)
        return out
```  
The module runs in O(N r) time and approximates softmax attention.  

**Follow-up:** What practical steps would you take to improve numerical stability in this implementation?  

### 8. In a production inference service, you need to support sequences up to 64 k tokens with sub‑second latency. Which efficient attention variant(s) would you combine, and what additional system tricks would you employ?  
**Answer:** I would choose Performer with a projection dimension that balances error and speed, complemented by a small set of learned global tokens to capture document‑level cues. To meet latency, I would enable KV‑cache reuse across generation steps, batch multiple requests with similar lengths, and apply mixed‑precision (fp16) with kernel fusion. Additionally, I would shard the attention computation across GPUs using pipeline parallelism and pre‑allocate contiguous memory buffers to avoid allocation overhead.  

**Follow-up:** How does mixed‑precision affect the random feature approximation error?  

### 9. Explain how sparse‑attention mechanisms relate to the broader category of “structured sparsity” and give two other examples besides Longformer.  
**Answer:** Structured sparsity imposes a deterministic pattern on the attention matrix (e.g., block‑diagonal, banded) to reduce computation while preserving useful inductive biases. Longformer’s sliding‑window is a banded pattern with occasional global rows/columns. Other examples are BigBird, which combines random, global, and sliding‑window blocks, and the Reformer, which uses locality‑sensitive hashing to group similar queries, yielding a block‑sparse pattern. All aim for O(N) or O(N log N) complexity with provable approximation guarantees.  

**Follow-up:** What are the trade‑offs between deterministic and data‑dependent sparsity patterns?  

### 10. A researcher claims that increasing the window size in Longformer from 256 to 1024 improves perplexity but doubles memory usage. How would you evaluate whether this trade‑off is worthwhile for a downstream task?  
**Answer:** I would run a controlled experiment: fine‑tune the same base model with both window sizes on a validation set, then measure task‑specific metrics (e.g., F1 for QA) and inference latency on target hardware. Plotting performance gain versus memory increase reveals diminishing returns. If the downstream metric improves by less than 1 % while memory doubles, the larger window is likely unjustified. Additionally, I would check whether the extra context is actually used by inspecting attention heatmaps.  

**Follow-up:** Could you achieve similar gains with a hybrid approach, and what would that look like?  

### 11. How does the KV cache interact with linear attention mechanisms like Performer during generation?  
**Answer:** In standard softmax attention, the KV cache stores exact key and value vectors for each past token, allowing O(1) per‑step updates. Performer’s kernel factorisation also permits caching of the summed transformed keys `S = ∑_i φ(k_i)·v_i` and the transformed key sum `Z = ∑_i φ(k_i)`. At each generation step we update `S` and `Z` with the new token’s φ(k) and φ(k)·v, then compute the output as `φ(q)·S / (φ(q)·Z)`. This keeps the per‑step cost O(r) and memory O(r), preserving linear scaling.  

**Follow-up:** What numerical issues might arise when Z becomes very small, and how would you mitigate them?  

### 12. Design a hybrid attention layer that uses a sliding window for most tokens but switches to Performer’s linear attention for tokens beyond a certain distance. Outline the algorithm.  
**Answer:** For each token i:  
1. Compute local attention over tokens `[i‑w, i+w]` using standard softmax (cost O(w)).  
2. For tokens farther than w, compute φ(q_i) and maintain a global accumulator `G = ∑_{j:|j‑i|>w} φ(k_j)·v_j` and `Z = ∑_{j:|j‑i|>w} φ(k_j)`.  
3. The final output is `softmax_local + φ(q_i)·G / (φ(q_i)·Z)`.  
Implementation can reuse the same random feature projection for all distant tokens, updating G and Z incrementally as the sequence grows. This yields O(N w + N r) time, where r is the projection dimension, and retains exact local interactions.  

**Follow-up:** How would you train this hybrid layer to avoid double‑counting contributions from overlapping windows?  

### 13. What are the main limitations of random‑feature‑based linear attention, and how do recent papers attempt to address them?  
**Answer:** Limitations include approximation bias that grows with sequence length, sensitivity to the choice of projection dimension, and potential loss of sharp attention peaks needed for tasks like coreference. Recent work introduces orthogonal or structured random matrices to reduce variance, adaptive feature dimensions that grow with sequence length, and hybrid schemes that retain exact softmax for a subset of queries (e.g., top‑k). Some methods also incorporate a learnable scaling factor to correct systematic under‑estimation of attention scores.  

**Follow-up:** Which of these mitigations would you prioritize for a latency‑critical chatbot?  

### 14. How does the choice of tokenisation strategy affect the effectiveness of efficient attention mechanisms?  
**Answer:** Tokenisers that produce longer token sequences (e.g., character‑level) exacerbate quadratic costs, making efficient attention more beneficial. Conversely, subword tokenisers (BPE, SentencePiece) reduce N, potentially narrowing the performance gap between full and sparse attention. However, longer tokens can increase the semantic distance between neighboring positions, reducing the usefulness of local windows. When using a sliding‑window model, aligning window size with average token span (e.g., 4‑5 subwords per word) helps preserve meaningful locality.  

**Follow-up:** Would you adjust the window size if you switched from BPE to a byte‑level tokenizer?  

### 15. Compare the impact on training stability when using Performer versus Longformer, especially regarding gradient flow through the attention matrix.  
**Answer:** Performer’s random feature mapping introduces additional non‑linearities; gradients flow through φ, which can suffer from vanishing or exploding values if the projection dimension is small or the input norm is large. Careful scaling (e.g., normalising queries/keys) and adding a small epsilon to denominators are common fixes. Longformer retains the standard softmax gradient within the window, so its training dynamics are similar to the original Transformer, with the only instability arising from sparse mask mis‑specification. Consequently, Longformer generally converges more reliably out‑of‑the‑box.  

**Follow-up:** What learning‑rate schedule adjustments might you make for Performer to improve convergence?  

## Red flags in answers  

- Claiming that Performer “exactly reproduces” softmax attention – the approximation is never exact.  
- Saying “sparse attention always reduces memory” without mentioning the need for additional mask handling or possible overhead from irregular memory access.  
- Ignoring positional encoding issues; assuming sinusoidal embeddings work unchanged with any sparse pattern.  
- Providing vague numbers (“much faster”, “slightly worse”) without relating them to sequence length or projection dimension.  
- Overlooking KV‑cache interactions, especially for linear attention where the cache differs from standard softmax.  
- Suggesting to increase window size indefinitely without discussing diminishing returns or hardware limits.  
- Confusing global tokens with learned CLS tokens; mixing up their roles in Longformer.  
- Failing to mention numerical stability (e.g., division by near‑zero denominators) in random‑feature implementations.
