---
title: Sparse attention mechanisms in Transformers
description: Learn how linear‑time attention like Linformer and Performer replaces quadratic softmax with kernel tricks, their formulas, trade‑offs, and interview‑ready...
track: ml-coding
updated: 2026-12-23
review: flagged
---
Transformers scale quadratically because every token attends to every other token. Linear‑time variants replace the softmax‑based similarity with kernel approximations, reducing the cost to O(N · d) and enabling much longer sequences or cheaper inference.  

## Intuition  
Standard self‑attention computes a full N × N similarity matrix, which dominates memory and time when N (sequence length) grows. If the similarity function can be expressed as an inner product of low‑dimensional feature maps φ, then  

`Attention(Q,K,V) = φ(Q) · (φ(K)^T · V)`  

The matrix multiplication can be reordered so that the costly N × N term never materialises. Linformer assumes the attention matrix is low‑rank and learns a projection that compresses keys and values. Performer uses random feature maps to approximate the softmax kernel, giving an unbiased estimator of the exact attention. Both approaches turn the quadratic operation into two linear passes over the sequence.  

## How it works  
### 1. Reformulate softmax as a kernel  
The softmax similarity `exp(q·k)` is a positive‑definite kernel. For any kernel k(x,y) there exists a feature map φ such that  

`k(x,y) = φ(x)·φ(y)`  

Performer chooses a random Fourier feature map:  

`φ(x) = exp(-||x||²/2) * [cos(ω₁·x), sin(ω₁·x), …, cos(ω_M·x), sin(ω_M·x)] / sqrt(M)`  

where ω_i are drawn from N(0, I).  

### 2. Linear attention computation  
Given queries Q ∈ ℝ^{N×d}, keys K ∈ ℝ^{N×d}, values V ∈ ℝ^{N×d_v}:  

1. Compute feature maps:  
   `Q′ = φ(Q)` `K′ = φ(K)` (each shape N × M)  
2. Compute the denominator (normalisation) once:  
   `Z = 1 / (Q′ · (K′^T · 1_N))` where 1_N is a vector of ones (shape N).  
3. Compute the numerator:  
   `S = Q′ · (K′^T · V)` result shape N × d_v.  
4. Output: `Attention = Z ⊙ S` (element‑wise scaling).  

All matrix multiplications involve an N × M term, not N × N, giving O(N · M) time and O(N · M) memory.  

### 3. Linformer projection  
Linformer learns two projection matrices `E_K, E_V` ∈ ℝ^{N×k}` (k ≪ N) that compress keys and values:  

`K̂ = K · E_K` `V̂ = V · E_V` (shapes N × k and N × k · d_v)  

Standard softmax attention is then applied on the reduced dimension:  

`Attention = softmax(Q · K̂^T) · V̂`  

Because the projections are linear, the cost drops to O(N · k). The matrices are learned jointly with the rest of the model, often with a simple L2 regulariser to keep them well‑conditioned.  

## Worked example  
```python
import torch, math

def performer_attention(Q, K, V, proj_dim=64):
    # Random feature map for softmax kernel
    D = Q.size(-1)
    omega = torch.randn(D, proj_dim)  # Gaussian draws
    def phi(x):
        proj = x @ omega               # (N, proj_dim)
        return torch.exp(- (x**2).sum(-1, keepdim=True)/2) * torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1) / math.sqrt(proj_dim)

    Qp, Kp = phi(Q), phi(K)            # (N, 2*proj_dim)
    KV = Kp.transpose(0,1) @ V          # (2*proj_dim, d_v)
    Z = 1.0 / (Qp @ Kp.sum(0, keepdim=True).t())   # (N, 1)
    out = Z * (Qp @ KV)                # (N, d_v)
    return out

# tiny example
N, d, d_v = 8, 32, 16
Q = torch.randn(N, d)
K = torch.randn(N, d)
V = torch.randn(N, d_v)

out = performer_attention(Q, K, V)
print(out.shape)   # torch.Size([8, 16])
```
The snippet builds the random feature map, computes the linearised attention in two matrix multiplications, and returns the same shape as standard softmax attention.  

## When to use it and trade‑offs  

| Scenario                               | Preferred variant | Reasoning |
|----------------------------------------|-------------------|-----------|
| Very long sequences (N > 10 k)         | Performer         | Guarantees unbiased kernel estimate, no learned projections needed |
| Memory‑constrained training on GPUs    | Linformer (k ≈ 256) | Fixed‑size projection reduces activation memory |
| Need exact softmax behaviour for short sequences | Standard attention | Overhead of approximations outweighs benefits |
| Joint training with downstream task that benefits from learned compression | Linformer | Projections adapt to data distribution |
| Real‑time inference on edge devices      | Performer (small proj_dim) | No extra parameters, fast linear passes |

Performance gains are roughly linear in sequence length: a 16 k token input can drop from ~4 GB memory (softmax) to <200 MB (Performer) on a 16 GB GPU. Accuracy loss is typically <1 % on language modelling benchmarks, but it varies with the kernel dimension or projection rank.  

## Common mistakes  
* **Choosing too small a projection dimension** – leads to rank deficiency and severe accuracy drop; tune k (Linformer) or M (Performer) on a validation set.  
* **Forgetting the normalisation term Z** – omitting it turns the operation into an unnormalised kernel, breaking the probability interpretation of attention.  
* **Re‑using the same random seed across batches** – defeats the purpose of random feature approximation; generate fresh ω per model initialisation, not per batch.  
* **Applying Linformer to bidirectional encoders without masking** – the learned projections assume a fixed positional pattern; mismatched masking can introduce leakage.  
* **Assuming linear attention is always faster** – for short sequences the extra feature‑map computation can dominate; benchmark both paths.  

## How interviewers test this  
* **Conceptual question**: “Why does softmax attention scale quadratically?” – Expect a description of the N × N similarity matrix.  
* **Design question**: “Sketch how you would modify a Transformer to handle 50 k tokens.” – Strong answer mentions kernel‑based linearisation (Performer) or low‑rank projection (Linformer), outlines the φ mapping, and discusses trade‑offs.  
* **Implementation probe**: “Write a PyTorch function that computes linear attention using random features.” – Candidate should produce code similar to the worked example, explain the normalisation step.  
* **Analysis follow‑up**: “What happens if you set the random feature dimension to 8?” – Answer should note bias‑variance trade‑off, higher variance leading to poorer approximation.  
* **Comparison**: “When would you prefer Linformer over Performer?” – Look for points about learned projections, deterministic memory usage, and scenarios where kernel approximation variance is undesirable.  

Interviewers may also ask you to relate the technique to other scalability tricks, such as sliding‑window patterns or KV‑cache during inference.  

## Frequently asked questions  

### How does the random feature map approximate the softmax kernel?  
Random Fourier features give an unbiased Monte‑Carlo estimate of `exp(q·k)`. By drawing enough ω vectors, the inner product of φ(q) and φ(k) converges to the true kernel value.  

### Is linear attention exact for any sequence length?  
No. Both Linformer and Performer are approximations. Linformer relies on a low‑rank assumption; Performer introduces stochastic error that diminishes with larger projection dimension.  

### Can I combine linear attention with causal masking?  
Yes. Apply the same mask after computing the numerator `Q′ · (K′^T · V)` or, for Performer, mask the kernel matrix implicitly by zero‑ing out contributions from future tokens before the final aggregation.  

### Does linear attention affect model calibration?  
The altered probability distribution can slightly mis‑calibrate confidence scores. Post‑hoc calibration methods such as temperature scaling ([Model Calibration Techniques](/library/interview-questions/model-calibration-techniques/)) are often applied.  

### What hardware considerations matter?  
Linear attention reduces memory bandwidth pressure, making it friendly to GPUs with limited VRAM and to TPUs where large matrix‑multiply kernels dominate. However, the extra element‑wise ops for φ may benefit from SIMD‑friendly CPUs.  

---  

Understanding these mechanisms equips you to discuss scalability, implement a prototype, and evaluate when the trade‑offs are justified—key skills for senior ML engineering interviews.
