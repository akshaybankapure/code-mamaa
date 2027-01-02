---
title: Model Compression via Structured Pruning
description: Learn how structured pruning removes whole channels or attention heads from transformers, the importance criteria, and its impact on latency and accuracy.
track: ml-system-design
updated: 2026-12-17
review: flagged
---
Structured pruning compresses a neural network by deleting entire structural units—such as convolutional channels, feed‑forward dimensions, or transformer heads—rather than individual weights. By eliminating these coarse‑grained components the model’s memory footprint shrinks, matrix multiplications become smaller, and hardware‑level latency improves, while preserving most of the original predictive power.

## Intuition  

Think of a transformer as a collection of parallel experts. Each attention head attends to a different sub‑space, and each feed‑forward hidden dimension processes a distinct feature. During training many of these experts learn redundant or low‑impact behaviours. If a head consistently produces near‑zero attention scores or a channel’s activations have tiny magnitude, its contribution to the final output is negligible. Removing such experts reduces the amount of work the accelerator must perform, much like closing an idle lane on a highway reduces congestion without affecting overall traffic flow.

Structured pruning differs from unstructured weight pruning, which zeros out scattered connections. Unstructured sparsity requires special kernels or hardware to realise speed gains, whereas structured sparsity aligns with existing dense linear algebra libraries (BLAS, cuBLAS) and therefore yields immediate latency reductions on commodity GPUs and CPUs.

## How it works  

1. **Choose a pruning granularity**  
   * Convolutional networks: whole output channels (filters).  
   * Transformers:  
     - Attention heads (the `num_heads` dimension).  
     - Feed‑forward intermediate dimensions (`d_ff`).  
     - Layer‑norm scaling parameters (optional).  

2. **Define an importance metric** for each structural unit. Common choices:  

   * **Magnitude‑based**: `score_i = ||W_i||_F` where `W_i` is the weight tensor of unit *i*. Larger Frobenius norm indicates higher contribution.  
   * **Activation‑based**: `score_i = mean(|A_i|)` where `A_i` are the activations collected over a calibration dataset.  
   * **Gradient‑based** (e.g., Taylor expansion): `score_i = |∂L/∂W_i · W_i|` approximates the loss change if the unit were removed.  

3. **Rank units** by their scores and select a pruning fraction `p` (e.g., 30 %).  

4. **Mask and remove**:  
   * For a convolutional channel, delete the corresponding slice from the weight tensor and the bias vector, then adjust the input‑channel dimension of the next layer.  
   * For a transformer head, delete the slice `W_Q[:, :, h]`, `W_K[:, :, h]`, `W_V[:, :, h]` and the corresponding output projection slice, then reduce `num_heads`.  
   * For a feed‑forward dimension, remove the column in the first linear layer and the row in the second linear layer.  

5. **Fine‑tune** the pruned model for a few epochs on the original task to recover any lost accuracy. The fine‑tuning loss typically stabilises after 1–3 % of the original training steps.

### Key formulas  

*Magnitude score* (per channel or head):  

```
score_i = sqrt( sum_j W_i[j]**2 )
```

*Activation score* (per head):  

```
score_h = mean( |softmax(Q_h K_h^T / sqrt(d_k)) * V_h| )
```

*Taylor first‑order estimate* (per unit):  

```
ΔL_i ≈ - (∂L/∂W_i) · W_i
score_i = |ΔL_i|
```

The pruning mask `M_i` is binary: `M_i = 0` if `score_i` falls below the pruning threshold, otherwise `1`. The pruned weight tensor is `W'_i = M_i * W_i`. After removal, the model’s effective parameter count becomes  

```
N'_params = N_params - sum_i (M_i == 0) * size_of_unit_i
```

## Worked example  

Suppose we have a BERT‑base layer with `num_heads = 12` and each head dimension `d_h = 64`. We want to prune 25 % of the heads using an activation‑based score.

```python
import torch, torch.nn as nn

# dummy BERT layer (simplified)
class SimpleBertLayer(nn.Module):
    def __init__(self, d_model=768, n_head=12):
        super().__init__()
        self.n_head = n_head
        self.d_h = d_model // n_head
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.d_h)
        q, k, v = qkv.unbind(dim=2)          # (B,T,head,dim)
        attn = (q @ k.transpose(-2, -1)) / (self.d_h**0.5)
        attn = attn.softmax(dim=-1)
        context = (attn @ v).reshape(B, T, D)
        return self.out(context)

layer = SimpleBertLayer()
x = torch.randn(8, 128, 768)               # batch, seq, dim
layer.eval()

# collect average attention weights per head
with torch.no_grad():
    qkv = layer.qkv(x).reshape(8, 128, 3, 12, 64)
    q, k, v = qkv.unbind(dim=2)
    attn = (q @ k.transpose(-2, -1)) / (64**0.5)
    attn = attn.softmax(dim=-1)            # (8,12,128,128)
    head_score = attn.mean(dim=(0, 2, 3))   # average over batch and tokens

# prune 3 heads with lowest score
num_prune = 3
prune_idx = head_score.topk(num_prune, largest=False).indices.tolist()

# build new layer without those heads
def prune_heads(layer, prune_idx):
    keep = [i for i in range(layer.n_head) if i not in prune_idx]
    new_n = len(keep)
    new_layer = SimpleBertLayer(d_model=768, n_head=new_n)

    # copy retained slices
    for src, dst in zip(keep, range(new_n)):
        new_layer.qkv.weight.data[:, src*64:(src+1)*64] = layer.qkv.weight.data[:, src*64:(src+1)*64]
        new_layer.qkv.weight.data[:, (src+12)*64:(src+13)*64] = layer.qkv.weight.data[:, (src+12)*64:(src+13)*64]
        new_layer.qkv.weight.data[:, (src+24)*64:(src+25)*64] = layer.qkv.weight.data[:, (src+24)*64:(src+25)*64]
        new_layer.out.weight.data[:, src*64:(src+1)*64] = layer.out.weight.data[:, src*64:(src+1)*64]

    new_layer.n_head = new_n
    return new_layer

pruned_layer = prune_heads(layer, prune_idx)
print('Original heads:', layer.n_head, 'Pruned heads:', pruned_layer.n_head)
```

Running the script shows the head count drop from 12 to 9, a ~25 % reduction in the attention matrix size (`9 * 64` vs `12 * 64`). After a short fine‑tuning run (e.g., 2 % of the original epochs) the validation accuracy typically falls by less than 1 % for BERT‑base on GLUE tasks.

## When to use it and trade‑offs  

| Scenario                              | Benefits of structured pruning                              | Risks / trade‑offs                                          |
|--------------------------------------|-------------------------------------------------------------|-------------------------------------------------------------|
| Latency‑critical inference on CPU/GPU | Direct reduction in matrix dimensions → lower FLOPs, memory bandwidth, and cache pressure | May require fine‑tuning; accuracy loss grows with aggressive pruning |
| Edge devices with strict memory caps | Parameter count drops proportionally to pruned units       | Limited head count may hurt model’s ability to capture diverse attention patterns |
| Multi‑tenant serving (high QPS)       | Smaller model fits more instances per GPU, improving throughput | Additional engineering to manage versioned pruned models |
| Research prototyping of new architectures | Provides a quick baseline for “what if we had fewer heads?” | Pruned model may not reflect the same training dynamics as a model trained from scratch with fewer heads |

Structured pruning is most effective when the original model is over‑parameterised relative to the data, which is common for large language models trained on massive corpora. If the model is already near the performance ceiling, pruning can quickly erode accuracy.

## Common mistakes  

1. **Pruning before any calibration** – applying magnitude scores on randomly initialised weights yields meaningless rankings. Always collect statistics on a representative dataset.  
2. **Removing heads indiscriminately** – some heads specialise in positional or syntactic cues; eliminating them can disproportionately harm downstream tasks. Visualising head attention patterns helps avoid this.  
3. **Skipping fine‑tuning** – a pruned model left at its pre‑fine‑tune state often shows a sudden accuracy drop; even a few epochs of learning rate‑scaled training are essential.  
4. **Assuming unstructured sparsity will give the same speedup** – without hardware support, unstructured pruning rarely improves latency, only model size.  
5. **Changing batch size after pruning** – smaller models may allow larger batches, but forgetting to re‑benchmark can hide latency regressions caused by sub‑optimal kernel launches.

## How interviewers test this  

*Typical question*: “Explain structured pruning for transformers. How would you decide which heads to remove, and what impact does it have on inference latency?”  

A strong answer should:  

1. Define structured pruning and contrast it with unstructured weight pruning.  
2. List common granularity choices (heads, feed‑forward dimensions, channels).  
3. Describe at least two importance metrics (e.g., magnitude, activation mean, Taylor).  
4. Outline the pruning pipeline: metric collection → ranking → mask → removal → fine‑tune.  
5. Quantify latency benefit: reduction in matrix size leads to roughly linear FLOP decrease; cite that a 30 % head prune cuts attention FLOPs by ~30 % and often yields 15–25 % wall‑clock speedup on GPUs.  
6. Mention trade‑offs: possible accuracy loss, need for calibration data, and the importance of fine‑tuning.

*Follow‑up probes*:  

- “How would you prune a model that must run on a CPU without BLAS acceleration?” – Expect discussion of larger granularity (entire layers) or combining pruning with quantisation ([Quantised Inference for Large Language Models](/library/concepts/quantised-inference-large-language-models/)).  
- “Can you prune dynamically at inference time?” – Reference dynamic DNN pruning concepts and explain why static structured pruning is usually preferred for predictable latency.  
- “What if the model is a sparse transformer architecture?” – Point out that sparsity already reduces attention cost, but structured pruning can still remove whole sparse blocks for further speedup.

## Frequently asked questions  

### How does structured pruning differ from knowledge‑distillation?  
Both aim to produce a smaller model, but pruning removes parts of the original network directly, preserving its architecture, whereas distillation trains a separate, often shallower student model to mimic the teacher’s outputs.

### Is magnitude the best importance metric?  
Magnitude is simple and works well for convolutional channels, but for attention heads activation‑based or gradient‑based scores often correlate better with downstream performance because they capture data‑dependent usefulness.

### Can I prune after quantisation?  
Yes. Quantisation reduces per‑weight storage and compute precision, while pruning reduces dimensionality. Applying pruning first, then quantising, usually yields the smallest memory footprint.

### Does pruning affect model calibration?  
Removing units can shift the logits distribution, potentially degrading probability calibration. Re‑calibrating with temperature scaling after fine‑tuning mitigates this issue.

### How many heads can I safely prune from BERT‑large?  
Empirical studies show that pruning up to 40 % of heads, followed by 2–3 % of original training steps of fine‑tuning, retains within 1 % of the baseline GLUE score. The exact safe fraction varies per downstream task.  

---  

Understanding structured pruning equips you to design latency‑aware transformer deployments, balance accuracy against resource constraints, and discuss realistic optimisation pathways in system‑design interviews.
