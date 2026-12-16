---
title: Gradient checkpointing for memory‑efficient training
description: Learn what gradient checkpointing is, why it matters for memory‑efficient deep learning, and how to implement it in PyTorch with trade‑offs and interview tips.
track: deep-learning
updated: 2026-12-12
review: passed
---
Training large neural networks often exhausts GPU memory because every intermediate activation must be stored for the backward pass. Gradient checkpointing reduces peak memory by recomputing selected activations during back‑propagation, trading extra compute for a larger batch size or deeper models.

## Intuition  

During a standard forward pass, each layer writes its output (the activation) to GPU memory. The backward pass then reads those saved tensors to compute gradients. If a model has *L* layers, the memory cost scales roughly with *L* × activation‑size. Gradient checkpointing observes that only a subset of activations are strictly needed at any moment. By deliberately discarding (not storing) some intermediate results and later recomputing them on demand, the memory footprint can be reduced roughly to the number of checkpoints rather than the total number of layers. The idea mirrors the classic space‑time trade‑off in algorithms: you spend more CPU cycles to avoid using more RAM.

Think of a deep residual network as a long chain of blocks. If you keep every block’s output, you can back‑propagate instantly. If you keep only the output of every *k*‑th block, you must re‑run the forward computation for the *k‑1* blocks between checkpoints when their gradients are needed. The overall compute overhead is about *k‑1* × re‑execution cost, while memory drops by a factor of *k*.

## How it works  

1. **Select checkpoint locations** – Typically at layer boundaries, after a residual block, or at the start of a transformer encoder layer.  
2. **Forward pass with checkpointing**  
   * For each segment between two checkpoints, run the forward computation **without** storing intermediate activations (PyTorch’s `torch.utils.checkpoint.checkpoint` does this automatically).  
   * At the checkpoint boundary, store the output tensor; this is the only activation kept for that segment.  
3. **Backward pass**  
   * When gradients for a segment are required, retrieve the stored checkpoint output.  
   * Re‑run the forward computation of that segment **with gradient tracking enabled** to recreate the discarded activations.  
   * Compute local gradients and propagate them backward to the previous checkpoint.  
4. **Key formula** – Peak memory *M* ≈ *C*·*A* + *P* + *B*, where *C* is the number of checkpoints, *A* the activation size per checkpoint, *P* the total parameter size, and *B* any additional buffers (optimizer state, etc.). Without checkpointing, *C* = *L*.  
5. **Compute overhead** – Total FLOPs become `F_original × (1 + (k‑1)/k)`, where *k* = *L* / *C* (average segment length). The overhead approaches 2× when checkpoints are placed only at the model input and output.

In PyTorch the core API is:

```python
from torch.utils.checkpoint import checkpoint

def segment(x):
    # any sub‑graph of the model
    return layer2(layer1(x))

output = checkpoint(segment, input_tensor)
```

`checkpoint` runs `segment` once during the forward pass (storing only its output) and re‑executes it during the backward pass.

## Worked example  

Suppose a transformer encoder with 12 identical layers, each producing a tensor of shape `(batch, seq_len, hidden) = (32, 128, 768)`. One activation occupies `32*128*768*4 ≈ 12 MiB`. Storing all 12 layers needs about `12 MiB × 12 ≈ 144 MiB` just for activations.

We decide to checkpoint every 3 layers, i.e., 4 checkpoints.

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class SimpleTransformer(nn.Module):
    def __init__(self, hidden=768, n_layers=12):
        super().__init__()
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=hidden,
                                                                nhead=12)
                                    for _ in range(n_layers)])

    def forward(self, x):
        # checkpoint every 3 layers
        for i in range(0, len(self.layers), 3):
            segment = nn.Sequential(*self.layers[i:i+3])
            x = checkpoint(segment, x)   # only the output of the segment is saved
        return x

model = SimpleTransformer()
inp = torch.randn(32, 128, 768, requires_grad=True)

out = model(inp)
loss = out.norm()
loss.backward()
```

Memory impact: only 4 checkpoint tensors (`4 × 12 MiB = 48 MiB`) plus parameters. The backward pass re‑executes each 3‑layer segment once, adding roughly **1 × the forward compute for those layers** (≈2× total compute for the segment). In practice the wall‑time increase is 30‑50 % on a modern GPU, while the saved memory often enables a batch size 2‑3× larger.

## When to use it and trade‑offs  

| Scenario | Benefits of checkpointing | Cost |
|----------|---------------------------|------|
| Very deep models (e.g., >50 layers) where batch size is memory‑bound | Enables larger batches, improves statistical efficiency | 1.5‑2× extra compute, longer epoch time |
| Transformer training with long sequences (seq_len > 512) | Reduces activation memory proportional to sequence length | Re‑computes attention matrices, which are already expensive |
| Limited GPU memory (e.g., 8 GiB) but ample CPU RAM | Allows training state‑of‑the‑art architectures on modest hardware | May increase CPU‑GPU data movement if checkpoints are stored on CPU |
| Mixed‑precision training already in use | Checkpointing works seamlessly; memory savings compound with FP16 | Slightly more FP16‑FP32 conversion overhead during recompute |
| Real‑time inference | Not applicable; checkpointing is a training‑time technique | – |

Choose checkpointing when the memory bottleneck prevents the desired batch size or model depth, and when the extra compute does not exceed the training budget.

## Common mistakes  

* **Checkpointing the whole model** – Passing the entire network to `checkpoint` defeats the purpose because the forward graph is executed twice without any saved intermediate, doubling compute with no memory gain.  
* **Using non‑deterministic layers inside a checkpoint** (e.g., dropout in training mode, stochastic depth) leads to mismatched activations between forward and recompute, corrupting gradients. **Disable or set such layers to evaluation mode** (or use deterministic variants) during checkpointed segments.  
* **Forgetting to set `requires_grad=True` on inputs** – The recomputed forward will not track gradients if the input tensor is detached, causing silent gradient loss.  
* **Mixing checkpointing with `torch.nn.DataParallel`** – `checkpoint` expects a single device context; using it across multiple GPUs can raise runtime errors. Prefer `torch.nn.parallel.DistributedDataParallel`.  
* **Over‑checkpointing** – Placing checkpoints every layer eliminates most memory savings while still incurring recompute overhead. Aim for segment lengths of 2‑5 layers for typical CNNs, 3‑6 for transformers.  

## How interviewers test this  

* **Conceptual question** – “Explain gradient checkpointing and why you would use it.” A strong answer defines the memory‑compute trade‑off, mentions recomputation of forward passes, and cites typical use cases (deep nets, long sequences).  
* **Implementation prompt** – “Show a PyTorch snippet that checkpoints every two layers of a ResNet‑50.” Expect the candidate to use `torch.utils.checkpoint.checkpoint` inside a loop, correctly handling `nn.Sequential` segments.  
* **Trade‑off discussion** – “What are the downsides of checkpointing?” Look for mention of increased FLOPs, longer training time, incompatibility with nondeterministic ops, and the need to balance segment size.  
* **Follow‑up scenario** – “Your model already uses mixed‑precision; does checkpointing still help?” A good answer notes that memory savings add to FP16 savings and that recompute works with autocast, but also warns about extra casting overhead.  
* **Debugging question** – “Gradients are zero after applying checkpointing. What could be wrong?” Expect answers about detached inputs, using dropout in training mode inside a checkpoint, or forgetting to return the output tensor from the checkpointed function.  

## Frequently asked questions  

### How does checkpointing differ from activation offloading?  
Activation offloading moves saved tensors to CPU memory and streams them back during back‑propagation, whereas checkpointing discards them entirely and recomputes them. Offloading adds host‑device transfer latency; checkpointing adds compute overhead but no extra data movement.

### Can I combine checkpointing with gradient accumulation?  
Yes. Gradient accumulation reduces the number of optimizer steps per batch, while checkpointing reduces per‑step memory. They are orthogonal; just ensure the accumulated gradients are not detached before the final optimizer step.

### Does checkpointing work with custom autograd Functions?  
It works as long as the custom function’s `forward` is pure (no side effects) and its `backward` correctly uses saved tensors. The checkpoint wrapper will call the `forward` twice, so any randomness must be deterministic or disabled.

### Is checkpointing compatible with `torch.compile` (torchdynamo)?  
Current implementations of `torch.compile` support checkpointing, but the compiler may inline the recompute graph, potentially reducing the intended memory savings. Verify with a small benchmark or disable compilation for checkpointed segments.

### How many checkpoints should I place in a transformer encoder?  
A common heuristic is one checkpoint per 3‑4 encoder layers, giving a segment length that balances memory reduction (≈25‑30 % of original activations) against a 30‑40 % compute increase. Adjust based on available GPU memory and training time budget.
