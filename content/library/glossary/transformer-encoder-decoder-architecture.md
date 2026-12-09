---
title: Transformer encoder‑decoder architecture
description: Understand the Transformer encoder‑decoder architecture, its key components like multi‑head attention and positional encoding, and why it is a staple...
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
A Transformer encoder‑decoder architecture is a neural network design that processes input sequences with self‑attention layers in the encoder and cross‑attention layers in the decoder, enabling parallel computation and state‑of‑the‑art performance on tasks such as translation and summarisation.  

## Explanation  
The encoder maps an input sequence \((x_1,\dots,x_n)\) into a sequence of hidden states \((h_1,\dots,h_n)\) using stacked self‑attention blocks. In each block, a query, key, and value matrix are derived from the input:  
`Q = XW_Q, K = XW_K, V = XW_V`.  
Attention scores are computed as `softmax(QK^T / sqrt(d_k))`, and the output is a weighted sum of `V`. Multi‑head attention splits these matrices into `h` heads, each with dimension `d_k = d_model / h`, and concatenates the results:  
`MultiHead(Q,K,V) = Concat(head_1,…,head_h) @ W_O`.  

The decoder receives the encoder output and the previously generated tokens. Its first sub‑layer is masked self‑attention, preventing a token from attending to future positions: `mask = lower_triangular(1)`. The second sub‑layer is cross‑attention, where queries come from the decoder and keys/values from the encoder: `softmax(Q_d K_e^T / sqrt(d_k)) @ V_e`. A final feed‑forward network with ReLU activation is applied to each position.  

Positional encoding injects sequence order into the model. The most common form is sinusoidal:  
`PE_{(pos,2i)} = sin(pos / 10000^{2i/d_model})`  
`PE_{(pos,2i+1)} = cos(pos / 10000^{2i/d_model})`.  
These vectors are added to the input embeddings before the first encoder layer.  

## Example  
Consider a toy sentence “I love AI” with `d_model=4` and a single head.  
```python
import numpy as np
X = np.array([[1,0,0,1],  # I
              [0,1,0,0],  # love
              [0,0,1,0]]) # AI
W_Q = W_K = W_V = np.eye(4)
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
scores = Q @ K.T / np.sqrt(4)
attn = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
output = attn @ V
print(output)
```
The `attn` matrix shows how each word attends to all others, and `output` contains the attended representations that the decoder will use.  

## Why it matters in interviews  
Transformers dominate NLP and are increasingly used in vision and multimodal tasks, so interviewers test understanding of attention mechanics, scaling, and training tricks. Candidates must explain why self‑attention allows parallelism, how positional encoding compensates for the lack of recurrence, and what trade‑offs arise when increasing model depth or head count.  

## Related terms  
- **Self‑attention** – queries, keys, and values all come from the same sequence.  
- **Cross‑attention** – queries from the decoder attend to encoder keys/values.  
- **Positional encoding** – injects token order information into embeddings.  
- **Feed‑forward network** – position‑wise MLP applied after attention.  
- **Layer normalisation** – stabilises training by normalising across hidden units.  
- **Masking** – prevents future tokens from influencing current predictions.  

## Frequently asked questions  
### What is the advantage of multi‑head attention over single‑head?  
Multiple heads allow the model to capture different representation subspaces and relationships simultaneously, improving expressiveness without increasing parameter count dramatically.  

### How does the Transformer handle long sequences?  
Positional encodings remain fixed, so the model can, in principle, attend over any length. In practice, memory and computation grow quadratically with sequence length; techniques like sparse attention or linearised transformers mitigate this.  

### Why is masking necessary in the decoder?  
Masking ensures that predictions for position `i` depend only on positions `< i`, preserving the autoregressive property required for sequence generation.
