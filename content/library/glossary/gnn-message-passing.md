---
title: Graph neural network message‑passing mechanics
description: Learn how message‑passing in graph neural networks updates node states and drives link prediction, with formulas, examples and interview relevance.
track: ml-system-design
updated: 2026-12-12
review: passed
---
Graph neural network message‑passing is an iterative procedure where each node aggregates transformed representations from its neighbours to update its own hidden state. After \(T\) iterations, the final node embeddings capture multi‑hop neighbourhood information, enabling tasks such as link prediction.  

## Explanation  
In each layer \(t\) a node \(i\) receives a message from neighbour \(j\) via a learnable function \(M_t(h_i^{t-1}, h_j^{t-1}, e_{ij})\), where \(h\) denotes the node state and \(e_{ij}\) any edge feature. The messages are aggregated, commonly by sum or mean:  
\[
m_i^t = \sum_{j \in \mathcal{N}(i)} M_t(h_i^{t-1}, h_j^{t-1}, e_{ij})
\]  
The node state is then updated with a GRU‑style or MLP function:  
\[
h_i^t = U_t(h_i^{t-1}, m_i^t)
\]  
After \(T\) rounds, the embedding \(h_i^T\) is used for downstream tasks. For link prediction, a scoring function \(f(h_i^T, h_j^T)\) (e.g. dot product or MLP) estimates the probability of an edge.  

## Example  
```python
import torch
import torch.nn as nn

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, h, adj):
        # adj: sparse adjacency matrix (i,j) -> 1 if edge
        m = torch.sparse.mm(adj, h)          # aggregate neighbours
        return self.linear(m)                # update node state

# 4 nodes, 2‑dim features
h = torch.randn(4, 2)
adj = torch.tensor([[0,1,0,0],
                    [1,0,1,0],
                    [0,1,0,1],
                    [0,0,1,0]], dtype=torch.float32)
adj = torch.sparse_coo_tensor(adj.nonzero().t(), adj[adj.nonzero()], adj.shape)

layer = GCNLayer(2, 3)
h_new = layer(h, adj)  # h_new shape (4,3)
```
After one layer, each node’s 3‑dim embedding reflects its immediate neighbours. Repeating this for \(T=2\) captures 2‑hop neighbourhoods, useful for predicting a missing edge between nodes 0 and 3.  

## Why it matters in interviews  
Interviewers assess understanding of how GNNs propagate information, the role of aggregation functions, and how depth affects receptive fields. They also probe the choice of message and update functions, and how to design link‑prediction heads. Demonstrating a concrete implementation and discussing trade‑offs (e.g. sum vs mean, over‑smoothing) shows depth of knowledge.  

## Related terms  
- **Graph Convolutional Network (GCN)** – a specific message‑passing scheme using linear aggregation.  
- **Graph Attention Network (GAT)** – uses attention weights as message scalars.  
- **Edge‑Conditioned Convolution (ECC)** – message function depends on edge attributes.  
- **Over‑smoothing** – loss of node distinction as depth increases.  
- **Link Prediction** – task of estimating missing or future edges.  
- **Graph Autoencoder** – uses message‑passing to reconstruct adjacency.  

## Frequently asked questions  
### What prevents over‑smoothing in deep GNNs?  
Adding residual connections, normalisation layers, or limiting depth to 2–3 layers mitigates over‑smoothing.  

### How does message‑passing differ from standard MLPs?  
MLPs treat each input independently, whereas message‑passing explicitly incorporates graph topology by aggregating neighbour states.  

### Can message‑passing be parallelised?  
Yes, message aggregation is a sparse matrix multiplication, which can be batched and GPU‑accelerated, but communication overhead grows with graph size.
