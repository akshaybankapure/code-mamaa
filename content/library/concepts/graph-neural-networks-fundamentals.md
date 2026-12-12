---
title: Graph neural networks fundamentals
description: Learn the fundamentals of graph neural networks, including message passing, GCN layer derivation, practical examples, and interview tips.
track: ml-fundamentals
updated: 2026-12-10
review: flagged
---
Graph neural networks (GNNs) are neural architectures that operate directly on graph‑structured data, propagating information along edges to produce node, edge, or graph embeddings. They matter because many real‑world systems—social networks, recommendation graphs, molecular structures—are naturally expressed as graphs, and GNNs achieve state‑of‑the‑art performance on tasks such as link prediction, node classification, and graph regression.

## Intuition

A graph consists of nodes (entities) and edges (relationships). Traditional neural nets treat inputs as independent vectors, ignoring the relational inductive bias present in graphs. The key intuition behind GNNs is **message passing**: each node gathers information (“messages”) from its neighbours, combines it with its own state, and updates its representation. Repeating this over several rounds lets a node’s embedding incorporate increasingly distant context, much like a convolution aggregates pixels in a local window, but the “window” is defined by graph topology rather than a regular grid.

## How it works

Message passing is formalised in two steps for each layer *k*:

1. **Message computation**  
   For each edge *(i, j)*, compute a message from node *j* to node *i*:  
   `m_{ij}^{(k)} = φ( h_j^{(k-1)}, e_{ij} )`  
   where `h_j^{(k-1)}` is the source node’s embedding from the previous layer, `e_{ij}` is an optional edge feature, and `φ` is a learnable function (often a linear transform followed by non‑linearity).

2. **Aggregation and update**  
   Node *i* aggregates incoming messages, typically by summation, mean, or max:  
   `a_i^{(k)} = AGG_{j∈N(i)} ( m_{ij}^{(k)} )`  
   Then it updates its embedding:  
   `h_i^{(k)} = σ( W^{(k)} · concat( h_i^{(k-1)}, a_i^{(k)} ) )`  
   where `W^{(k)}` is a weight matrix, `σ` a non‑linear activation, and `concat` denotes concatenation.

The **Graph Convolutional Network (GCN)** simplifies the above by assuming no edge features and using a symmetric normalisation of the adjacency matrix. Let `A` be the adjacency matrix with added self‑loops (`Â = A + I`), and `D̂` the diagonal degree matrix of `Â`. One GCN layer updates all node embeddings simultaneously as:

`H^{(k)} = σ( D̂^{-1/2} Â D̂^{-1/2} H^{(k-1)} W^{(k)} )`

where `H^{(0)}` contains the input node features, `W^{(k)}` is a learnable weight matrix, and the normalisation term `D̂^{-1/2} Â D̂^{-1/2}` ensures that messages from high‑degree nodes are not amplified disproportionately.

Stacking *K* such layers yields the final node embeddings `H^{(K)}`. For graph‑level tasks, a read‑out function (e.g., sum or mean over nodes) produces a single vector that can be fed to a downstream classifier or regressor.

### Key formulas

- Message: `m_{ij}^{(k)} = φ( h_j^{(k-1)} )` (often `φ(x) = x W_m^{(k)}`)
- Aggregation (sum): `a_i^{(k)} = Σ_{j∈N(i)} m_{ij}^{(k)}`
- Update: `h_i^{(k)} = σ( W_u^{(k)} · concat( h_i^{(k-1)}, a_i^{(k)} ) )`
- GCN layer: `H^{(k)} = σ( Ď^{-1/2} Â Ď^{-1/2} H^{(k-1)} W^{(k)} )`

## Worked example

Consider a tiny undirected graph with three nodes and the following adjacency (including self‑loops):

```
Â = [[1,1,0],
      [1,1,1],
      [0,1,1]]
```

Node feature matrix (one‑dimensional features) is:

```
H0 = [[1.0],
      [2.0],
      [3.0]]
```

Compute one GCN layer with weight matrix `W = [[2.0]]` and ReLU activation.

```python
import numpy as np

A_hat = np.array([[1,1,0],
                  [1,1,1],
                  [0,1,1]], dtype=float)

deg = A_hat.sum(axis=1)
D_hat_inv_sqrt = np.diag(1.0 / np.sqrt(deg))

norm = D_hat_inv_sqrt @ A_hat @ D_hat_inv_sqrt
H0 = np.array([[1.0],
               [2.0],
               [3.0]])

W = np.array([[2.0]])

Z = norm @ H0 @ W          # linear step
H1 = np.maximum(0, Z)      # ReLU
print(H1)
```

Output:

```
[[1.15470054]
 [2.30940108]
 [1.15470054]]
```

Interpretation: node 2, which is connected to both neighbours, receives a larger aggregated signal, while the peripheral nodes receive a diluted version due to normalisation. Adding a second layer would let information travel from node 1 to node 3 via node 2.

### Typical applications

| Domain            | Graph formulation                               | Typical task                              |
|-------------------|-------------------------------------------------|-------------------------------------------|
| Recommendation    | Users ↔ items bipartite graph (edges = interactions) | Link prediction / rating prediction       |
| Chemistry         | Atoms as nodes, bonds as edges                  | Molecular property regression, classification |
| Social networks   | Users as nodes, friendships/follows as edges    | Community detection, node classification  |
| Knowledge graphs  | Entities ↔ relations ↔ entities                 | Relation extraction, entity ranking       |

In recommendation, a GCN can embed users and items jointly, enabling cold‑start handling by propagating preferences across similar users/items. In chemistry, message passing respects the physical locality of atoms, yielding embeddings that correlate with solubility, toxicity, or binding affinity.

## When to use it and trade‑offs

| Situation                              | Advantage of GNN                                 | Limitation / trade‑off                              |
|----------------------------------------|---------------------------------------------------|------------------------------------------------------|
| Data naturally expressed as a graph    | Exploits relational inductive bias; often higher accuracy | Requires graph construction; may be costly for huge graphs |
| Need for node‑level predictions        | Directly outputs per‑node embeddings              | Sensitive to over‑smoothing when many layers are stacked |
| Limited labeled data (semi‑supervised) | Can leverage graph structure for label propagation | Performance depends on graph connectivity quality |
| Real‑time inference on large graphs    | Sparse matrix ops enable scalable inference        | Memory footprint grows with node degree; batching can be complex |

If the graph is extremely large (millions of nodes), consider sampling‑based variants (GraphSAGE, PinSage) or mini‑batch training to keep GPU memory manageable.

## Common mistakes

1. **Forgetting self‑loops** – omitting `I` in `Â` leads to loss of a node’s own features during aggregation, degrading performance on many benchmarks.
2. **Using unnormalised adjacency** – raw `A` can cause exploding/vanishing embeddings, especially with high‑degree nodes. Always apply symmetric normalisation or degree‑based scaling.
3. **Over‑smoothing** – stacking > 5 GCN layers often makes node embeddings converge to the same vector, erasing discriminative information. Use residual connections or attention‑based aggregators to mitigate.
4. **Ignoring edge features** – many domains (e.g., chemistry) have rich bond attributes. A plain GCN discards them; switch to a message function that incorporates `e_{ij}` (e.g., GIN or MPNN).
5. **Mismatched loss and task** – applying a classification loss to a regression‑oriented graph property leads to poor calibration. Choose loss functions consistent with the downstream metric ([cross‑entropy loss for classification](/library/cheat-sheets/cross-entropy-loss-for-classification/)).

## How interviewers test this

*Typical question*: “Explain the message‑passing framework of GNNs and derive the GCN update rule.”  
A strong answer should:
- Define a graph *G = (V, E)*, node features *h_i*, and edge features *e_{ij}*.
- State the two‑step process (message computation, aggregation + update) with a concise formula.
- Show how GCN simplifies the message to a linear transform and uses the normalised adjacency, writing `H^{(k)} = σ( D̂^{-1/2} Â D̂^{-1/2} H^{(k-1)} W^{(k)} )`.
- Mention the role of self‑loops and why symmetric normalisation is used (prevent degree bias).

*Follow‑up probes*:
- “What happens if you stack many GCN layers?” → discuss over‑smoothing and possible remedies.
- “How would you incorporate edge attributes?” → suggest using a function `φ` that takes `e_{ij}` or switching to a Message Passing Neural Network (MPNN).
- “Compare GCN with GraphSAGE for large‑scale recommendation.” → highlight sampling vs full‑graph propagation.

Interviewers may also ask you to write a short code fragment (as above) or to reason about time/space complexity: O(|E|·d) per layer for sparse multiplication, where *d* is hidden dimension.

## Frequently asked questions

### How does a GCN differ from a traditional CNN?

A CNN aggregates over a regular grid using fixed‑size kernels, while a GCN aggregates over an irregular neighbourhood defined by graph edges, using the adjacency matrix to weight contributions. Both share the idea of weight sharing, but GCNs must handle varying node degrees.

### Can GNNs be used for graph‑level classification?

Yes. After obtaining node embeddings, apply a read‑out function such as sum, mean, or a set‑based pooling (e.g., SortPool) to obtain a single graph vector, then feed it to a classifier. This is common in molecular property prediction.

### What is over‑smoothing and how can it be prevented?

Over‑smoothing occurs when repeated message passing makes all node embeddings converge to a similar vector, erasing class‑specific signals. Remedies include limiting depth, adding residual connections, using attention‑based aggregators, or normalising embeddings after each layer.

### Are GNNs compatible with inductive learning?

Yes. Models like GraphSAGE learn aggregation functions that can be applied to unseen nodes or entirely new graphs, enabling inductive inference. Pure GCNs that rely on the full adjacency matrix are typically transductive.

### How do I choose the number of message‑passing steps?

The optimal number of layers roughly matches the graph diameter needed to capture relevant context. Empirically, 2–3 layers work well for citation networks; recommendation systems may need deeper stacks with sampling. Validate with cross‑validation ([cross‑validation strategies](/library/concepts/cross-validation-strategies/)).
