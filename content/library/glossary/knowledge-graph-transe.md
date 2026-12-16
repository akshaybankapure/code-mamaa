---
title: Knowledge graph completion with TransE embeddings
description: Learn how TransE uses translational distance scoring and negative sampling for knowledge graph completion, with examples and interview relevance.
track: ml-system-design
updated: 2026-12-13
review: flagged
---
TransE is a translational distance model for knowledge graph completion that embeds entities and relations in a shared vector space. It learns embeddings such that, for a true triple (h, r, t), the head and tail vectors are close after a relation‑specific translation: h + r ≈ t.  

## Explanation  
TransE scores a triple (h, r, t) with a distance metric, typically L1 or L2:  
score(h, r, t) = ‖h + r – t‖.  
The model is trained to minimise the loss over positive triples while contrasting them with negative samples. Negative sampling replaces either the head or tail entity with a random entity that is not known to satisfy the relation, creating a corrupted triple (h', r, t) or (h, r, t'). The loss is often a margin‑based ranking loss:  
L = Σ_{(h,r,t)∈P} Σ_{(h',r,t')∈N} [γ + score(h, r, t) – score(h', r, t')]_+.  

## Example  
Suppose we have entities: Paris (e1), France (e2) and relation “capital_of” (r1).  
Random initial embeddings (dim=3):  
e1 = [0.1, 0.4, 0.2]  
e2 = [0.5, 0.1, 0.3]  
r1 = [0.4, -0.3, 0.1]  
The translational score:  
h + r – t = [0.1+0.4-0.5, 0.4-0.3-0.1, 0.2+0.1-0.3] = [0.0, 0.0, 0.0]  
‖…‖ = 0, indicating a perfect match.  
A negative sample could replace France with Germany (e3 = [0.2, 0.5, 0.4]), giving a higher distance and a higher loss.  

## Why it matters in interviews  
Interviewers often ask about knowledge graph embeddings to assess understanding of representation learning on graph data. Knowing TransE’s translational objective, distance metric, and negative sampling strategy demonstrates grasp of both model design and training tricks. It also shows awareness of scalability issues, as negative sampling is a key optimisation for large graphs.  

## Related terms  
- **RotatE** – uses complex rotations instead of translations for richer relation modeling.  
- **TransH** – projects entities onto relation-specific hyperplanes before translation.  
- **TransD** – introduces dynamic projection vectors for entities and relations.  
- **Negative sampling** – strategy to generate corrupted triples for contrastive learning.  
- **Margin ranking loss** – loss function that enforces a margin between positive and negative scores.  
- **Knowledge‑Graph‑Enhanced Language Models** – integrates KG embeddings into language models for improved reasoning.  

## Frequently asked questions  
### What is the main limitation of TransE?  
TransE struggles with one‑to‑many, many‑to‑one, and many‑to‑many relations because a single translation cannot capture multiple valid tails.  

### How does negative sampling affect training speed?  
By sampling a small set of corrupt triples per positive example, negative sampling reduces the number of loss computations from quadratic to linear in the number of training examples, enabling scalable training on large graphs.  

### Can TransE be combined with other models?  
Yes, TransE embeddings can be used as initialisation or as features for downstream models such as graph neural networks or language models, leveraging the [Knowledge‑Graph‑Enhanced Language Models](/library/concepts/knowledge-graph-enhanced-language-models/) approach.
