---
title: Neural Architecture Search (NAS) Basics
description: Learn the core concepts, search spaces, evaluation metrics, and practical frameworks of Neural Architecture Search to ace senior ML interview questions.
track: deep-learning
updated: 2026-12-25
review: passed
---
Neural Architecture Search (NAS) is a frequent topic for senior ML engineer, AI‑LLM engineer, and data‑science leadership interviews. Candidates may be asked to explain NAS fundamentals, compare search strategies, or design a lightweight NAS pipeline. Use this page to review key ideas, practice concise answers, and spot common pitfalls before your interview.  

## What interviewers are looking for  

- Clear definition of NAS and why it matters for model efficiency and performance.  
- Understanding of the three NAS components: search space, search strategy, and performance estimation.  
- Ability to compare reinforcement‑learning, evolutionary, and gradient‑based search methods.  
- Insight into proxy metrics (e.g., parameter count, FLOPs, latency) and validation‑based evaluation.  
- Practical knowledge of open‑source frameworks such as **Auto‑Keras**, **NNI**, and awareness of services like **Google Cloud AutoML**.  
- Awareness of challenges: search cost, over‑fitting to the proxy, and transferability across hardware.  

## Interview questions and answers  

### 1. What is Neural Architecture Search and what problem does it solve?  
**Answer:** NAS automates the design of neural network topologies by searching a predefined space of possible layer types, connections, and hyper‑parameters. It replaces manual trial‑and‑error, reducing human bias and often discovers architectures that achieve higher accuracy or lower latency for a given budget. The core problem it solves is the combinatorial explosion of design choices that make hand‑crafting optimal models impractical at scale.  
**Follow‑up:** How does NAS differ from hyper‑parameter optimisation?  

### 2. Describe the three main components of a NAS system.  
**Answer:** (1) *Search space*: the set of allowable operations (e.g., convolutions, depthwise separable conv, attention blocks) and connectivity patterns. (2) *Search strategy*: the algorithm that proposes candidate architectures—common strategies are reinforcement learning, evolutionary algorithms, and differentiable (gradient‑based) methods such as DARTS. (3) *Performance estimation*: the method for evaluating a candidate, ranging from full training to weight‑sharing proxies or low‑fidelity training. Each component balances exploration, computational cost, and fidelity.  
**Follow‑up:** What are the trade‑offs of using weight sharing as a proxy?  

### 3. Explain the difference between macro‑search and micro‑search spaces.  
**Answer:** A macro‑search space defines whole‑network topologies, including the number of stages, channel widths, and overall depth. Micro‑search (or cell‑based) spaces restrict the search to a repeatable cell architecture—often a small DAG of operations—while the outer skeleton (e.g., number of cells, scaling factors) is fixed. Micro‑search reduces the combinatorial burden and enables weight sharing, but may limit the diversity of global structures.  
**Follow‑up:** When would you prefer a macro‑search for a vision task?  

### 4. How does the differentiable NAS approach (e.g., DARTS) work?  
**Answer:** DARTS relaxes the discrete choice of operations into a continuous super‑network by assigning a softmax weight `α_i` to each candidate operation at a node. During training, both the network weights `w` and architecture parameters `α` are optimised jointly via gradient descent. After convergence, the discrete architecture is obtained by selecting the highest‑weight operation per edge. This makes the search gradient‑efficient but can suffer from performance collapse due to over‑parameterisation of the super‑net.  
**Follow‑up:** What regularisation tricks can mitigate DARTS collapse?  

### 5. What are common proxy metrics used during NAS, and why are they needed?  
**Answer:** Proxy metrics estimate a candidate’s quality without full training. Typical proxies include parameter count, FLOPs, latency on target hardware, and validation accuracy after a few epochs (often with weight sharing). They are needed because exhaustive training of each candidate would be prohibitively expensive; proxies allow the search to rank thousands of models quickly, guiding the strategy toward promising regions of the space.  
**Follow‑up:** How would you validate that a proxy correlates with true performance?  

### 6. Compare reinforcement‑learning and evolutionary strategies for NAS.  
**Answer:** RL‑based NAS treats architecture generation as a sequential decision problem; a controller (often an LSTM) samples architectures and receives a reward (e.g., validation accuracy). Gradients update the controller via policy‑gradient methods. Evolutionary NAS maintains a population of architectures, applying mutation and crossover, selecting the fittest individuals each generation. RL can capture long‑range dependencies but is sample‑inefficient; evolutionary methods are easier to parallelise and often converge faster on discrete spaces.  
**Follow‑up:** Which method scales better on a multi‑GPU cluster and why?  

### 7. Outline a minimal end‑to‑end NAS pipeline using an open‑source framework.  
**Answer:** Using **NNI**: (1) Define a search space JSON describing candidate ops (e.g., `conv3x3`, `sep_conv5x5`, `skip_connect`). (2) Choose a search algorithm, e.g., `DARTS` or `Evolution`. (3) Write a training script that accepts hyper‑parameters from NNI’s API and returns validation accuracy. (4) Launch `nnictl create` with the config; NNI handles trial scheduling, result logging, and best‑architecture extraction. After the run, export the selected architecture and retrain it from scratch for final evaluation.  
**Follow‑up:** How would you incorporate hardware‑aware latency into this pipeline?  

### 8. Why is over‑fitting to the proxy a concern, and how can it be mitigated?  
**Answer:** Over‑fitting occurs when the search algorithm optimises for the proxy metric (e.g., low‑epoch accuracy) that does not generalise to full training, leading to architectures that look good during search but perform poorly when fully trained. Mitigation strategies include: (a) using multiple proxies (accuracy + latency), (b) early‑stopping criteria based on validation curves, (c) regularising the super‑net with dropout or weight decay, and (d) re‑evaluating top‑k candidates with longer training before final selection.  
**Follow‑up:** Which regularisation technique is most effective for weight‑sharing super‑nets?  

### 9. Discuss how gradient checkpointing can reduce NAS memory usage.  
**Answer:** Gradient checkpointing trades compute for memory by storing only a subset of intermediate activations during the forward pass and recomputing them on the backward pass. In NAS, the super‑net often contains many parallel operation branches, inflating activation memory. By checkpointing each cell or stage, the peak memory can drop from O(L) to O(√L) where L is depth, enabling larger batch sizes or deeper search spaces on a single GPU. The overhead is roughly a 2× increase in compute time, which is acceptable given the overall search cost.  
**Follow‑up:** How would you combine checkpointing with mixed‑precision training?  

### 10. How do you evaluate a discovered architecture for deployment on edge devices?  
**Answer:** After selecting the architecture, perform a full‑training run to convergence, then measure hardware‑specific metrics: inference latency, peak memory, and power consumption on the target device (e.g., using TensorRT or ONNX Runtime). Compare these against the proxy estimates used during search; large discrepancies indicate proxy bias. Additionally, run a robustness check (e.g., quantisation‑aware training) to ensure accuracy does not degrade dramatically after model compression.  
**Follow‑up:** What role does knowledge distillation play in finalising an edge‑ready model?  

### 11. Design a NAS experiment that jointly optimises for accuracy and FLOPs.  
**Answer:** Use a multi‑objective evolutionary algorithm (e.g., NSGA‑II). Define two objectives: (1) negative validation accuracy (to be minimised) and (2) FLOPs count (computed from layer dimensions). Encode each architecture as a chromosome of operation IDs and channel widths. During selection, compute the Pareto front each generation; retain non‑dominated individuals. After a fixed number of generations, pick architectures on the front that satisfy the FLOPs budget, then fully train them to verify accuracy.  
**Follow‑up:** How would you incorporate latency as a third objective?  

### 12. What are the limitations of current NAS research that a senior engineer should be aware of?  
**Answer:** Major limitations include (a) high computational cost despite proxies, especially for large‑scale datasets; (b) limited transferability of searched cells across domains or hardware; (c) bias toward the search space definition—if the space excludes a promising operation, NAS cannot discover it; (d) reproducibility issues due to stochastic search and differing evaluation pipelines; and (e) difficulty integrating NAS with other system constraints such as memory bandwidth or real‑time deadlines. Recognising these helps set realistic expectations with stakeholders.  
**Follow‑up:** How would you address reproducibility when reporting NAS results?  

## Red flags in answers  

- Claiming NAS always yields better models without mentioning search cost or proxy bias.  
- Confusing hyper‑parameter optimisation with architecture search; failing to separate the two.  
- Stating that DARTS “guarantees the optimal architecture” – ignores local minima and collapse issues.  
- Ignoring hardware‑aware metrics; focusing solely on accuracy.  
- Vague statements like “NAS is just trial and error” that show no understanding of the three‑component framework.  
- Over‑promising transferability across tasks without discussing domain‑specific search spaces.
