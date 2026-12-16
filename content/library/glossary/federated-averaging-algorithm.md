---
title: Federated averaging algorithm in federated learning
description: Learn the Federated Averaging algorithm, its steps, convergence, privacy aspects, and interview relevance in MLOps contexts
track: mlops
updated: 2026-12-13
review: passed
---
Federated Averaging (FedAvg) is a distributed optimisation technique where multiple edge devices train a shared model locally and periodically send model updates to a central server, which aggregates them by weighted averaging to produce a new global model. It enables collaborative learning without centralising raw data.  

## Explanation  
FedAvg alternates between local SGD on each client and a global aggregation step.  
Let \(w_t\) be the global parameters at round \(t\).  
Each client \(k\) performs \(E\) local epochs on its dataset \(D_k\) with learning rate \(\eta\), producing \(w_t^{(k)}\).  
The server updates the global model as  
`w_{t+1} = sum_k (|D_k| / |D|) * w_t^{(k)}`  
where \(|D_k|\) is the number of samples on client \(k\) and \(|D| = sum_k |D_k|\).  
Convergence is guaranteed under convex loss functions and bounded gradients, but in practice non‑convex deep nets converge empirically when communication rounds are sufficient.  

Privacy is enhanced because raw data never leaves the client.  However, model updates can leak information; techniques such as differential privacy (DP) noise addition or secure aggregation protocols are often applied to mitigate this risk.  

## Example  
Suppose two phones train a logistic regression on local data.  
Phone A: 100 samples, after local training \(w^{(A)} = [0.6, -0.2]\).  
Phone B: 200 samples, after local training \(w^{(B)} = [0.4, -0.1]\).  
Global update:  
`w_new = (100/300)*[0.6, -0.2] + (200/300)*[0.4, -0.1] = [0.466, -0.133]`.  

```python
import numpy as np
w_A = np.array([0.6, -0.2])
w_B = np.array([0.4, -0.1])
w_new = (100/300)*w_A + (200/300)*w_B
print(w_new)  # [0.466, -0.133]
```  

## Why it matters in interviews  
Interviewers probe FedAvg to assess knowledge of distributed optimisation, communication efficiency, and privacy trade‑offs.  Understanding its convergence conditions and how to secure updates with DP or secure aggregation is critical for roles in MLOps or federated AI.  

## Related terms  
- **Secure Aggregation** – cryptographic protocol that hides individual updates during aggregation.  
- **Differential Privacy** – adds calibrated noise to protect individual data points in model updates.  
- **Model Parallelism** – splits a model across devices, unlike FedAvg which keeps the model intact on each client.  
- **Data Parallelism** – partitions data across devices; FedAvg uses distinct local data.  
- **Federated Learning** – broader paradigm that includes FedAvg as a specific optimisation strategy.  

## Frequently asked questions  
### What is the main advantage of FedAvg over traditional distributed training?  
FedAvg reduces communication cost by performing multiple local epochs before sending updates, and it preserves data locality, which is essential for privacy‑sensitive applications.  

### How does FedAvg handle heterogeneous data distributions?  
Clients may have non‑IID data; FedAvg can still converge but may require more communication rounds or adaptive weighting schemes to mitigate bias introduced by skewed local updates.  

### Can FedAvg be combined with model compression techniques?  
Yes, techniques like quantisation or pruning can be applied to local updates before transmission to further reduce bandwidth usage without significantly affecting convergence.
