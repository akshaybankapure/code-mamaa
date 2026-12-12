---
title: Federated learning privacy guarantees
description: Learn how differential privacy and secure aggregation protect user data in federated learning, with formulas, examples, and interview relevance.
track: ml-system-design
updated: 2026-12-12
review: passed
---
Federated learning (FL) allows many edge devices to train a shared model without sending raw data to a central server. Two key privacy mechanisms in FL are differential privacy (DP) and secure aggregation (SA). DP guarantees that the inclusion or exclusion of a single user’s data changes the model output by at most a bounded amount, quantified by ε and δ. SA ensures that the server can only recover the sum of local updates, not individual updates, by encrypting or masking each client’s contribution before aggregation.  

## Explanation  
Differential privacy in FL is typically achieved by adding calibrated noise to each client’s gradient before transmission:  
`g_i' = g_i + N(0, σ²I)`  
where `σ` is set to satisfy a target (ε, δ) guarantee via the Gaussian mechanism. The noise magnitude grows with the sensitivity of the update, which is bounded by clipping the norm of `g_i`.  

Secure aggregation is a cryptographic protocol that lets the server compute `Σ_i g_i` without learning any `g_i` individually. A common approach uses pairwise key exchange and homomorphic addition: each client encrypts its update with a shared secret, then the server aggregates the ciphertexts. Only the final sum can be decrypted, preserving client confidentiality.  

## Example  
Suppose 10 clients each compute a 2‑dimensional gradient:  
`g_1 = [0.5, -0.2]`, `g_2 = [0.3, 0.1]`, …, `g_10 = [0.4, -0.1]`.  
Each client clips its gradient to a norm of 1 and adds Gaussian noise with σ=0.1. The server receives noisy gradients `g_i'` and performs SA: it adds them locally, then decrypts the sum. The final aggregated update is  
`Σ_i g_i' = [3.8, -1.5]`  
which the server uses to update the global model. The DP guarantee ensures that the influence of any single client’s data on the aggregated update is bounded by the noise scale; for σ=0.1 and a clipping bound of 1, the per‑client ε is on the order of tens (≈48 for δ=10⁻⁵), not 0.5.  

## Why it matters in interviews  
Interviewers ask about FL privacy to assess your understanding of privacy‑preserving ML and cryptography. Knowing how DP noise scales with client count and how SA protocols avoid data leakage demonstrates depth in system design. You should also discuss trade‑offs: DP degrades model accuracy, SA adds communication overhead, and both require careful parameter tuning.  

## Related terms  
- **Privacy‑Preserving Federated Averaging** – the standard FL algorithm that averages client updates.  
- **Homomorphic Encryption** – encryption that supports arithmetic operations on ciphertexts, used in some SA schemes.  
- **Secure Multi‑Party Computation** – general cryptographic framework for joint computation without revealing inputs.  
- **Noise Calibration** – choosing σ to meet a target (ε, δ) in DP.  
- **Gradient Clipping** – bounding the norm of local updates to limit sensitivity.  

## Frequently asked questions  
### What is the difference between DP and SA in FL?  
DP protects each client’s data by adding noise to its update, limiting the influence of any single record. SA protects the update itself by preventing the server from seeing individual gradients, only the aggregate.  

### How does the number of clients affect the DP budget?  
In standard DP, the noise added per client is independent of the number of clients. The aggregate noise variance increases with the number of clients, but this does not reduce the per‑client privacy loss. The overall privacy loss per round is still governed by the per‑client ε and δ, and composition over multiple rounds must be accounted for.  

### Can SA be combined with DP?  
Yes. A common practice is to apply DP noise locally and then use SA to aggregate the noisy updates, providing both confidentiality of individual updates and bounded influence of any single client’s data.
