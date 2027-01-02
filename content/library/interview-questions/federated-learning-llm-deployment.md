---
title: Federated Learning for LLM Deployment
description: Learn interview‑ready questions and model answers for designing privacy‑preserving federated learning pipelines that train large language models on edge...
track: llm-genai
updated: 2026-12-26
review: flagged
---
Designing federated learning (FL) pipelines for LLMs is a focus for senior ML engineers, ML‑Ops leads, and privacy‑focused data scientists. Interview depth ranges from basic FL concepts to end‑to‑end system design and debugging on heterogeneous edge hardware. Use this page to rehearse concise answers, anticipate follow‑ups, and spot red‑flags.  

## What interviewers are looking for  

- Clear understanding of FL fundamentals and how they differ from centralised training.  
- Ability to reason about privacy guarantees (e.g., differential privacy, secure aggregation).  
- Knowledge of communication‑efficient algorithms for massive token sequences.  
- Experience with on‑device constraints: memory, compute, network latency, and model quantisation.  
- Skills in designing robust pipelines: client selection, fault tolerance, and evaluation metrics.  

## Interview questions and answers  

### 1. What is federated learning and why is it attractive for training large language models on edge devices?  

**Answer:** Federated learning is a distributed optimisation paradigm where many clients keep their raw data locally, compute model updates (usually gradients), and send only the aggregated updates to a central server. It reduces data movement, complies with data‑locality regulations, and enables continual learning from user‑generated text without exposing private utterances. For LLMs, this means we can personalise models on phones or IoT devices while keeping the billions of tokens on‑device, which is essential for privacy‑sensitive applications.  

**Follow‑up:** How does the communication cost of FL scale with model size and number of clients?  

### 2. Explain the role of secure aggregation in FL and one common protocol used to implement it.  

**Answer:** Secure aggregation ensures the server can only see the sum of client updates, not any individual contribution, preventing inference attacks on a single device’s data. A widely used protocol is the Bonawitz et al. scheme, where each client masks its update with pairwise random seeds shared with other clients; masks cancel out when all contributions are summed, leaving only the aggregate. The protocol tolerates drop‑outs by using threshold secret sharing.  

**Follow‑up:** What happens to privacy guarantees if a large fraction of clients drop out?  

### 3. How does differential privacy (DP) integrate with federated training of LLMs?  

**Answer:** DP adds calibrated noise to the aggregated update (or to each client’s clipped gradient) before it reaches the server, providing a bound on the probability of identifying any single training example. In FL for LLMs, we typically clip per‑client gradient norms to a fixed bound C, sum them, then add Gaussian noise with variance σ²C². The overall privacy loss (ε,δ) is tracked across rounds using the moments accountant. This protects against reconstruction attacks even if the server is compromised.  

**Follow‑up:** Compare the utility impact of client‑side clipping versus server‑side noise addition.  

### 4. What are the main challenges of applying FL to transformer‑based LLMs compared with smaller models?  

**Answer:** Transformers have large parameter counts, leading to high‑bandwidth gradient vectors that strain limited edge connections. Memory‑intensive attention layers make on‑device training costly; gradient checkpointing helps but adds compute overhead. Moreover, the non‑i.i.d. nature of user text (different vocabularies, dialects) can cause client drift, requiring stronger regularisation or adaptive learning rates. Finally, preserving token‑level privacy is harder because a single rare token can uniquely identify a user.  

**Follow‑up:** How would you reduce communication overhead without sacrificing model quality?  

### 5. Describe a communication‑efficient algorithm suitable for FL of LLMs and outline its key steps.  

**Answer:** Federated Averaging (FedAvg) with sparsified updates is common. Each client performs several local SGD steps on its data, then computes the difference Δw = w_local – w_global. Before sending, the client selects the top‑k% of absolute‑value elements (e.g., 0.1 % sparsity) and encodes their indices and values using a compact format. The server aggregates the sparse updates, reconstructs a dense sum, and averages across participating clients. This reduces uplink traffic by orders of magnitude while preserving convergence when k is chosen appropriately.  

**Follow‑up:** What bias does sparsification introduce and how can it be mitigated?  

### 6. How would you evaluate a federated LLM’s performance while respecting privacy constraints?  

**Answer:** Evaluation can be split into on‑device and server‑side components. On‑device, each client computes a local metric such as perplexity on a held‑out private shard; the client then adds DP noise before reporting the metric. The server aggregates noisy metrics to obtain a global estimate. Additionally, a small public benchmark (e.g., WikiText) can be run centrally on the aggregated model to track generalisation. This dual approach respects privacy while giving actionable signals.  

**Follow‑up:** Why might perplexity be insufficient for user‑facing quality assessment?  

### 7. Suppose a client consistently crashes during local training, causing frequent drop‑outs. How would you debug and mitigate this in an FL pipeline?  

**Answer:** First, collect lightweight logs (e.g., memory usage, OOM errors) from the client via a secure telemetry channel. Verify that the model fits within the device’s RAM; if not, apply model quantisation (e.g., 8‑bit) or gradient checkpointing to reduce memory pressure. Next, check for numerical instability—large learning rates can cause NaNs; clip gradients more aggressively. To mitigate drop‑outs, implement a fallback where the server re‑weights the aggregation to account for missing clients and optionally increases the participation quota in subsequent rounds.  

**Follow‑up:** How does client heterogeneity affect convergence guarantees of FedAvg?  

### 8. Design a high‑level architecture for a privacy‑preserving FL system that trains a 2‑billion‑parameter LLM across smartphones. Include major components and data flow.  

**Answer:** The system consists of (1) a central orchestration server handling client selection, versioning, and secure aggregation; (2) a model distribution service that streams a quantised checkpoint (e.g., 8‑bit) to devices; (3) an on‑device training runtime that loads the checkpoint, performs a few local SGD steps on user text, applies per‑client gradient clipping, and encrypts the masked update; (4) a secure aggregation layer implementing the Bonawitz protocol; (5) a DP accountant that updates ε after each round; (6) a monitoring service that receives DP‑noised local metrics (perplexity, token‑level loss) for global reporting. Data flow: server → (quantised checkpoint) → client → (local update) → masked & encrypted → secure aggregation → aggregated update → server model update.  

**Follow‑up:** Where would you place the KV cache during on‑device training, and why?  

### 9. What trade‑offs exist between parameter‑efficient fine‑tuning (PEFT) techniques and full‑model FL for LLMs on edge devices?  

**Answer:** PEFT methods such as LoRA or adapter layers add a small set of trainable matrices (often <1 % of total parameters), dramatically reducing uplink size and on‑device compute. In FL, this means clients only need to transmit low‑dimensional updates, easing bandwidth constraints. However, PEFT may limit the expressiveness needed for deep linguistic adaptation, especially when the target domain diverges strongly from pre‑training data. Full‑model FL offers maximal flexibility but incurs prohibitive communication and memory costs. A hybrid approach—apply LoRA locally, then periodically sync the base model via sparse FedAvg—can balance both.  

**Follow‑up:** How would you measure whether LoRA adapters have converged across heterogeneous clients?  

### 10. Explain how you would protect against prompt‑injection attacks in a federated LLM deployed on edge devices.  

**Answer:** Prompt‑injection attacks exploit the model’s ability to follow malicious user‑provided prompts that alter downstream behaviour. In an FL setting, we can mitigate by (1) sanitising user inputs on‑device before they reach the model, using a whitelist of allowed tokens; (2) training the model with adversarial prompt examples during local updates, encouraging it to ignore injected instructions; (3) employing a lightweight on‑device classifier that flags anomalous prompt patterns and routes them to a safe‑mode response. Combining these with DP‑noised gradient updates ensures that the defence itself does not leak private data.  

**Follow‑up:** What impact might aggressive sanitisation have on the model’s utility for legitimate user queries?  

### 11. A client reports unusually high perplexity after a round of training. List three possible causes and how you would investigate each.  

**Answer:** (1) Gradient explosion: check client logs for NaNs or INF values; reduce learning rate or increase clipping norm. (2) Data distribution shift: verify that the client’s recent text differs dramatically from previous shards; consider weighting its update less. (3) Model drift due to stale global weights: ensure the client received the latest checkpoint before training; add a version check in the runtime. Investigation involves reproducing the issue on a simulated device with the same data slice and profiling memory/compute usage.  

**Follow‑up:** How would you adjust the aggregation weighting to minimise the impact of such outlier clients?  

### 12. Compare the privacy guarantees of secure aggregation alone versus secure aggregation combined with differential privacy.  

**Answer:** Secure aggregation hides individual updates from the server but does not protect against inference from the aggregated model itself; a malicious server could still perform membership inference on the final model. Adding differential privacy provides a formal bound (ε,δ) on the probability that any single training example influences the output, protecting against such attacks even after aggregation. Therefore, DP complements secure aggregation by protecting against post‑training leakage, while secure aggregation protects the transmission channel.  

**Follow‑up:** What is a typical ε range considered acceptable for language model training?  

### 13. How would you incorporate a knowledge‑graph‑based regulariser into federated LLM training to improve factual consistency?  

**Answer:** During local training, augment the loss with a term L_KG = λ · ||f(x) – proj_KG(x)||², where f(x) is the model’s hidden representation for a factual sentence and proj_KG(x) is its embedding obtained from a frozen knowledge‑graph encoder. Clients compute this regulariser on a small curated set of factual triples stored locally (or downloaded once). The gradient of L_KG is added to the standard language modelling loss before clipping. Because the regulariser uses a public KG, it does not introduce private data, and the additional gradient is treated like any other update in the secure aggregation pipeline.  

**Follow‑up:** How does this approach interact with differential privacy noise addition?  

### 14. What debugging steps would you take if the global model diverges after several FL rounds despite low client loss locally?  

**Answer:** First, verify that all clients use the same optimizer hyper‑parameters (learning rate, weight decay). Second, check for gradient clipping inconsistencies—different clipping thresholds can cause biased aggregation. Third, inspect the secure aggregation output for missing or malformed updates; a faulty mask can corrupt the sum. Fourth, evaluate the aggregated model on a public benchmark to confirm whether divergence is due to over‑fitting on client data. Finally, run a simulated FL loop with a subset of clients to isolate whether a particular device consistently produces outlier updates.  

**Follow‑up:** How would you modify the client‑sampling strategy to improve stability?  

### 15. Propose a schedule for alternating between federated pre‑training and fine‑tuning on a downstream task in an edge‑centric deployment.  

**Answer:** Begin with federated pre‑training using generic web text for N₁ rounds, applying FedAvg with sparsified updates and DP (ε≈8). Once the base model reaches a target perplexity on a public validation set, switch to task‑specific federated fine‑tuning: freeze lower transformer layers, enable LoRA adapters for the top‑four layers, and run M₂ rounds with a higher client participation rate (e.g., 80 %). Use a smaller clipping norm and lower DP noise (ε≈12) because the data is more sensitive. Alternate back to a short pre‑training refresh (e.g., 5 rounds) every K fine‑tuning cycles to prevent catastrophic forgetting.  

**Follow‑up:** How would you measure forgetting without accessing raw client data?  

## Red flags in answers  

- Claiming that federated learning completely eliminates privacy risk without mentioning DP or secure aggregation.  
- Ignoring communication constraints and suggesting naïve full‑model gradient transmission.  
- Over‑generalising that all edge devices can run a 2 B‑parameter transformer without discussing quantisation or memory‑saving tricks.  
- Stating that high perplexity is always a sign of data quality issues, neglecting optimisation bugs or version mismatches.  
- Suggesting to disable gradient clipping to improve utility, which breaks DP guarantees.  
- Providing vague “we’ll just use TLS” as the only security measure, ignoring the need for cryptographic aggregation.  
- Mentioning only server‑side evaluation and ignoring on‑device DP‑noised metrics.
