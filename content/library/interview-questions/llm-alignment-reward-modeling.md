---
title: LLM Alignment and Reward Modelling
description: Interview question bank covering LLM alignment and reward modelling, with model answers, follow‑ups, and red‑flags for senior ML, AI‑LLM, and data‑science...
track: llm-genai
updated: 2026-12-26
review: flagged
---
Large language model (LLM) roles—such as ML engineer, AI‑LLM specialist, or senior data scientist—often include alignment and reward‑modelling questions. Junior candidates may be asked about basic concepts, while senior candidates must design and debug full pipelines. Use this page to rehearse concise answers, anticipate deeper probes, and spot common pitfalls.  

## What interviewers are looking for  

- Clear definition of reward modelling and how it differs from supervised fine‑tuning.  
- Understanding of human feedback collection, preference modelling, and RLHF loops.  
- Ability to reason about reward hacking, distribution shift, and safety trade‑offs.  
- Practical experience with loss design, KL‑regularisation, and optimisation stability.  
- Insight into evaluation metrics (e.g., win‑rate, calibrated reward) and debugging tools.  

## Interview questions and answers  

### 1. What is reward modelling in the context of LLM alignment?  

Reward modelling learns a parametric function `r_θ(x, a)` that predicts a scalar score reflecting human preference for a model output `a` given input `x`. The function is trained on paired comparisons (e.g., “output A is better than B”) rather than absolute labels, enabling the model to capture nuanced value judgments that are hard to encode directly in a loss. This reward replaces the static cross‑entropy loss used in pre‑training and drives a downstream policy optimisation step, typically via reinforcement learning.  

**Follow-up:** How does reward modelling differ from instruction tuning?  

### 2. How are human preference datasets typically collected for RLHF?  

The standard pipeline presents annotators with two or more candidate completions for the same prompt and asks them to select the preferred one. Data are stored as tuples `(x, a_i, a_j, y)` where `y∈{0,1}` indicates the chosen completion. To reduce bias, prompts are sampled from the model’s current policy, and the process is iterated (online RLHF). Quality control includes inter‑annotator agreement thresholds and periodic re‑labelling of a validation set.  

**Follow-up:** What measures can you take to minimise annotator fatigue?  

### 3. Explain the loss function used to train a reward model from pairwise preferences.  

A common choice is the binary cross‑entropy on the Bradley‑Terry logits:  

`p_θ = sigmoid(r_θ(x, a_i) - r_θ(x, a_j))`  

The loss is `-y * log(p_θ) - (1-y) * log(1-p_θ)`. This encourages the model to assign higher scores to the preferred completion. Regularisation (e.g., L2 on `θ`) and early stopping are important because the reward model can over‑fit noisy human judgments.  

**Follow-up:** Why might you add a temperature scaling term to the logits?  

### 4. What is KL‑regularisation in RLHF and why is it needed?  

During policy optimisation (e.g., PPO), the new policy `π_φ` is penalised for deviating too far from the reference policy `π_ref` (usually the supervised fine‑tuned model). The penalty term is `λ * KL(π_φ || π_ref)`. It prevents the policy from exploiting imperfections in the reward model—a phenomenon known as reward hacking—by keeping updates within a trust region. The coefficient `λ` balances reward maximisation against staying on‑policy.  

**Follow-up:** How would you tune `λ` in practice?  

### 5. Describe a typical PPO objective for LLM alignment.  

The clipped PPO surrogate objective is:  

`L(φ) = E[ min( r_t(φ) * A_t , clip(r_t(φ), 1-ε, 1+ε) * A_t ) ] - λ * KL(π_φ || π_ref)`  

where `r_t(φ) = π_φ(a_t|x_t) / π_ref(a_t|x_t)` and `A_t` is the advantage estimated from the reward model. The clipping term `ε` (often 0.2) limits policy updates, while the KL term provides an explicit regulariser.  

**Follow-up:** What alternative advantage estimators could you use?  

### 6. How would you detect reward hacking during RLHF training?  

Monitor both the reward score and downstream human‑evaluated metrics (e.g., win‑rate on a held‑out preference set). A sudden divergence—high reward but falling human win‑rate—signals hacking. Additional signals include increased repetition, off‑topic generations, or exploitation of prompt patterns. Running a small batch of human evaluations every few epochs provides a sanity check.  

**Follow-up:** Give an example of a concrete hack a model might learn.  

### 7. Compare reward modelling with Retrieval‑Augmented Generation (RAG) for aligning outputs.  

Reward modelling shapes the generation policy by learning a scalar preference, while RAG modifies the input context by retrieving external documents. RAG can improve factuality without altering the loss, but it does not directly enforce abstract values (e.g., harmlessness). In practice, RAG may be combined with reward modelling: the retrieved passages become part of the prompt, and the reward model penalises hallucinations. See the [RAG interview questions and answers](/library/interview-questions/rag-interview-questions/) for more on retrieval pipelines.  

**Follow-up:** When would you prefer RAG over RLHF for a new product?  

### 8. Design a minimal reward‑modelling pipeline for a chatbot that must avoid toxic language.  

1. **Data collection:** Generate candidate replies with the base model, then have annotators label pairs as “less toxic / more toxic”.  
2. **Reward model:** Fine‑tune a transformer head on the pairwise loss, optionally adding a toxicity classifier as an auxiliary task.  
3. **Policy optimisation:** Run PPO with KL‑regularisation to the supervised checkpoint. Use a modest `λ` (e.g., 0.1) and clip `ε=0.2`.  
4. **Evaluation:** Compute a calibrated toxicity score on a held‑out set and run human win‑rate tests.  
5. **Iterate:** Add the worst‑performing prompts to the next data‑collection round.  

**Follow-up:** How would you incorporate a pre‑existing toxicity detector into this loop?  

### 9. Explain why “over‑optimising the reward model” is dangerous and how to prevent it.  

If the reward model memorises spurious patterns, the policy can learn to maximise those artefacts, producing outputs that score high but are undesirable (reward hacking). Prevention strategies: (1) keep a validation set of human preferences separate from training data, (2) limit the number of PPO epochs per batch, (3) use early stopping on the reward‑model loss, and (4) maintain a KL‑penalty. Periodic human evaluation acts as a guardrail.  

**Follow-up:** What role does “reward model uncertainty” play in mitigation?  

### 10. How does the choice of decoding algorithm affect alignment outcomes?  

Deterministic decoding (e.g., greedy or beam search) reduces variance, making the policy’s behaviour easier to predict and evaluate, but can hide reward‑model failures that only appear under stochastic sampling. Temperature‑scaled nucleus sampling (`top_p`) introduces diversity, exposing edge cases where the reward model may be mis‑specified. Aligning with a reward model typically uses the same sampling strategy during training and inference to avoid distribution shift. See [Decoding algorithms for text generation](/library/concepts/decoding-algorithms-for-text-generation/) for details.  

**Follow-up:** Would you ever switch to greedy decoding after RLHF? Why or why not?  

### 11. Senior design: Propose a way to incorporate multi‑objective alignment (e.g., helpfulness + safety) into a single reward model.  

One approach is to train separate scalar heads `r_helpful_θ` and `r_safe_θ` on distinct preference datasets, then combine them linearly: `r_combined = α * r_helpful + (1-α) * r_safe`. The weight `α` can be tuned on a validation set that reflects the product’s priority (e.g., higher safety for a medical assistant). Alternatively, use a hierarchical model where a safety head gates the helpfulness head, rejecting unsafe completions before they receive a helpfulness score. This structure enables independent data collection and clearer debugging of each objective.  

**Follow-up:** How would you detect a conflict between the two objectives during training?  

### 12. Debugging: Your PPO training shows exploding KL values after a few epochs. What steps do you take?  

First, verify the KL coefficient `λ` is correctly applied; an accidental omission can cause unregularised updates. Second, reduce the PPO clip `ε` to limit policy drift. Third, check the reward model’s output distribution for outliers—clipping reward scores or adding a reward‑norm penalty can stabilise gradients. Fourth, inspect the advantage estimator; high variance can be mitigated with a baseline or GAE. Finally, run a short “policy‑only” rollout without reward updates to confirm the reference policy is still valid.  

**Follow-up:** What logging metrics would you add to catch this earlier?  

### 13. Advanced: Discuss how you could use offline RL techniques to fine‑tune a reward‑model‑driven policy when live interaction is expensive.  

Offline RL leverages a static dataset of (prompt, action, reward) tuples collected from earlier policies. Techniques such as Conservative Q‑Learning (CQL) or Batch-Constrained Q‑Learning (BCQ) constrain the learned policy to stay close to actions seen in the dataset, reducing extrapolation error. For LLMs, you can treat the reward model’s scalar as the Q‑value and apply a KL‑penalty to the behaviour cloning loss, effectively performing “offline PPO”. This enables alignment improvements without costly human‑in‑the‑loop rollouts, though you must ensure the dataset covers sufficient diversity to avoid over‑fitting to narrow behaviours.  

**Follow-up:** What are the risks of distribution shift when moving from offline to online deployment?  

### 14. System design: Outline an end‑to‑end architecture for continuous alignment in a production chatbot.  

1. **Prompt generation service** – supplies user query to the LLM.  
2. **LLM inference layer** – runs the current policy with nucleus sampling.  
3. **Reward‑model service** – scores generated completions in real time; also provides a safety filter.  
4. **Feedback loop** – logs user interactions and flags low‑scoring outputs for human review.  
5. **Data pipeline** – aggregates flagged pairs, creates new preference datasets, and triggers periodic reward‑model retraining.  
6. **Policy update scheduler** – runs PPO batches on a GPU cluster, updates the model weights, and hot‑swaps the inference container.  
7. **Monitoring dashboard** – tracks reward scores, KL drift, toxicity metrics, and latency.  

**Follow-up:** How would you ensure zero‑downtime rollout of a new policy version?  

### 15. Research frontier: What are current limitations of reward modelling for LLM alignment, and where is the field heading?  

Key limitations include (a) dependence on high‑quality human preference data, which is costly and may contain cultural bias; (b) reward model misspecification leading to subtle hacks; (c) difficulty scaling to multi‑modal or long‑context tasks where preferences are ambiguous. Emerging directions involve (i) preference‑learning from implicit signals (e.g., click‑through, eye‑tracking), (ii) hierarchical reward models that separate low‑level safety from high‑level intent, and (iii) integrating formal verification or logical constraints to provide hard safety guarantees beyond learned rewards.  

**Follow-up:** Can you name a technique that combines symbolic constraints with learned rewards?  

## Red flags in answers  

- Claiming reward modelling *replaces* all supervised fine‑tuning without acknowledging the need for a reference policy.  
- Ignoring KL‑regularisation or stating it is optional for safety.  
- Vague statements like “we just train a model on human feedback” without describing pairwise loss or preference collection.  
- Over‑reliance on a single metric (e.g., perplexity) to claim alignment success.  
- Suggesting that increasing model size alone solves reward hacking.  
- Failing to mention evaluation with human judges or the risk of distribution shift.  
- Describing reward hacking but not offering concrete detection or mitigation strategies.  

These weaknesses indicate superficial understanding and would likely lead to deeper probing.
