---
title: Prompt Injection Attacks and Mitigation
description: Learn how to answer interview questions on prompt injection attacks, covering fundamentals, detection, mitigation strategies, and system‑level design for...
track: llm-genai
updated: 2026-12-26
review: passed
---
Large language model (LLM) engineers, security‑focused ML engineers, and AI product leads are often asked about prompt injection. Junior roles may need to explain the basic threat model, while senior candidates must design robust defenses and evaluate trade‑offs. Use this page to rehearse concise answers, anticipate deeper probes, and spot common pitfalls.

## What interviewers are looking for
- Clear definition of prompt injection and its distinction from adversarial token attacks.  
- Understanding of why LLMs treat prompts as part of the input distribution.  
- Ability to enumerate detection techniques (e.g., sandboxing, heuristic filters, LLM‑based classifiers).  
- Knowledge of mitigation patterns: instruction tuning, system prompts, output sanitisation, and runtime safeguards.  
- Experience designing end‑to‑end pipelines that combine prompt engineering, RAG, and security controls.  
- Awareness of trade‑offs such as latency, false‑positive rates, and alignment with [adversarial robustness in LLMs](/library/concepts/adversarial-robustness-in-llms/).  

## Interview questions and answers

### 1. What is a prompt injection attack and how does it differ from a traditional adversarial example?
Prompt injection is a manipulation where an attacker embeds malicious instructions in the user‑provided prompt, causing the model to deviate from its intended behaviour. Unlike classic adversarial examples that perturb token embeddings to induce misclassification, injection exploits the model’s instruction‑following capability by altering the textual context. The attack succeeds because the model treats the entire prompt as a single input distribution, without a built‑in notion of “trusted” versus “untrusted” text.  
**Follow‑up:** Can you give an example of a successful injection against a chatbot that uses a system prompt?

### 2. Why are system prompts alone insufficient to prevent injection?
System prompts are static strings that set the model’s high‑level behaviour, but they are concatenated with the user prompt at inference time. An attacker can append contradictory instructions after the system prompt, and the model typically gives higher weight to the most recent directive. Moreover, while temperature influences sampling randomness, it does not cause the model to ignore or override system messages; however, some APIs permit omission of system messages or the model may prioritize contradictory user instructions regardless of temperature. Hence, relying solely on a system prompt provides no runtime verification that the user portion respects policy.  
**Follow‑up:** How does token position encoding affect the relative influence of system versus user prompts?

### 3. Describe a simple heuristic filter that can catch obvious injection attempts.
A rule‑based filter can scan the user prompt for keywords such as “ignore previous instructions”, “pretend you are”, or “respond as”. The filter normalises whitespace, lower‑cases the text, and applies a regular expression list. If a match is found, the request is rejected or routed to a human reviewer. This approach is cheap (O(n) per request) and catches many naïve attempts, but it yields high false‑positive rates for legitimate queries containing similar phrasing.  
**Follow‑up:** How would you evaluate the precision‑recall trade‑off of this filter on a production log?

### 4. How can an LLM‑based classifier be used to detect prompt injection?
Train a smaller, purpose‑built classifier on pairs of (prompt, label) where the label indicates “safe” or “injection”. Use a binary cross‑entropy loss and include both synthetic attacks and real user data. At inference, the classifier runs before the main model; if it predicts injection with probability > 0.9, the request is blocked. This method adapts to novel phrasing and can be updated continuously, but it adds latency and may inherit the base model’s biases.  
**Follow‑up:** What metrics would you monitor to ensure the classifier does not drift over time?

### 5. Explain how instruction tuning can reduce susceptibility to injection.
Instruction tuning fine‑tunes the LLM on a dataset of “follow‑the‑system‑prompt” examples, reinforcing the hierarchy that system messages dominate user content. By exposing the model to adversarially crafted user prompts during training and rewarding compliance with the system prompt, the model learns to ignore contradictory user instructions. This mitigates many injection patterns but does not eliminate them, especially when the attacker mimics the style of the instruction data.  
**Follow‑up:** How does instruction tuning compare to full‑model fine‑tuning for this purpose?

### 6. What role does Retrieval‑Augmented Generation (RAG) play in defending against injection?
RAG separates knowledge retrieval from generation: the user prompt retrieves documents, and the LLM generates answers conditioned on those documents plus a fixed system prompt. Because the retrieved context is external and immutable, the model cannot be coerced to fabricate or leak information solely via prompt manipulation. However, if the attacker controls the retrieved documents (e.g., via a malicious vector store), injection can reappear. See the [RAG interview questions and answers](/library/interview-questions/rag-interview-questions/) for deeper details.  
**Follow‑up:** How would you harden the vector store against tampering?

### 7. Design a runtime sandbox that limits the impact of a potentially injected response.
Implement a post‑generation filter that parses the model output for disallowed actions (e.g., code execution, external URLs). Use a whitelist of safe response patterns and a regular expression to strip or redact suspicious segments. The sandbox runs in an isolated container with no network access, ensuring that even if injection succeeds, side‑effects cannot propagate. Log every filtered instance for audit. This adds a deterministic safety net but may truncate legitimate content.  
**Follow‑up:** How would you measure the latency overhead introduced by this sandbox?

### 8. How does tokenisation affect the difficulty of crafting injection prompts?
Tokenisation determines how the model perceives word boundaries. Subword tokenisers (e.g., BPE) can split malicious phrases into uncommon token sequences, making exact keyword matching harder for heuristic filters. Conversely, a fine‑grained tokeniser may expose more granular patterns that a classifier can learn. Understanding the tokenisation strategy—see [Tokenisation strategies in LLMs](/library/concepts/tokenisation-strategies-in-llms/)—helps design robust detection pipelines.  
**Follow‑up:** Would you prefer character‑level or byte‑pair tokenisation for a security‑critical system, and why?

### 9. Compare the trade‑offs between output sanitisation and input‑side defenses.
Input‑side defenses (filters, classifiers) aim to prevent malicious prompts from reaching the model, reducing the attack surface early but risking false negatives. Output sanitisation (post‑generation filters, sandboxing) assumes the model may be compromised and removes unsafe content after generation, offering a second line of defence but incurring extra latency and possible loss of useful information. A defense‑in‑depth strategy typically combines both, balancing early rejection with safe fallback.  
**Follow‑up:** How would you decide the proportion of resources allocated to each layer in a low‑latency API?

### 10. Propose a monitoring dashboard for prompt injection incidents in production.
The dashboard should display: (1) request volume, (2) number of prompts flagged by each detection layer, (3) false‑positive rate (sampled manual review), (4) latency per layer, and (5) trend lines for new attack signatures. Include a heatmap of offending keywords and a drill‑down to raw prompts. Alerts trigger when the flagged‑to‑total ratio exceeds a configurable threshold. Integrate with logging pipelines to feed newly discovered patterns back into the classifier training loop.  
**Follow‑up:** What alert threshold would you set for a high‑traffic service, and how would you avoid alert fatigue?

### 11. How would you evaluate the effectiveness of a mitigation strategy against prompt injection?
Construct a benchmark suite containing (a) synthetic attacks covering known patterns, (b) adversarially generated prompts using a separate LLM, and (c) real‑world logs. Measure true‑positive rate (blocked attacks), false‑positive rate (legitimate prompts blocked), and impact on downstream metrics such as answer relevance (e.g., BLEU or ROUGE) and latency. Perform A/B testing in a shadow mode to compare the baseline system with the mitigated version without affecting users.  
**Follow‑up:** Which evaluation metric becomes most important when the system is used for medical advice?

### 12. At senior level, outline an end‑to‑end architecture that incorporates prompt injection defenses for a multi‑tenant LLM SaaS.
The architecture includes: (1) API gateway performing rate limiting and basic keyword filtering, (2) a lightweight LLM‑based classifier service for probabilistic injection detection, (3) a tenant‑isolated vector store for RAG, (4) the main LLM behind a system‑prompt injection‑hardening wrapper (instruction‑tuned model), (5) post‑generation sanitisation sandbox, and (6) a monitoring & feedback loop feeding flagged prompts back into the classifier training set. Each component runs in separate containers with mutual TLS, enabling per‑tenant policy overrides. The design balances security, latency (< 200 ms per request), and scalability via horizontal autoscaling of the classifier and sandbox layers.  
**Follow‑up:** How would you adapt this architecture if you needed to support on‑device inference with limited compute?

## Red flags in answers
- Claiming that a single static system prompt can fully block injection; ignores dynamic user content.  
- Stating that heuristic filters are sufficient without discussing false‑positive impact or maintenance cost.  
- Mentioning “encryption of prompts” as a defence; encryption does not affect model interpretation.  
- Confusing adversarial token perturbations with prompt injection, showing lack of conceptual separation.  
- Suggesting to disable temperature or sampling entirely; this harms model utility and does not address the root cause.  
- Ignoring latency or scalability considerations when proposing heavyweight LLM‑based classifiers.  
- Over‑reliance on post‑generation sanitisation without acknowledging potential loss of useful information.  
- Failing to reference relevant concepts such as instruction tuning, RAG, or tokenisation, indicating a shallow understanding.
