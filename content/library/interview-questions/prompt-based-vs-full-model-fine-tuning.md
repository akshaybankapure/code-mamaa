---
title: Prompt‑Based Fine‑tuning vs Full‑Model Fine‑tuning
description: Learn interview questions and model answers comparing prompt‑based fine‑tuning and full‑model fine‑tuning, plus red‑flags and what interviewers expect.
track: llm-genai
updated: 2026-12-26
review: flagged
---
Large language model (LLM) roles—ML engineer, LLM engineer, and senior data scientist—often probe knowledge of parameter‑efficient fine‑tuning versus full‑model fine‑tuning. Junior candidates may be asked for definitions and trade‑offs; senior candidates must design pipelines, debug issues, and justify architectural choices. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.  

## What interviewers are looking for  

- Clear definition of prompt‑based (parameter‑efficient) fine‑tuning and full‑model fine‑tuning.  
- Understanding of when each method is appropriate given data size, latency, and compute budget.  
- Ability to compare memory, compute, and inference cost quantitatively.  
- Insight into optimisation dynamics (learning‑rate schedules, over‑fitting risk, catastrophic forgetting).  
- Experience debugging common failure modes (loss divergence, token‑level drift, KV‑cache mismatches).  
- Skill in designing hybrid systems that combine retrieval‑augmented generation (RAG) with lightweight adapters.  

## Interview questions and answers  

### 1. What is prompt‑based fine‑tuning and how does it differ from full‑model fine‑tuning?  
**Answer:** Prompt‑based fine‑tuning (also called prompt‑tuning or prefix‑tuning) keeps the pretrained transformer weights frozen and learns a small set of task‑specific vectors—often a continuous prompt of length *p* that is prepended to the input embedding sequence. The number of trainable parameters is *p × d* (where *d* is the hidden size), typically orders of magnitude smaller than the full model (e.g., 0.1 % of a 7 B‑parameter model). Full‑model fine‑tuning updates every weight, requiring gradient storage for all layers and often a learning‑rate schedule that decays across depth. The two approaches thus differ in parameter count, memory footprint, and risk of catastrophic forgetting.  
**Follow‑up:** When would you prefer one over the other?  

### 2. How does the number of trainable parameters in prompt‑tuning scale with model size?  
**Answer:** In prompt‑tuning the trainable parameters are *p × d*. The hidden dimension *d* grows roughly as the cube root of total parameters for transformer families, so a 13 B model (d≈8192) with a 20‑token prompt yields ≈164 k trainable parameters, while a 70 B model (d≈12288) yields ≈246 k. This linear relationship means the absolute cost scales modestly, while the relative cost shrinks as the base model grows.  
**Follow‑up:** What impact does this have on downstream inference latency?  

### 3. Explain the main optimisation challenges when fine‑tuning the entire model on a small dataset.  
**Answer:** Full‑model fine‑tuning on limited data risks over‑fitting because the optimizer can adjust billions of parameters to fit noise. Regularisation techniques—weight decay, dropout, and early stopping—become critical. Moreover, large learning rates can cause loss spikes, while too small rates slow convergence. Gradient clipping is often needed to prevent exploding updates in deep layers. Finally, catastrophic forgetting may degrade performance on the pretraining distribution, which is why some pipelines freeze early layers or use a low‑rank adapter instead of full updates.  
**Follow‑up:** How would you detect catastrophic forgetting during training?  

### 4. Compare memory consumption during training for prompt‑tuning versus full‑model fine‑tuning.  
**Answer:** Memory usage consists of model weights, optimizer states, and activation checkpoints. In prompt‑tuning, the frozen weights occupy only read‑only memory; optimizer states are stored only for the prompt vectors (≈2 × trainable‑params for Adam). Activations still need to be cached for back‑propagation through the prompt, but the bulk of the model can be run in inference mode, allowing gradient checkpointing or activation off‑loading. Full‑model fine‑tuning stores optimizer states for every parameter (often 2‑3 × model size) and retains all activations, leading to 10‑20 × higher peak GPU memory for a 7 B model.  
**Follow‑up:** What technique would you use to further reduce memory for full‑model fine‑tuning?  

### 5. A client reports that after prompt‑tuning a 13 B model, generated responses drift from the desired style after 10 tokens. What could be causing this?  
**Answer:** The drift likely stems from the KV cache not being updated for the learned prompt. Prompt‑tuning only modifies the initial embeddings; during generation the model re‑uses cached key‑value pairs for the prompt tokens, but if the cache was built before the prompt vectors were learned, the cached representations are stale, causing a style shift after the cached window expires (often 10‑12 tokens). Re‑building the KV cache after each prompt update or disabling caching for the prompt segment resolves the issue.  
**Follow‑up:** How would you modify the inference pipeline to avoid this without sacrificing speed?  

### 6. Describe a scenario where combining RAG with prompt‑tuning is advantageous.  
**Answer:** When the downstream task requires up‑to‑date factual knowledge but the base model is frozen for latency reasons, RAG can retrieve relevant documents at inference time, while a small learned prompt conditions the model to attend to retrieved passages. The prompt can encode “use the retrieved text as evidence” and be fine‑tuned on a few hundred examples, achieving higher factual accuracy than pure prompt‑tuning and lower compute than full‑model fine‑tuning. This hybrid leverages the strengths outlined in [RAG vs fine‑tuning](/library/compare/rag-vs-fine-tuning/).  
**Follow‑up:** What metric would you track to evaluate the hybrid system’s factual correctness?  

### 7. How do learning‑rate schedules differ between prompt‑tuning and full‑model fine‑tuning?  
**Answer:** Prompt‑tuning benefits from a relatively high, constant learning rate because only a tiny parameter set needs to move; cosine decay or linear warm‑up is optional. Full‑model fine‑tuning typically uses a layer‑wise decay (lower LR for lower layers) and a warm‑up followed by cosine or polynomial decay to stabilise training across millions of parameters. The schedule must be longer (e.g., 10 k steps vs 1 k) to allow the deep network to adapt without overshooting.  
**Follow‑up:** What would you monitor to decide if the schedule is too aggressive?  

### 8. Implement a simple prompt‑tuning loop in PyTorch for a GPT‑style model.  
**Answer:**  

```python
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2-large")
model.requires_grad_(False)          # freeze all weights
tokenizer = GPT2Tokenizer.from_pretrained("gpt2-large")

prompt_len = 20
prompt = torch.nn.Parameter(torch.randn(prompt_len, model.config.n_embd))

optimizer = torch.optim.AdamW([prompt], lr=5e-4)

def forward(batch_text):
    inputs = tokenizer(batch_text, return_tensors="pt", padding=True)
    embed = model.transformer.wte(inputs.input_ids)          # (B, L, D)
    # prepend learned prompt
    prompt_exp = prompt.unsqueeze(0).expand(embed.size(0), -1, -1)
    embed = torch.cat([prompt_exp, embed], dim=1)
    outputs = model(inputs_embeds=embed, labels=inputs.input_ids)
    return outputs.loss

for epoch in range(3):
    loss = forward(["Explain quantum tunnelling."])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"epoch {epoch}: {loss.item():.4f}")
```  

The loop freezes the base model, learns only the prompt, and uses the standard language modelling loss.  
**Follow‑up:** How would you modify this code to support multi‑GPU training?  

### 9. What are the trade‑offs between prompt‑tuning and LoRA (Low‑Rank Adaptation)?  
**Answer:** Both are parameter‑efficient, but LoRA injects low‑rank matrices into each linear layer, allowing the model to adapt internal representations beyond the input embedding space. LoRA typically adds 0.1‑0.5 % extra parameters, more than a pure prompt (≈0.01 %). Consequently, LoRA can capture richer task‑specific patterns, especially for classification or token‑level tasks, at the cost of slightly higher memory for optimizer states and a modest inference overhead (extra matrix multiplications). Prompt‑tuning is simpler to implement and incurs virtually no runtime cost because the prompt is just additional tokens. Choose LoRA when the task demands deeper feature changes; choose prompt‑tuning for rapid prototyping or when inference latency is critical.  
**Follow‑up:** Can you combine LoRA with a learned prompt?  

### 10. A production system must support on‑device fine‑tuning for a 2 B parameter model on a smartphone. Which method is feasible and why?  
**Answer:** Prompt‑tuning is the only feasible approach. The trainable parameter count (e.g., 100 k) fits within the RAM and storage limits of a high‑end phone, and optimizer states require only a few megabytes. Full‑model fine‑tuning would need to store gradients for billions of parameters, exceeding both memory and compute budgets, and would quickly drain battery. Additionally, the frozen base model can be stored in a quantised format (e.g., 4‑bit) to further reduce footprint while the prompt remains in full precision.  
**Follow‑up:** How would you handle versioning of the learned prompt across app updates?  

### 11. Explain how catastrophic forgetting can be mitigated when fine‑tuning the full model on a domain‑specific corpus.  
**Answer:** Strategies include (1) **Elastic Weight Consolidation (EWC):** adds a quadratic penalty proportional to the Fisher information matrix, discouraging changes to important weights; (2) **Replay buffers:** interleave batches from the original pretraining distribution or a distilled subset; (3) **Gradual unfreezing:** start by training only the top layers, then progressively unfreeze lower layers with decreasing learning rates; (4) **Adapter layers:** insert small bottleneck modules that capture domain knowledge while keeping the bulk of the model unchanged. These methods preserve general language abilities while adapting to the new domain.  
**Follow‑up:** Which mitigation is most compatible with mixed‑precision training?  

### 12. Design a benchmarking experiment to compare prompt‑tuning vs full‑model fine‑tuning on a sentiment analysis task with 5 k labelled examples.  
**Answer:**  
1. **Data split:** 4 k train, 500 validation, 500 test.  
2. **Models:** Same base transformer (e.g., Llama‑2‑7B).  
3. **Procedures:**  
   - Prompt‑tuning: learn a 30‑token continuous prompt, train for 3 k steps, batch size 32, AdamW lr = 5e‑4.  
   - Full‑model fine‑tuning: train all weights, layer‑wise LR decay (0.5 × base LR per layer), 10 k steps, same batch size.  
4. **Metrics:** Accuracy, macro‑F1, and perplexity on the test set; also record GPU memory peak, training time, and inference latency per token.  
5. **Analysis:** Compare performance gains against resource usage. Expect prompt‑tuning to reach ~90 % of full‑model accuracy with <10 % of memory and 3‑4× faster training.  
**Follow‑up:** How would you adjust the experiment if the task required token‑level generation rather than classification?  

### 13. What is the impact of tokenisation strategy on prompt‑tuning effectiveness?  
**Answer:** Prompt‑tuning operates in embedding space; if the tokenizer splits a task‑relevant phrase into many sub‑tokens, the learned prompt must allocate more dimensions to represent it, reducing efficiency. Byte‑pair encoding (BPE) or SentencePiece with a larger vocabulary can keep important phrases as single tokens, allowing the prompt to capture higher‑level semantics with fewer positions. Conversely, aggressive sub‑word tokenisation may require longer prompts to convey the same meaning, inflating parameter count and potentially degrading performance. Hence, aligning the tokeniser with the downstream domain (e.g., medical vocabularies) improves prompt‑tuning results.  
**Follow‑up:** How would you handle a multilingual task where tokenisation varies across languages?  

### 14. Discuss how KV‑cache handling differs between inference with a frozen model and with a fine‑tuned model.  
**Answer:** With a frozen model, KV‑cache entries are immutable across requests; they can be reused for identical prefixes, yielding large speed‑ups. When the model is fine‑tuned, especially with full‑model updates, the weight changes invalidate previously cached keys and values, forcing a cache flush after each weight update. Prompt‑tuned models sit between: the base weights are frozen, so caches for the base portion remain valid, but caches that include the learned prompt must be rebuilt after each prompt update. Proper cache management—segregating prompt‑specific KV slots—preserves most of the speed benefit while ensuring correctness.  
**Follow‑up:** What API changes would you propose to a serving framework to support this hybrid caching?  

### 15. Senior design question: You need to support rapid onboarding of new domains (e.g., finance, healthcare) for a SaaS LLM product with strict latency SLAs. Propose an architecture that balances performance, cost, and adaptability.  
**Answer:** Deploy a single large frozen base model (e.g., 13 B) behind a high‑throughput inference service with KV‑cache optimisation. For each domain, store a lightweight prompt‑tuning vector (≤200 k parameters) and, optionally, a LoRA adapter (≈0.2 % parameters). At request time, the service loads the domain‑specific prompt and adapter into GPU memory, concatenates the prompt to the input, and applies the LoRA matrices on‑the‑fly. Because both additions are small, latency impact is <5 ms per token. Domain prompts are versioned in a metadata store, enabling A/B testing. For domains requiring deeper adaptation (e.g., regulatory language), fall back to full‑model fine‑tuning on a dedicated GPU pool, but keep those models isolated to avoid SLA impact. This tiered approach leverages the speed of prompt‑tuning while retaining the option for full fine‑tuning when necessary.  
**Follow‑up:** How would you monitor drift between the frozen base and domain‑specific prompts over time?  

## Red flags in answers  

- Claiming prompt‑tuning always matches full‑model performance without citing data size or task type.  
- Ignoring the need to rebuild KV cache after prompt updates, leading to inconsistent generation.  
- Stating that full‑model fine‑tuning never causes catastrophic forgetting; forgetting is a well‑documented risk.  
- Confusing prompt‑tuning with few‑shot prompting; the former learns continuous vectors, the latter uses natural language examples.  
- Overlooking memory considerations for optimizer states when describing full‑model fine‑tuning.  
- Suggesting that a 2 B model can be fine‑tuned on‑device without quantisation or gradient checkpointing.  
- Providing vague “use a lower learning rate” without explaining layer‑wise decay or warm‑up rationale.  
- Dismissing LoRA as unnecessary without comparing parameter counts or downstream capability.  
- Mentioning external benchmarks or proprietary numbers not supported by the provided resources.
