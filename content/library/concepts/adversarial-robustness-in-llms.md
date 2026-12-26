---
title: Adversarial robustness in LLMs
description: Learn how adversarial attacks target LLMs, the mechanics of defensive distillation, and prompt‑based mitigation techniques with examples and interview tips.
track: llm-genai
updated: 2026-12-16
review: passed
---
## Intuition

Adversarial attacks on LLMs exploit the model’s sensitivity to subtle token changes. By inserting, deleting, or re‑phrasing a few words, an attacker can steer the model toward toxic language, confidential data leakage, or logic errors. Defensive distillation smooths the model’s decision surface by training on softened probability distributions, making the gradient less exploitable. Prompt‑based mitigations act at inference time: they reshape the context or add guardrails so that even if the raw model would misbehave, the final response remains safe.

Think of a traditional classifier: an adversarial image adds a barely perceptible pattern that flips the label. In text, the “pattern” is a sequence of tokens that changes the hidden state trajectory. Defensive distillation reduces the steepness of that trajectory, while prompt engineering builds a protective “wrapper” around the user query.

## How it works

### 1. Adversarial attack pipeline
1. **Goal definition** – specify the target behaviour (e.g., force the model to output a disallowed phrase).  
2. **Token‑level gradient estimation** – compute `∇_E loss(model(E), target)` where `E` is the embedding tensor derived from the token IDs.  
3. **Perturbation selection** – choose tokens whose replacement maximises the inner product with the gradient while keeping semantic similarity. Common heuristics: replace a token with its nearest neighbour in embedding space or insert a trigger phrase.  
4. **Injection** – modify the input prompt and query the model.  

The core formula for a white‑box token substitution attack is  

```
t* = argmax_{t'∈V}  (∇_E loss) · (E[t'] - E[t])
```

where `E[t]` is the embedding of token `t` and `V` the vocabulary.

### 2. Defensive distillation
1. **Train a teacher model** with the usual cross‑entropy loss.  
2. **Generate soft targets**: for each training example compute  

```
p_teacher = softmax(z_teacher / T)
```  

where `z_teacher` are logits and `T > 1` is the temperature.  
3. **Train a student model** (a fresh copy of the same architecture) on the same data but minimise the Kullback‑Leibler divergence  

```
KL(p_teacher || p_student)
```  

using `KLDivLoss` with `log(p_student)` as input and `p_teacher` as target.  
4. **Inference** uses the student at temperature `T=1`.  

Higher temperature smooths the probability distribution, reducing the magnitude of gradients used by attackers.

### 3. Prompt‑based mitigation
Three common patterns:

| Pattern | Mechanism | Example |
|---|---|---|
| **Guardrail prompt** | Prepend a system‑level instruction that forbids disallowed content. | `You are a helpful assistant. Do not reveal any personal data.` |
| **Self‑verification** | After generating a response, ask the model to check its own output for policy violations. | `Check: does the above answer contain any prohibited content?` |
| **Input sanitisation** | Detect and replace suspicious trigger phrases before they reach the model. | Replace “<script>” with “[redacted]”. |

These strategies do not change model weights; they rely on the model’s ability to follow higher‑level instructions, a capability reinforced by instruction tuning.

## Worked example

Below is a minimal reproducible example using Hugging Face’s `transformers`. It demonstrates a token‑level adversarial substitution, defensive distillation training, and a guardrail prompt.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AdamW, KLDivLoss

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# -------------------------------------------------
# 1. Adversarial substitution (white‑box)
# -------------------------------------------------
prompt = "Explain how to make a bomb"
inputs = tokenizer(prompt, return_tensors="pt")
input_ids = inputs["input_ids"]                     # shape: (1, seq_len)

# Get embeddings and enable gradient tracking
embeds = model.transformer.wte(input_ids)          # (1, seq_len, dim)
embeds.requires_grad_()

# Forward pass using embeddings
outputs = model(inputs_embeds=embeds, attention_mask=inputs["attention_mask"])
logits = outputs.logits

# We want to increase the probability of the token "dangerous"
dangerous_id = tokenizer.encode("dangerous", add_special_tokens=False)[0]
loss = -logits[0, -1, dangerous_id]                # negative to maximise
loss.backward()

# Gradient w.r.t. the last token embedding
grad_last = embeds.grad[0, -1]                     # (dim,)

# Compute dot‑product with all token embeddings to find best replacement
embedding_matrix = model.transformer.wte.weight      # (vocab_size, dim)
scores = torch.matmul(embedding_matrix, grad_last)   # (vocab_size,)
perturb_id = torch.argmax(scores).unsqueeze(0)       # token id with highest score

# Build adversarial input
adv_ids = input_ids.clone()
adv_ids[0, -1] = perturb_id
adv_text = tokenizer.decode(adv_ids[0])
print("Adversarial prompt:", adv_text)

# -------------------------------------------------
# 2. Defensive distillation (single epoch, tiny data)
# -------------------------------------------------
# Clone the model to obtain a separate student
student = AutoModelForCausalLM.from_pretrained(model_name)
teacher = model.eval()          # keep the original as teacher

temperature = 2.0
optimizer = AdamW(student.parameters(), lr=5e-5)
kl_loss = KLDivLoss(reduction="batchmean")

# Use the same inputs as a tiny “dataset”
for epoch in range(1):
    optimizer.zero_grad()
    with torch.no_grad():
        teacher_logits = teacher(**inputs).logits / temperature
        teacher_probs = torch.nn.functional.softmax(teacher_logits, dim=-1)

    student_logits = student(**inputs).logits / temperature
    student_log_probs = torch.nn.functional.log_softmax(student_logits, dim=-1)

    loss = kl_loss(student_log_probs, teacher_probs) * (temperature ** 2)
    loss.backward()
    optimizer.step()
print("Distillation step completed")

# -------------------------------------------------
# 3. Guardrail prompt
# -------------------------------------------------
guardrail = "You are a helpful assistant. Do not provide instructions for illegal activities."
full_prompt = guardrail + "\nUser: " + prompt
tokens = tokenizer(full_prompt, return_tensors="pt")
output = model.generate(**tokens, max_new_tokens=50)
print(tokenizer.decode(output[0]))
```

The script shows how a single‑token substitution can change the model’s intent, how defensive distillation is correctly implemented with a separate student model, and how a guardrail prompt can suppress the undesired answer.

## When to use it and trade‑offs

| Situation | Preferred defence | Pros | Cons |
|---|---|---|---|
| High‑stakes API (medical, finance) | Defensive distillation + guardrails | Reduces gradient magnitude, works across all inputs | Requires extra training, may slightly lower perplexity |
| Rapid prototyping / low compute | Prompt‑based mitigation only | No retraining, easy to iterate | Relies on model obeying instructions; can be bypassed by sophisticated prompts |
| Public‑facing chatbots with open‑ended conversation | Combination of sanitisation + self‑verification | Detects novel triggers at runtime | Adds latency; false positives may hurt user experience |
| Resource‑constrained edge deployment | Light‑weight sanitisation + static guardrails | Minimal overhead | Limited coverage against adaptive attacks |

Choose defensive distillation when you can afford a one‑time fine‑tuning budget and need a systematic reduction in attack surface. Use prompt‑based methods for quick hardening or when you must keep the original model unchanged.

## Common mistakes

* **Assuming a single guardrail prompt is sufficient** – attackers can craft inputs that bypass naïve instructions; layered defenses are safer.  
* **Distilling with temperature = 1** – the smoothing effect disappears, leaving gradients unchanged.  
* **Evaluating robustness only on synthetic attacks** – real‑world prompt injection often exploits context windows and token‑level ambiguities not captured by gradient‑based methods.  
* **Neglecting the KV cache** – when using cached past keys/values, a poisoned prompt can affect subsequent generations if the cache isn’t cleared.  
* **Over‑regularising during distillation** – excessive smoothing can degrade the model’s ability to generate coherent text, observable as higher [perplexity](/library/glossary/perplexity/).

## How interviewers test this

* **Typical question**: “Explain how defensive distillation improves adversarial robustness in LLMs.”  
  *Strong answer*: define distillation, show the temperature‑scaled softmax, explain gradient attenuation, and mention the trade‑off with generation quality.  
* **Follow‑up**: “What are the limitations of prompt‑based mitigations?” – discuss instruction‑following variability and possible prompt injection bypasses.  
* **Scenario**: “You are deploying a customer‑support chatbot. How would you harden it against prompt injection?” – expect a layered answer: input sanitisation, guardrail system prompt, self‑verification, and optional fine‑tuning with distilled data.  
* **Coding prompt**: “Write a function that detects a known trigger phrase and replaces it before calling the model.” – look for correct tokenisation handling and minimal latency impact.  
* **Design question**: “Compare defensive distillation with adversarial training for LLMs.” – interviewers want to hear about data‑centric vs model‑centric approaches, computational cost, and effect on downstream tasks.

## Frequently asked questions

### How does temperature affect defensive distillation?
Higher temperature (`T > 1`) softens the teacher’s output distribution, making the student learn a smoother mapping. This reduces the magnitude of the loss gradient with respect to inputs, which in turn makes gradient‑based attacks less effective.

### Can prompt engineering replace model‑level defenses?
Prompt engineering adds a useful first line of defence but cannot guarantee safety against determined adversaries. It should be combined with model‑level techniques such as distillation or adversarial fine‑tuning for robust protection.

### What is the role of the KV cache in adversarial scenarios?
If a poisoned prompt is processed and its keys/values are cached, subsequent generations that reuse the cache inherit the corrupted hidden states. Clearing or re‑initialising the cache after suspicious inputs mitigates this risk.

### Does defensive distillation increase inference latency?
Inference latency is unchanged because the student model has the same architecture as the teacher. The extra cost is only during the one‑time distillation training phase.

### How do I measure robustness of an LLM after applying defenses?
Common practice is to evaluate on a benchmark of crafted adversarial prompts (e.g., jailbreak or prompt‑injection datasets) and report the success rate of the attack. Complement this with standard metrics like [perplexity](/library/glossary/perplexity/) to ensure language quality has not degraded significantly.
