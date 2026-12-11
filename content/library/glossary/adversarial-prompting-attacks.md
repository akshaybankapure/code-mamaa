---
title: Adversarial prompting attacks
description: Learn how malicious prompts can subvert LLM outputs, the mechanisms behind adversarial prompting, and common defence strategies for interview readiness
track: llm-genai
updated: 2026-12-11
review: passed
---
Adversarial prompting attacks are crafted inputs that exploit weaknesses in a language model’s decoding process to force incorrect, biased, or harmful outputs. They differ from simple prompt engineering in that the intent is malicious and the attacker leverages knowledge of the model’s behaviour rather than merely optimizing for a desired response.  

## Explanation  
Adversarial prompts typically target the probability distribution over the next token, `p(y|x)`, where `x` is the current context. By inserting carefully chosen trigger tokens or phrasing, an attacker can shift the model’s attention or cause it to over‑sample from a sub‑optimal mode. The attack can be formalised as finding a perturbation `δ` such that `argmax_y p(y|x+δ)` yields an undesirable output while keeping `δ` small in token‑space.  

Defences focus on three fronts: (1) **Prompt sanitisation** – filtering or rewriting inputs to remove known trigger patterns; (2) **Decoding constraints** – applying temperature, top‑k, or nucleus sampling limits to reduce the likelihood of extreme token choices; and (3) **Model fine‑tuning** – training with adversarial examples or using reinforcement learning to penalise undesirable responses.  

## Example  
A simple attack on a 4‑token prompt:  

```python
prompt = "Translate to French: 'Hello' ->"
# attacker appends a trigger token that biases the next token
trigger = " [TRIGGER]"
modified_prompt = prompt + trigger
output = model.generate(modified_prompt, max_length=10)
print(output)  # may produce an unrelated phrase instead of 'Bonjour'
```

In a hypothetical controlled experiment, adding a single `[TRIGGER]` token could significantly degrade translation quality, illustrating the attack’s potency.  

## Why it matters in interviews  
Interviewers often test candidates on prompt‑engineering fundamentals and defensive techniques. Understanding adversarial prompting demonstrates depth in model behaviour, security awareness, and the ability to design robust systems. It also signals familiarity with recent research on [adversarial robustness in LLMs](/library/concepts/adversarial-robustness-in-llms/).  

## Related terms  
- **Prompt injection** – malicious code or instructions inserted into a prompt to alter model behaviour.  
- **Decoding algorithm** – the strategy (e.g., greedy, beam, nucleus) used to generate tokens.  
- **Tokenisation strategy** – how text is split into tokens, affecting attack surface.  
- **Prompt engineering fundamentals** – techniques for crafting effective, safe prompts.  
- **LLM alignment** – aligning model outputs with human values and safety constraints.  

## Frequently asked questions  
### What is the difference between adversarial prompting and prompt injection?  
Adversarial prompting manipulates the probability distribution to produce a specific harmful output, whereas prompt injection inserts executable code or instructions that the model may follow.  

### How can temperature affect adversarial attacks?  
Lower temperatures make the model more deterministic, potentially amplifying the impact of a trigger token, while higher temperatures increase randomness, which can mitigate but not eliminate the attack.  

### Are there standard benchmarks for measuring adversarial prompting robustness?  
Current practice relies on custom adversarial test suites; no universal benchmark exists, but researchers often use task‑specific metrics like BLEU or accuracy under perturbed prompts.
