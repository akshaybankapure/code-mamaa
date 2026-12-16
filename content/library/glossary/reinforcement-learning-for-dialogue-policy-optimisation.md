---
title: Reinforcement learning for dialogue policy optimisation
description: Learn how policy gradients, reward shaping and conversation quality metrics drive dialogue policy optimisation in reinforcement learning for LLMs.
track: llm-genai
updated: 2026-12-12
review: passed
---
Dialogue policy optimisation refers to training a conversational agent to select actions (responses) that maximise a cumulative reward signal, typically via policy gradient methods.  

## Explanation  
Policy gradients directly optimise the expected return `J(theta)=E_{tau~pi_theta}[R(tau)]` by updating parameters `theta` in the direction of `grad_theta J(theta)`. The REINFORCE estimator  
`grad_theta J(theta)=E_{tau}[ grad_theta log pi_theta(a_t|s_t) * R(tau) ]`  
is simple but high‑variance; baselines such as the value function `V(s_t)` reduce variance via advantage `A_t=R_t-V(s_t)`.  

Reward shaping injects domain knowledge into the reward function, adding shaping terms `F(s,a,s')` that preserve optimal policies while guiding exploration. A common shape for dialogue is to reward user satisfaction scores and penalise incoherence or hallucination.  

Evaluating conversation quality requires metrics beyond perplexity; typical choices include BLEU, ROUGE, and human‑judged scores such as the Dialogue Success Rate or the Conversational User Satisfaction (CUS). Multi‑objective optimisation often balances these with a reward‑shaping weight.  

## Example  
```python
import torch
import torch.nn.functional as F

# policy: logits for next token
logits = model(state)          # shape [vocab]
probs = F.softmax(logits, dim=-1)
logp = torch.log(probs)

# sampled action
action = torch.multinomial(probs, 1)
logp_action = logp[action]

# reward: 1 if user says "thank you", else 0
reward = 1.0 if user_feedback == "thank you" else 0.0

# baseline: value estimate
baseline = value_net(state)

# advantage
adv = reward - baseline

# policy loss (negative for gradient ascent)
loss = -logp_action * adv
loss.backward()
optimizer.step()
```
With a shaping reward of +0.5 for maintaining context coherence, the agent learns to keep topic flow.  

## Why it matters in interviews  
Interviewers probe your grasp of policy gradients, variance reduction, and reward design because these are core to building robust dialogue systems. Demonstrating how you balance automatic metrics with human‑centric rewards shows awareness of real‑world deployment constraints.  

## Related terms  
- **Policy gradient** – direct optimisation of expected return.  
- **Reward shaping** – adding auxiliary signals that preserve optimality.  
- **Baseline** – value estimate used to reduce gradient variance.  
- **Dialogue success rate** – proportion of conversations achieving a goal.  
- **Perplexity** – language model likelihood metric, often insufficient alone.  
- **RLHF (Reinforcement Learning from Human Feedback)** – uses human ratings as reward signals.  

## Frequently asked questions  
### What is the difference between REINFORCE and actor‑critic methods?  
REINFORCE uses only the policy network and a baseline, while actor‑critic pairs a policy (actor) with a value function (critic) that learns to estimate returns, reducing variance and enabling on‑policy updates (or off‑policy updates depending on the specific algorithm).  

### How do you prevent reward hacking in dialogue agents?  
Design sparse, task‑aligned rewards, include penalties for undesirable behaviours, and validate with human evaluation to ensure the agent’s objectives match user intent.  

### Can you use token‑level rewards instead of sentence‑level?  
Token‑level rewards allow fine‑grained shaping (e.g., penalise hallucinated tokens), but increase variance; sentence‑level rewards are simpler and often sufficient for high‑level dialogue goals.
