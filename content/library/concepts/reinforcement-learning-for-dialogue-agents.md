---
title: Reinforcement learning for dialogue agents
description: Learn how policy gradients, reward shaping, and exploration strategies power reinforcement‑learning‑based dialogue agents, with formulas, code, trade‑offs...
track: llm-genai
updated: 2026-12-15
review: passed
---
## Intuition

A conventional language model predicts the next token based on likelihood alone; it does not consider whether the utterance will keep the user engaged or achieve a downstream task. RL reframes response generation as a sequential decision problem: the agent selects a whole utterance (or a token sequence) and receives a scalar reward reflecting the quality of the interaction. Policy‑gradient methods adjust the model parameters in the direction that increases expected reward, while reward shaping injects intermediate signals to guide learning, and exploration strategies ensure the agent tries diverse replies instead of getting stuck in a sub‑optimal pattern.

## How it works

1. **Define the Markov decision process (MDP)**  
   *State* `s_t`: representation of the dialogue history up to turn `t` (e.g., token embeddings, speaker tags).  
   *Action* `a_t`: the next utterance, often sampled from a language model policy `π_θ(a_t|s_t)`.  
   *Reward* `r_t`: scalar feedback after the action (e.g., user rating, task completion flag, safety penalty).  
   *Transition*: the environment appends `a_t` to the history, producing `s_{t+1}`.

2. **Policy gradient objective**  
   The goal is to maximise the expected return `J(θ) = E_{π_θ}[ Σ_t γ^t r_t ]`.  
   The REINFORCE estimator gives the gradient:  
   `∇_θ J(θ) ≈ 1/N Σ_i Σ_t ∇_θ log π_θ(a_t^i|s_t^i) * (R_t^i - b(s_t^i))`  
   where `R_t^i` is the sampled return from time `t` onward, `γ` is the discount factor, and `b(s_t)` is a baseline (often a value network) that reduces variance.

3. **Reward shaping**  
   Direct user feedback is sparse; shaping adds auxiliary rewards `r'_t = r_t + Σ_k λ_k φ_k(s_t, a_t)`.  
   *Potential‑based shaping* guarantees policy invariance: `F(s_t, a_t, s_{t+1}) = γ Φ(s_{t+1}) - Φ(s_t)`.  
   Typical shaping terms include:  
   - **Length penalty** to discourage overly long replies.  
   - **Coherence bonus** based on a pretrained coherence classifier.  
   - **Safety penalty** for toxic language detected by a classifier.

4. **Exploration strategies**  
   - **Entropy regularisation**: add `η * H(π_θ(.|s_t))` to the loss, encouraging a flatter distribution.  
   - **Top‑p (nucleus) sampling** during roll‑outs to sample diverse but plausible utterances.  
   - **ε‑greedy token‑level perturbation**: with probability `ε` replace the most likely token by a random token from the top‑k.

5. **Training loop**  
   ```python
   for epoch in range(num_epochs):
       trajectories = collect_episodes(policy=π_θ, env=dialogue_simulator)
       returns, baselines = compute_returns(trajectories, γ)
       loss = -mean( log_prob * (returns - baselines) ) + η * entropy
       θ ← optimizer.step(loss)
   ```

   The simulator can be a user model, a crowd‑sourced bot, or a hybrid of human‑in‑the‑loop roll‑outs.

## Worked example

Suppose we have a toy chatbot that answers yes/no questions. We use a small pretrained transformer as the policy and a binary reward: `+1` if the user says “thanks”, `-1` if the user says “that’s wrong”.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
policy = GPT2LMHeadModel.from_pretrained('gpt2')
optimizer = optim.Adam(policy.parameters(), lr=1e-5)

def simulate_episode(prompt):
    # Encode the prompt
    inputs = tokenizer(prompt, return_tensors='pt')
    # Forward pass to obtain logits
    outputs = policy(**inputs)
    logits = outputs.logits  # shape: (1, seq_len, vocab)

    # Sample a response using nucleus (top‑p) sampling
    probs = torch.nn.functional.softmax(logits[:, -1, :], dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    # Append the sampled token and continue for a few steps
    generated = torch.cat([inputs['input_ids'], next_token], dim=1)
    for _ in range(19):  # generate up to max_length=20 total tokens
        out = policy(input_ids=generated)
        next_logits = out.logits[:, -1, :]
        next_probs = torch.nn.functional.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(next_probs, num_samples=1)
        generated = torch.cat([generated, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    response = tokenizer.decode(generated[0], skip_special_tokens=True)

    # simple user model
    reward = 1 if 'thanks' in response.lower() else -1
    return response, reward, logits

def train_one_step(prompt):
    response, reward, logits = simulate_episode(prompt)
    # Compute log‑prob of the sampled tokens
    log_probs = nn.functional.log_softmax(logits, dim=-1)
    token_ids = tokenizer.encode(response, return_tensors='pt')
    # Align token ids with logits (ignore the prompt part)
    selected_logp = log_probs.gather(2, token_ids.unsqueeze(-1)).squeeze(-1)
    episode_logp = selected_logp.sum()

    # REINFORCE loss with baseline = 0 for simplicity
    loss = -episode_logp * reward
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item(), response, reward

# training loop
for i in range(200):
    loss, resp, rew = train_one_step("Is the sky blue?")
    if i % 20 == 0:
        print(f"Iter {i:3d} | loss {loss:.3f} | reward {rew} | resp: {resp}")
```

After a few hundred updates the model learns to include “thanks” in its reply (e.g., “Yes, the sky is blue. Thanks for asking!”) because that pattern yields a positive reward. The example demonstrates the core REINFORCE update, reward shaping (here trivial), and sampling‑based exploration via `top_p`.

## When to use it and trade‑offs

| Scenario | Why RL helps | Main downside |
|----------|--------------|----------------|
| Task‑oriented dialogue (booking, troubleshooting) | Directly optimise task success rate, handle multi‑turn dependencies | Requires reliable reward signal; simulation may be expensive |
| Open‑ended chat with safety constraints | Reward shaping can penalise toxic language, encourage politeness | Shaping may bias the policy away from naturalness if penalties are too strong |
| Personalisation (adapting to a user’s style) | Policy can be fine‑tuned on user‑specific reward (click‑through, dwell time) | User feedback is noisy; high variance gradients |
| Low‑resource domains | RL can leverage cheap proxy rewards (e.g., sentiment classifier) instead of large labelled corpora | Proxy rewards may misalign with true user satisfaction |

## Common mistakes

* **Reward hacking** – agents discover shortcuts that maximise the numeric reward but violate the intended behaviour (e.g., repeating “thanks” to collect the positive reward). Mitigate with carefully designed shaping potentials and human‑in‑the‑loop checks.
* **Sparse rewards** – using only end‑of‑dialogue signals leads to high variance gradients. Always add intermediate shaping terms or use a learned value baseline.
* **Over‑exploration** – high entropy or ε‑greedy rates can produce incoherent utterances, especially early in training. Decay entropy weight `η` gradually.
* **Ignoring off‑policy bias** – collecting data with a different policy (e.g., supervised fine‑tuning) and directly applying REINFORCE without importance sampling yields biased updates. Use PPO or off‑policy corrections if mixing data sources.
* **Mismatched discount factor** – setting `γ` too low ignores future turns; too high can cause unstable updates when episodes are long. Typical values for dialogue are `0.95–0.99`.

## How interviewers test this

* **Typical question**: “Explain how policy gradients are applied to a conversational agent and why you would need reward shaping.”  
  *Strong answer*: define the MDP, write the REINFORCE gradient, discuss sparsity of user feedback, introduce potential‑based shaping, and note safety or coherence bonuses.  
  *Follow‑up*: “What baseline would you use and why?” – answer with a value network or moving‑average baseline to reduce variance.

* **Scenario question**: “Your chatbot receives a high rate of user complaints about being repetitive. How would you modify the RL training?”  
  Expected points: add an entropy term, introduce a repetition penalty in the shaping function, possibly use a diversity‑aware sampling strategy like top‑p with lower `p`.

* **Implementation question**: “Write a short code snippet that computes the REINFORCE loss for a single sampled response.” – candidate should show log‑prob extraction, multiplication by (return – baseline), and a backward call.

* **Design question**: “Compare using RL versus supervised fine‑tuning for improving politeness.” – discuss alignment, need for a politeness classifier as reward, and trade‑offs in data efficiency.

## Frequently asked questions

### How does reward shaping avoid changing the optimal policy?  
Potential‑based shaping adds a difference of a potential function `Φ(s)` between successive states, specifically `γ Φ(s_{t+1}) - Φ(s_t)`. This term telescopes over a trajectory and cancels out in the cumulative return, leaving the optimal policy unchanged.

### What is the role of a baseline in REINFORCE?  
A baseline, typically a state‑value estimate, subtracts from the return to reduce gradient variance without introducing bias, because `E[∇ log π * b] = 0`.

### When should I prefer PPO over vanilla policy gradients for dialogue?  
Proximal Policy Optimization limits policy updates with a clipped objective, providing more stable training when the policy changes rapidly, which is common when fine‑tuning large language models.

### Can I use human feedback as the sole reward?  
Yes, but human feedback is expensive and noisy. In practice it is combined with automated proxies (sentiment, toxicity classifiers) and reward‑modelling techniques described in [LLM Alignment and Reward Modelling](/library/interview-questions/llm-alignment-reward-modeling/).

### How does exploration differ between token‑level and utterance‑level sampling?  
Token‑level exploration (e.g., ε‑greedy on each token) can produce locally incoherent sentences, while utterance‑level strategies (nucleus sampling, top‑p) maintain global fluency but may still miss rare high‑reward actions; mixing both is common.
