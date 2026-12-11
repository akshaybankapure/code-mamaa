---
title: Neural architecture search basics
description: Learn what neural architecture search is, how RL controllers and evolutionary methods work, practical constraints, trade‑offs, and interview tips.
track: ml-fundamentals
updated: 2026-12-11
review: passed
---
Neural architecture search (NAS) automatically discovers neural network topologies that achieve high performance on a target task, reducing the manual design effort that traditionally dominates deep‑learning projects. It matters because well‑chosen architectures can improve accuracy, latency, and memory usage, yet exploring the combinatorial design space by hand is time‑consuming and error‑prone.

## Intuition  

Think of NAS as a black‑box optimiser that proposes candidate architectures, evaluates them on a validation set, and uses the results to generate better candidates. The process mirrors hyper‑parameter optimisation but operates on a much richer, structured space: the number of layers, types of operations (convolution, attention, pooling), connectivity patterns, and even hardware‑specific constraints. Two dominant search strategies are:

* **Reinforcement‑learning (RL) controller** – a recurrent neural network (RNN) learns to output a sequence of tokens that encode an architecture. The controller receives a reward proportional to the candidate’s validation accuracy (or a composite metric that includes latency). Over many episodes the controller policy improves, similar to policy‑gradient methods.  
* **Evolutionary search** – a population of architectures evolves through mutation, crossover, and selection. High‑performing individuals are kept, while random variations explore new regions of the space. Evolutionary algorithms are naturally parallelisable and can incorporate hard constraints by discarding infeasible offspring.

Both approaches treat architecture design as a discrete optimisation problem and rely on a **proxy evaluation** (often training each candidate for a few epochs) to keep the search tractable.

## How it works  

1. **Define the search space**  
   *Set of primitive operations* `O = {conv3x3, conv5x5, maxpool, skip}` and *connection rules* (e.g., each node can receive input from any previous node).  
   The space is encoded as a sequence `a = (a_1, …, a_T)` where each token `a_t` selects an operation or a connection.

2. **Controller (RL) formulation**  
   *Policy* `π_θ(a)` is an RNN with parameters `θ`. At step `t` the RNN outputs a categorical distribution `p(a_t | a_{<t}; θ)`.  
   *Sampling*: draw a complete architecture `a ~ π_θ`.  
   *Training the sampled architecture* for a short budget (e.g., 5 epochs) yields validation accuracy `Acc(a)`.  
   *Reward*: `R(a) = Acc(a) – λ * Cost(a)` where `Cost(a)` may be FLOPs or latency, and `λ` balances accuracy vs. efficiency.  
   *Policy update*: using REINFORCE, the gradient estimate is  

   `∇_θ J ≈ (R(a) – b) * ∑_{t=1}^T ∇_θ log p(a_t | a_{<t}; θ)`  

   where `b` is a baseline (often an exponential moving average of past rewards) to reduce variance.

3. **Evolutionary algorithm (EA) formulation**  
   *Population* `P = {a^{(1)}, …, a^{(N)}}`.  
   *Evaluation*: compute `R(a^{(i)})` for each individual.  
   *Selection*: keep the top `k` individuals (elitism).  
   *Variation*: for each new child, pick a parent `p` from the elite, apply mutation `M(p)` (randomly change one token) or crossover `C(p, q)` with another elite `q`.  
   *Constraint handling*: if `Cost(child) > budget`, discard or repair the child before evaluation.

4. **Proxy training tricks**  
   *Weight sharing*: all sampled architectures share a supernet’s weights; training the supernet once provides a cheap estimate of `Acc(a)`.  
   *Early‑stop*: stop training a child when its intermediate validation loss exceeds a threshold, saving compute.  

5. **Final retraining**  
   After the search finishes, the best discovered architecture is trained from scratch with the full dataset and a standard training schedule to obtain the final performance.

## Worked example  

Below is a minimal RL‑based NAS loop that searches over two‑layer MLPs with hidden sizes drawn from `{32, 64, 128}`. The reward penalises models with more than 10 k parameters.

```python
import torch, random, numpy as np
from torch import nn, optim

# 1. Search space: hidden size for each of two layers
sizes = [32, 64, 128]

def build_model(s1, s2):
    return nn.Sequential(
        nn.Linear(784, s1), nn.ReLU(),
        nn.Linear(s1, s2), nn.ReLU(),
        nn.Linear(s2, 10)
    )

def param_count(model):
    return sum(p.numel() for p in model.parameters())

def reward(model, val_acc):
    cost = param_count(model)
    penalty = 0.0 if cost <= 10_000 else 0.2 * (cost - 10_000) / 10_000
    return val_acc - penalty

# 2. Simple controller: uniform random sampling (placeholder for RNN)
def sample_arch():
    return random.choice(sizes), random.choice(sizes)

# 3. Proxy training: 1 epoch on MNIST subset
def evaluate(s1, s2):
    model = build_model(s1, s2)
    opt = optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()
    # dummy data: 256 examples
    x = torch.randn(256, 784)
    y = torch.randint(0, 10, (256,))
    model.train()
    for _ in range(1):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    # validation accuracy on same batch (just illustrative)
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        acc = (pred == y).float().mean().item()
    return model, acc

# 4. Search loop
best_reward, best_arch = -1, None
for iter in range(30):
    s1, s2 = sample_arch()
    mdl, acc = evaluate(s1, s2)
    r = reward(mdl, acc)
    if r > best_reward:
        best_reward, best_arch = r, (s1, s2)
    print(f"Iter {iter:02d}: arch={s1}-{s2}, acc={acc:.3f}, reward={r:.3f}")

print("Best architecture:", best_arch, "reward:", best_reward)
```

Running this script yields a hidden‑size pair that balances accuracy and parameter budget. In practice the controller would be an RNN trained with the REINFORCE gradient shown earlier, and the evaluation would use weight sharing across many architectures.

## When to use it and trade‑offs  

| Scenario | Preferred method | Reason | Typical cost |
|----------|------------------|--------|--------------|
| Small search space, tight latency budget | Evolutionary search with hard constraints | Easy to enforce constraints, parallel evaluation | Moderate (GPU hours) |
| Large, hierarchical space (cells, blocks) | RL controller with weight sharing | Learns a policy that generalises across many cells | High upfront compute, but amortised over many runs |
| Limited compute, need quick prototype | Random search or Bayesian optimisation (as baseline) | Simpler to implement, lower variance | Low |
| Need reproducible, hardware‑aware models | Multi‑objective EA (accuracy vs. FLOPs) | Directly optimises Pareto front | Higher memory for population |

Key trade‑offs:

* **Compute vs. quality** – Full training of each candidate yields accurate rewards but is infeasible; proxy methods introduce bias.  
* **Search space design** – Too expressive a space leads to noisy rewards; too restrictive may miss optimal designs.  
* **Constraint handling** – Hard constraints (e.g., max latency) are easier with EA; RL often incorporates them as penalty terms, which can destabilise learning.  

## Common mistakes  

1. **Evaluating on the training set** – leads to over‑optimistic rewards and architectures that overfit. Always use a held‑out validation split or cross‑validation ([cross‑validation strategies](/library/concepts/cross-validation-strategies/)).  
2. **Neglecting the bias‑variance trade‑off** – searching only for higher accuracy can produce overly complex models that generalise poorly. Consider adding a regularisation penalty or limiting parameters.  
3. **Using a single cheap proxy for all tasks** – weight sharing works well for image classification but may mislead on NLP or graph data. Adjust the proxy to the domain.  
4. **Forgetting to reset random seeds** – reproducibility suffers; report the seed and population size.  
5. **Over‑engineering the controller** – a simple RNN often suffices; adding attention or complex hierarchies can increase variance without clear benefit.

## How interviewers test this  

* **Typical question**: “Explain the main components of a reinforcement‑learning based NAS system.”  
  *Strong answer*: Define search space, controller policy, reward formulation (accuracy ± cost), training loop, and mention weight sharing as a proxy. Highlight the REINFORCE gradient and baseline.  
* **Follow‑up**: “How would you enforce a latency budget?” – discuss penalty term in reward, or a hard filter before evaluation; compare to EA’s constraint handling.  
* **Scenario question**: “You have a limited GPU budget; which NAS method would you choose and why?” – Expect discussion of evolutionary algorithms with small populations, early‑stop, and possibly random search as a baseline.  
* **Depth probe**: “What are the pitfalls of using weight sharing?” – Answer should cover bias introduced by shared weights, the need for fine‑tuning the final architecture, and possible collapse to a single dominant path.  

Interviewers may also ask you to sketch pseudo‑code for the RL update or to compute the reward for a given architecture, testing both conceptual clarity and ability to translate formulas into code.

## Frequently asked questions  

### How does NAS differ from hyper‑parameter optimisation?  
NAS searches over discrete, structured spaces that define the network topology, while hyper‑parameter optimisation typically adjusts scalar settings (learning rate, regularisation strength). NAS can be viewed as a higher‑level extension of HPO.

### Why is weight sharing controversial?  
Weight sharing reduces compute by training a supernet once, but the shared weights may favour certain paths, biasing the reward estimates. The final architecture often needs full retraining to achieve true performance.

### Can NAS be applied to non‑vision tasks?  
Yes, but the search space must be adapted (e.g., include attention heads for NLP, message‑passing layers for graphs). The proxy evaluation may need task‑specific metrics rather than simple accuracy.

### What hardware constraints are commonly encoded?  
FLOPs, memory footprint, inference latency on target device, and power consumption. These are incorporated either as penalty terms in the reward or as hard filters during evolutionary selection.

### How do you avoid overfitting the validation set during NAS?  
Use a separate test set that is never queried during the search, or employ nested cross‑validation. Early‑stop criteria and regularisation of the controller policy also help.  

---
