---
title: Reinforcement learning core concepts
description: Learn core RL concepts—MDP, policy, value functions, Bellman equations, and policy gradients—through intuition, formulas, code, and interview tips.
track: ml-fundamentals
updated: 2026-12-10
review: passed
---
## Intuition  

Imagine a robot navigating a maze. At each cell it observes its surroundings (state), chooses a direction (action), and receives a signal (reward) such as +1 for reaching the exit or –0.1 for each step taken. Over many episodes the robot learns which moves tend to lead to higher total reward. This loop—state → action → reward → next state—is the essence of RL.  

An **MDP** (Markov Decision Process) formalises the problem: the future depends only on the current state and action, not on the full history. A **policy** is the agent’s strategy, mapping states to a distribution over actions. The **value function** quantifies how good a state (or state‑action pair) is under a particular policy, i.e., the expected return from that point onward. The **Bellman equations** express these expectations recursively, enabling dynamic programming or learning algorithms. Finally, **policy gradients** provide a way to optimise a parameterised policy directly by estimating the gradient of expected return with respect to its parameters.

## How it works  

### Markov Decision Process  

An MDP is a 5‑tuple *(S, A, P, R, γ)* where  

* `S` – finite set of states.  
* `A` – finite set of actions.  
* `P(s'|s,a)` – transition probability to next state `s'` given `(s,a)`.  
* `R(s,a,s')` – immediate reward received after transitioning.  
* `γ ∈ [0,1]` – discount factor that down‑weights distant rewards.  

The **Markov property** means `P(s'|s,a,history) = P(s'|s,a)`.

### Policy  

A stochastic policy `π(a|s;θ)` is a probability distribution over actions, often parameterised by a vector `θ`. A deterministic policy is a special case where `π` returns a single action with probability 1.

### Value Functions  

*State‑value*:  

`V^π(s) = E_π[ Σ_{t=0}^∞ γ^t R_{t+1} | S_0 = s ]`

*Action‑value*:  

`Q^π(s,a) = E_π[ Σ_{t=0}^∞ γ^t R_{t+1} | S_0 = s, A_0 = a ]`

Both expectations are taken over the stochasticity of the policy and the environment dynamics.

### Bellman Expectation Equations  

For any policy `π`:

`V^π(s) = Σ_a π(a|s) Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ V^π(s') ]`

`Q^π(s,a) = Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ Σ_{a'} π(a'|s') Q^π(s',a') ]`

These equations state that the value of a state equals the expected immediate reward plus the discounted value of the next state.

### Bellman Optimality Equations  

The optimal value functions `V*` and `Q*` satisfy:

`V*(s) = max_a Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ V*(s') ]`

`Q*(s,a) = Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ max_{a'} Q*(s',a') ]`

Dynamic programming methods (value iteration, policy iteration) solve these equations when the model is known.

### Policy Gradient Theorem  

When the model is unknown, we can directly optimise the policy parameters. Define the objective  

`J(θ) = E_{π_θ}[ Σ_{t=0}^∞ γ^t R_{t+1} ]`

The policy gradient theorem gives  

`∇_θ J(θ) = E_{π_θ}[ ∇_θ log π_θ(a|s) * Q^{π_θ}(s,a) ]`

In practice we replace `Q` with an estimator, often the **advantage** `A(s,a) = Q(s,a) - V(s)`. The REINFORCE algorithm uses Monte‑Carlo returns as unbiased but high‑variance estimates; actor‑critic methods combine a learned critic `V̂(s;w)` to reduce variance.

## Worked example  

Consider a tiny grid world with three states `S = {0,1,2}` and two actions `A = {L,R}`. The agent starts at state 0, wants to reach state 2 (reward +1), and receives –0.01 per step. Transitions are deterministic: `L` moves left, `R` moves right, staying in place at the edges. Discount `γ = 0.9`.

We implement a simple REINFORCE loop with a softmax policy parameterised by a weight vector `θ` of shape `(3,2)`.

```python
import numpy as np

states = np.arange(3)
actions = np.array([0, 1])          # 0 = L, 1 = R
gamma = 0.9
theta = np.zeros((3, 2))            # initialise to zero (uniform policy)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def policy(s):
    return softmax(theta[s])

def step(s, a):
    if a == 0:                      # L
        ns = max(0, s - 1)
    else:                           # R
        ns = min(2, s + 1)
    reward = 1.0 if ns == 2 else -0.01
    return ns, reward

def generate_episode():
    s = 0
    traj = []
    while True:
        probs = policy(s)
        a = np.random.choice(actions, p=probs)
        ns, r = step(s, a)
        traj.append((s, a, r))
        if ns == 2:                  # terminal
            break
        s = ns
    return traj

def reinforce(num_episodes=500, lr=0.1):
    for _ in range(num_episodes):
        traj = generate_episode()
        G = 0
        # compute returns backwards
        for s, a, r in reversed(traj):
            G = r + gamma * G
            # gradient of log‑policy (one‑hot minus probabilities)
            grad = -policy(s)
            grad[a] += 1
            theta[s] += lr * grad * G   # update
    return theta

theta_learned = reinforce()
print("Learned logits:\n", theta_learned)
```

After a few hundred episodes the logits for state 1 heavily favour action R, reflecting the optimal path `0 → 1 → 2`. The example illustrates the mechanics: sample actions, accumulate discounted returns, compute `∇ log π`, and update parameters.

## When to use it and trade‑offs  

| Situation | Preferred RL approach | Reasoning / trade‑off |
|-----------|----------------------|-----------------------|
| Small, fully known environment | Dynamic programming (value iteration) | Exact solution, but requires full transition model |
| Large state space, unknown dynamics | Model‑free policy gradient (e.g., REINFORCE, PPO) | Scales with function approximators; higher variance |
| Need stable learning with continuous actions | Actor‑critic with deterministic policy (DDPG) | Learns both value and policy; more complex implementation |
| Real‑time control with safety constraints | Model‑based RL or hybrid MPC‑RL | Exploits a learned model for planning, reduces sample cost |
| Sparse rewards | Reward shaping or intrinsic motivation | Improves signal; may bias optimal policy if not careful |

Choosing between value‑based (Q‑learning) and policy‑based methods hinges on action space size and the need for stochastic policies.

## Common mistakes  

1. **Violating the Markov assumption** – using features that depend on history without augmenting the state leads to biased value estimates.  
2. **Ignoring discount factor effects** – `γ` must be strictly less than 1 for convergence of value iteration; values very close to 1 slow convergence but do not cause divergence, while very low `γ` makes the problem overly myopic.  
3. **High variance gradient estimates** – forgetting to subtract a baseline (e.g., state value) makes REINFORCE unstable.  
4. **Incorrect reward scaling** – mixing large terminal rewards with tiny step penalties without normalisation can dominate learning.  
5. **Updating before episode ends** – using bootstrapped targets with incomplete trajectories yields biased Q‑updates.  

## How interviewers test this  

*Typical question*: “Explain the Bellman equation and how it leads to value iteration.”  
A strong answer: define the recursive relationship, show the update `V_{k+1}(s) = max_a Σ_{s'} P(s'|s,a)[R + γ V_k(s')]`, discuss convergence under contraction mapping, and mention computational cost `O(|S|^2|A|)`.  

*Follow‑ups*:  
- “What if the transition model is unknown?” → discuss model‑free methods and sample‑based Bellman backups.  
- “How does the policy gradient theorem avoid enumerating actions?” → point out the use of `∇ log π` and Monte‑Carlo estimates.  

Interviewers may also present a toy MDP and ask the candidate to write one iteration of value iteration on the board, or to sketch a simple REINFORCE update. Expect probing on variance reduction, choice of baseline, and the role of the discount factor.

## Frequently asked questions  

### What is the difference between `V(s)` and `Q(s,a)`?  
`V(s)` is the expected return when starting from `s` and following the policy thereafter. `Q(s,a)` adds the immediate action choice, representing the return of taking `a` now then following the policy. `Q` is useful for greedy action selection and for deriving `V` via `V(s)= Σ_a π(a|s) Q(s,a)`.

### When should I prefer a deterministic policy over a stochastic one?  
Deterministic policies are sufficient when the optimal action is unique and the environment is fully observable. Stochastic policies are advantageous in partially observable settings, for exploration, or when the optimal solution is a mixed strategy (e.g., in game theory).

### How does the discount factor `γ` affect learning?  
`γ` controls the trade‑off between immediate and future rewards. A small `γ` makes the problem myopic, simplifying learning but possibly ignoring long‑term benefits. A `γ` near 1 values future rewards but can increase variance and slow convergence.

### Why do policy gradient methods need a baseline?  
The baseline (commonly `V̂(s)`) does not change the expected gradient because `E[∇ log π * baseline]=0`. Subtracting it reduces variance, leading to more stable updates without
