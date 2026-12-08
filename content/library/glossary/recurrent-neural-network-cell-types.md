---
title: Recurrent neural network cell types
description: Learn the differences between vanilla RNN, LSTM, and GRU cells, their gating equations, and interview relevance in 350‑600 words
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
A recurrent neural network (RNN) cell is a small neural module that processes a sequence element and a hidden state, producing a new hidden state. Variants such as LSTM and GRU augment the vanilla cell with gates that control information flow, mitigating vanishing gradients and enabling long‑term dependencies.  

## Explanation  
The vanilla RNN updates its hidden state with  
`h_t = tanh(W_xh * x_t + W_hh * h_{t-1} + b_h)`.  
Because gradients flow through the recurrent weight `W_hh`, long sequences cause vanishing or exploding gradients, limiting learning of distant dependencies.  

LSTM introduces three gates—input `i_t`, forget `f_t`, and output `o_t`—and a cell state `c_t`:  
`i_t = σ(W_xi * x_t + W_hi * h_{t-1} + b_i)`  
`f_t = σ(W_xf * x_t + W_hf * h_{t-1} + b_f)`  
`o_t = σ(W_xo * x_t + W_ho * h_{t-1} + b_o)`  
`c_t = f_t ⊙ c_{t-1} + i_t ⊙ tanh(W_xc * x_t + W_hc * h_{t-1} + b_c)`  
`h_t = o_t ⊙ tanh(c_t)`.  
The cell state acts as a memory conveyor, and the gates decide what to write, forget, or read.  

GRU simplifies LSTM by merging forget and input gates into an update gate `z_t` and adding a reset gate `r_t`:  
`z_t = σ(W_xz * x_t + W_hz * h_{t-1} + b_z)`  
`r_t = σ(W_xr * x_t + W_hr * h_{t-1} + b_r)`  
`h̃_t = tanh(W_xh * x_t + W_hh * (r_t ⊙ h_{t-1}) + b_h)`  
`h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t`.  
GRU has fewer parameters than LSTM while retaining comparable performance on many tasks.  

## Example  
Consider a single time step with input `x_t = [0.5]`, previous hidden `h_{t-1} = [0.1]`, and weight matrices all set to 1 for simplicity.  
Vanilla RNN: `h_t = tanh(0.5 + 0.1) ≈ 0.537`.  

LSTM (with σ(x)=1/(1+e^{-x}), tanh(0.6)≈0.537):  
`i_t ≈ 0.645`, `f_t ≈ 0.645`, `o_t ≈ 0.645`, `c_t ≈ 0.645*0 + 0.645*0.5 ≈ 0.3225`, `h_t ≈ 0.645*0.3225 ≈ 0.208`.  

GRU:  
`z_t ≈ 0.645`, `r_t ≈ 0.645`, `h̃_t ≈ tanh(0.5 + 0.645*0.1) ≈ tanh(0.562) ≈ 0.51`, `h_t ≈ (1-0.645)*0.1 + 0.645*0.51 ≈ 0.366`.  

These numbers illustrate how gates modulate the contribution of past hidden states.  

## Why it matters in interviews  
Interviewers ask about RNN variants to assess understanding of sequence modelling challenges such as vanishing gradients. Expect questions on gate functions, parameter counts, and trade‑offs between LSTM and GRU. Demonstrating the ability to derive and implement gating equations shows depth in recurrent architectures.  

## Related terms  
- **Vanishing/exploding gradients** – gradient magnitude shrinks or grows exponentially over time steps.  
- **Bidirectional RNN** – processes sequence in both forward and reverse directions.  
- **Attention mechanism** – weights past hidden states dynamically, often used with RNNs.  
- **Transformer encoder** – replaces recurrence with self‑attention for parallelism.  
- **Sequence‑to‑sequence model** – encoder–decoder architecture using RNN cells.  

### Frequently asked questions  
#### What is the main advantage of LSTM over vanilla RNN?  
LSTM’s gates maintain a separate cell state that can preserve information over many time steps, reducing vanishing gradients and enabling learning
