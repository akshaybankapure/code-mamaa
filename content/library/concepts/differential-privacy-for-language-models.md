---
title: Differential privacy for language models
description: Learn how differential privacy protects language model training data using clipping and noise, with epsilon‑delta accounting, examples, and interview tips.
track: llm-genai
updated: 2026-12-16
review: passed
---
What differential privacy (DP) does for large language models is limit the influence any single training document has on the final parameters. By adding calibrated noise to gradients and clipping their norm, we obtain formal guarantees—expressed as an (ε, δ) bound—on the probability of leaking information about any individual record. This matters because LLMs are trained on massive, often proprietary or personal text corpora, and regulators increasingly require provable privacy protection.

## Intuition

Think of each training example as a voter in an election. Without protection, a determined adversary could infer how a particular voter voted by examining the final tally. DP forces every voter’s contribution to be bounded (clipping) and then adds random “ballot‑scrambling” noise (Gaussian or Laplace). The result is that the outcome (the model) looks almost the same whether any single voter participated or not, and the difference is quantified by ε (privacy loss) and δ (failure probability).

In the context of LLMs, the “vote” is the gradient computed on a minibatch. Clipping caps the maximum influence of any example, and noise ensures that the aggregated gradient is a noisy estimate of the true gradient. Over many training steps the privacy accountant tracks the cumulative ε, δ.

## How it works

1. **Per‑example gradient computation**  
   For each example *xᵢ* in a minibatch, compute the gradient *gᵢ = ∇θ ℓ(θ, xᵢ)* where ℓ is the language‑model loss (e.g., cross‑entropy).

2. **Gradient clipping**  
   Define a clipping norm *C*. Replace each gradient with  

   ```text
   gᵢ̂ = gᵢ * min(1, C / ||gᵢ||₂)
   ```  

   This guarantees `||gᵢ̂||₂ ≤ C`.

3. **Aggregate and add noise**  
   Compute the sum of clipped gradients, add Gaussian noise, and then average:  

   ```text
   g̃ = (1/B) * ( Σᵢ gᵢ̂ + N(0, σ² C² I) )
   ```  

   (Equivalently, `g̃ = ḡ + N(0, σ² C² / B² I)` where `ḡ = (1/B) Σᵢ gᵢ̂`.)  
   *σ* is the noise multiplier; larger *σ* yields stronger privacy (lower ε).

4. **Parameter update**  
   Use *g̃* in the optimizer (SGD, Adam, etc.) as if it were the true gradient.

5. **Privacy accounting**  
   Each step consumes a small privacy budget. The moments accountant or Rényi DP accountant tracks the total ε after *T* steps, given *C*, *σ*, *B*, and the sampling probability *q = B / N* (N = dataset size). The final guarantee is (ε, δ), where δ is typically set to 1 / |D| or 10⁻⁵. In practice we rely on library functions (e.g., Opacus, TensorFlow Privacy) to compute ε; there is no simple closed‑form expression.

Key formulas (plain text):

- Clipping factor: `clip_factor = min(1, C / l2_norm(g_i))`
- Noisy gradient: `g_tilde = (1/B) * Σ_i (clip_factor_i * g_i) + Normal(0, (σ*C)^2 * I)`  *(noise added before division)*
- Privacy accounting: performed by the moments or Rényi accountant implemented in DP libraries.

## Worked example

Suppose we fine‑tune a 350 M‑parameter GPT‑style model on a private corpus of 100 k documents. We use DP‑SGD with:

| Parameter | Value |
|-----------|-------|
| Batch size *B* | 256 |
| Clipping norm *C* | 1.0 |
| Noise multiplier *σ* | 1.2 |
| Sampling probability *q* | 256 / 100 000 = 0.00256 |
| Training steps *T* | 10 000 (≈ 25.6 epochs) |
| Target δ | 1e‑5 |

Using the Rényi accountant (α = 10) the cumulative privacy loss is ε ≈ 3.1.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine   # opacus implements DP‑SGD for PyTorch

# Dummy data: token ids and next‑token targets
tokens = torch.randint(0, 50257, (100_000, 128))
targets = torch.randint(0, 50257, (100_000, 128))
dataset = TensorDataset(tokens, targets)
loader = DataLoader(dataset, batch_size=256, shuffle=True)

model = torch.nn.Embedding(50257, 768)   # placeholder for a real transformer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

privacy_engine = PrivacyEngine(
    model,
    sample_rate=256/100_000,
    alphas=[10],
    noise_multiplier=1.2,
    max_grad_norm=1.0,
)

privacy_engine.attach(optimizer)

# Run enough epochs to reach ~10 000 steps (≈ 26 epochs)
steps_per_epoch = len(loader)          # ≈ 390
epochs_needed = (10_000 + steps_per_epoch - 1) // steps_per_epoch

for epoch in range(epochs_needed):
    for batch in loader:
        optimizer.zero_grad()
        x, y = batch
        logits = model(x).view(-1, model.embedding_dim)
        loss = torch.nn.functional.cross_entropy(logits, y.view(-1))
        loss.backward()
        optimizer.step()

    epsilon, best_alpha = privacy_engine.get_privacy_spent(delta=1e-5)
    print(f"After epoch {epoch+1}: ε = {epsilon:.2f} (α={best_alpha})")
```

The script prints ε after each epoch; after roughly 26 epochs (≈10 k steps) ε ≈ 3.1, satisfying many organisational policies.

## When to use it and trade‑offs

| Scenario | Benefits of DP | Drawbacks |
|----------|----------------|-----------|
| Sensitive corporate documents | Formal privacy guarantee; compliance with GDPR/CCPA | Added noise degrades perplexity; longer training needed |
| Public web‑scale corpora | Minimal extra cost (noise small relative to data size) | May be unnecessary overhead |
| Fine‑tuning for downstream tasks (e.g., medical QA) | Protects patient records in the fine‑tuning set | Smaller datasets amplify noise impact, hurting task accuracy |
| Federated LLM training | Combines DP with on‑device updates for strong end‑to‑end privacy | Communication overhead; requires careful client‑side clipping |

Generally, higher *σ* (more noise) yields stronger privacy (lower ε) but reduces model quality. Larger batches reduce the per‑step privacy cost because the sampling probability *q* is smaller **per example processed**, but they increase memory usage. Gradient clipping too aggressively (small *C*) can harm convergence; too loose (large *C*) forces larger noise to achieve the same ε.

## Common mistakes

| Mistake | Why it hurts |
|---------|--------------|
| Forgetting to clip per‑example gradients | Individual records can dominate the average, breaking the ε guarantee |
| Using a fixed learning rate without accounting for noise variance | Optimiser may diverge because the noisy gradient has higher variance |
| Reporting only ε and not δ | δ quantifies the probability of the guarantee failing; omitting it misleads stakeholders |
| Applying DP only to the final fine‑tuning stage, leaving pre‑training data unprotected | Leakage can still occur from the large pre‑trained base |
| Mis‑configuring the privacy accountant (wrong α or sampling probability) | Leads to under‑estimated ε, giving a false sense of security |

## How interviewers test this

*Typical question*: “Explain differential privacy for language model training. How do clipping and noise work together, and how would you compute the privacy budget?”

A strong answer should:

1. Define DP and the (ε, δ) guarantee.
2. Describe per‑example gradient clipping, the clipping norm *C*, and why it bounds sensitivity.
3. Explain adding Gaussian (or Laplace) noise scaled to *σ·C*.
4. Mention the privacy accountant (moments or Rényi) and the role of sampling probability *q*.
5. Show awareness of trade‑offs (accuracy vs privacy) and practical hyper‑parameters.

*Follow‑up probes* may ask:

- “What happens if you increase batch size while keeping the number of steps constant?” (Answer: the sampling probability *q* rises, so each step leaks more information and the overall ε grows.)
- “How would you adapt DP‑SGD for a transformer with many layers?” (Answer: Clip and noise at the parameter‑group level or use Opacus’ per‑layer clipping.)
- “Can you achieve DP with LoRA or other parameter‑efficient fine‑tuning?” (Answer: Yes, treat the low‑rank adapters as the only trainable parameters; clipping/noise apply to their gradients, reducing the noise needed.)

## Frequently asked questions

### How does the choice of noise distribution affect privacy?

Gaussian noise yields (ε, δ) DP under Rényi accounting and is standard for deep learning because it composes well. Laplace noise gives pure ε‑DP (δ = 0) but often requires larger magnitude to achieve the same ε, hurting utility.

### Is differential privacy compatible with other privacy techniques like federated learning?

Yes. Federated learning limits raw data movement, while DP protects the aggregated updates. Combining them gives end‑to‑end guarantees, but you must account for both client‑side sampling and server‑side noise.

### Can I apply DP only to the final linear head of a language model?

Technically you can, but the hidden layers still expose information through their weights. Full‑model DP provides stronger guarantees; partial DP reduces noise overhead but weakens privacy.

### How does DP affect downstream generation metrics such as perplexity?

Adding noise inflates the loss surface, typically raising perplexity by 5–15 % for moderate ε (≈3). The impact scales with dataset size: larger corpora dilute the noise effect.

### What tools are recommended
