---
title: Early stopping criteria and validation curves
description: Learn how early stopping uses validation loss curves to detect over‑fitting, set patience, and balance training time versus generalisation.
track: deep-learning
updated: 2026-12-12
review: passed
---
## Intuition  

During training a neural network reduces training loss monotonically, but validation loss typically follows a U‑shaped curve: it falls while the model learns useful patterns, then rises once the model starts fitting noise. Early stopping watches this curve and stops before the rise, keeping the parameters at the point of best validation performance. The method is analogous to a “guard rail” that prevents the optimiser from driving past the optimum on the validation surface.

Patience encodes how tolerant we are to temporary plateaus or minor fluctuations caused by stochastic optimisation. A small patience may stop too early on noisy validation signals; a large patience wastes epochs that could over‑fit. The right patience balances statistical noise against the risk of over‑fitting.

## How it works  

1. **Split data** – reserve a validation set that is never used for gradient updates.  
2. **Define a monitor metric** – most commonly `val_loss`; for classification `val_accuracy` can also be used.  
3. **Initialize bookkeeping**  
   * `best_score = +inf` (for loss) or `-inf` (for accuracy)  
   * `best_epoch = 0`  
   * `wait = 0` – counts epochs since last improvement.  
4. **Training loop (epoch = 1…N)**  
   * Compute training loss, back‑propagate, update weights.  
   * Evaluate the monitor metric on the validation set.  
   * **Improvement test** – for loss: `if val_loss < best_score - delta:`  
     * `best_score = val_loss`  
     * `best_epoch = epoch`  
     * `wait = 0` (reset)  
     * optionally save a checkpoint of the model.  
   * **No improvement** – increment `wait`.  
   * **Patience check** – if `wait >= patience`, break the loop.  
5. **Return** the checkpoint from `best_epoch` (or the current model if no checkpoint was saved).  

Key formulas (plain text):  

* Improvement condition: `val_metric < best_score - delta` for loss, `val_metric > best_score + delta` for accuracy.  
* Patience trigger: `wait >= patience`.  

`delta` (often called `min_delta`) is a small positive constant that defines a meaningful improvement, e.g. `1e-4`. It guards against stopping on fluctuations smaller than measurement noise.

## Worked example  

```python
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import random_split, DataLoader, TensorDataset

# Dummy regression data
X = torch.randn(2000, 20)
y = X @ torch.randn(20, 1) + torch.randn(2000, 1) * 0.1
dataset = TensorDataset(X, y)

# 80/20 split
train_set, val_set = random_split(dataset, [1600, 400])
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=256)

model = nn.Sequential(nn.Linear(20, 64),
                      nn.ReLU(),
                      nn.Linear(64, 1))
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

patience = 5
min_delta = 1e-4
best_val = float('inf')
wait = 0
best_state = None

for epoch in range(1, 101):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    # validation
    model.eval()
    with torch.no_grad():
        val_losses = [criterion(model(xb), yb).item() for xb, yb in val_loader]
    val_loss = sum(val_losses) / len(val_losses)

    print(f'Epoch {epoch:02d} – val_loss {val_loss:.5f}')

    # early‑stopping logic
    if val_loss < best_val - min_delta:
        best_val = val_loss
        best_state = model.state_dict()
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f'Stopping at epoch {epoch}; best val_loss {best_val:.5f}')
            break

# load best parameters
model.load_state_dict(best_state)
```

In this run the training stopped after 23 epochs because the validation loss stopped improving for 5 consecutive epochs. The plot of `val_loss` would show a clear minimum around epoch 18‑20, illustrating the typical validation curve.

## When to use it and trade‑offs  

| Situation | Benefits of early stopping | Drawbacks / trade‑offs |
|-----------|----------------------------|------------------------|
| Small to medium datasets | Reduces over‑fitting without extra regularisers; saves compute | Validation set reduces data available for training; may need larger patience on noisy tasks |
| Large‑scale training (e.g., ImageNet) | Can cut billions of unnecessary FLOPs | Validation evaluation itself becomes expensive; often combined with learning‑rate schedules instead |
| Hyper‑parameter search | Provides a cheap stop‑criterion, speeds up grid/random search | Early stop may hide the true capacity of a configuration, leading to sub‑optimal selections |
| Non‑stationary data (e.g., streaming) | Not appropriate; the validation distribution drifts, making the “best” point ambiguous | Requires continual re‑evaluation or adaptive patience |

Early stopping pairs well with other regularisation tools such as dropout, weight decay, or batch normalization. It is also complementary to learning‑rate schedulers; a common pattern is to decay the learning rate on plateau and stop when the plateau persists beyond patience.

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using the same data for training and validation | Validation loss no longer reflects generalisation → early stopping never triggers | Reserve a true hold‑out set or use k‑fold validation |
| Setting `patience = 0` | Stops at the first non‑improvement, which is often just stochastic noise | Choose `patience` based on expected validation variance (e.g., 5–10 epochs) |
| Forgetting `min_delta` | Tiny fluctuations trigger resets, leading to overly long training | Set `min_delta` to a fraction of the typical validation loss scale |
| Restoring the *current* model instead of the *best* checkpoint | You may return a model that has already over‑fitted | Save `best_state_dict` whenever an improvement occurs |
| Monitoring training loss instead of validation loss | Training loss is monotonic; early stopping would never fire | Always monitor a metric that is evaluated on unseen data |

## How interviewers test this  

*Typical question*: “Explain early stopping. How would you implement it in PyTorch?”  
A strong answer: define the validation curve, describe the patience and min‑delta logic, mention saving the best checkpoint, and show a concise code sketch.  

*Follow‑up probes*:  
- “What are the risks of using a very small validation set?” – discuss variance and bias, possible need for cross‑validation.  
- “How does early stopping interact with learning‑rate schedulers?” – explain that schedulers can reduce the learning rate on plateau, while early stopping terminates training after a prolonged plateau.  
- “Can you combine early stopping with other regularisers? Why would you?” – mention complementary effects, e.g., dropout reduces co‑adaptation, early stopping caps over‑fitting.  

Interviewers may also present a plot of training/validation loss and ask the candidate to identify the epoch where early stopping should trigger, or to choose an appropriate patience given the noise level.

## Frequently asked questions  

### How do I choose the patience value?  
Start with a value equal to 5–10% of the expected number of epochs, then adjust based on the smoothness of the validation curve. If the curve is noisy, increase patience; if it is smooth, a smaller patience suffices.

### Should I use early stopping for classification accuracy instead of loss?  
Both are valid. Accuracy is less sensitive to small changes, so you may need a larger `min_delta` or patience. Loss provides a smoother signal, especially for imbalanced datasets.

### Does early stopping replace weight decay or dropout?  
No. Early stopping is itself a regularisation technique implemented via a stopping criterion; it does **not** replace other regularisers such as weight decay or dropout, but can be used alongside them.

### What if my validation loss never improves after the first epoch?  
This may indicate a learning‑rate that is too high, a model that is too shallow, or a data split that is too small. Diagnose by checking training loss, trying a smaller learning rate, or enlarging the validation set.

### Can early stopping be used for unsupervised or self‑supervised training?  
Yes, if you have a proxy validation metric (e.g., contrastive loss on a held‑out batch). The same patience logic applies, though the metric may be noisier, so a larger patience is advisable.  

---  

*Related concepts*: see [Learning rate schedulers in practice](/library/concepts/learning-rate-schedulers-practice/) for complementary plateau‑based decay, and [Dropout as a Bayesian approximation](/library/concepts/dropout-bayesian-approximation/) for additional regularisation strategies.
