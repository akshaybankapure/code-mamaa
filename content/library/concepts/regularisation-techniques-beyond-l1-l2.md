---
title: Regularisation techniques beyond L1/L2
description: Learn why dropout, early stopping, data augmentation, and weight decay matter, how they work, practical examples, trade‑offs, and interview tips.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
What regularisation techniques beyond L1/L2 aim to do is to reduce over‑fitting by limiting model capacity or by injecting useful noise during training. They are essential for achieving good generalisation, especially in deep learning where parameter counts are huge.

## Intuition

* **Dropout** – randomly disables a fraction of neurons each forward pass, forcing the network to spread predictive information across many pathways instead of relying on a few dominant units.  
* **Early stopping** – monitors performance on a validation set and halts training before the model starts to memorise noise, acting like a time‑based capacity constraint.  
* **Data augmentation** – synthetically expands the training set with label‑preserving transformations, reducing the model’s tendency to fit idiosyncrasies of the original data.  
* **Weight decay** – adds a penalty proportional to the squared magnitude of weights (L2) to the loss, shrinking parameters toward zero and smoothing the hypothesis space.  

All four address the **bias‑variance trade‑off** by increasing bias slightly while substantially lowering variance, leading to lower expected test error.  

## How it works

### Dropout
1. Choose a dropout probability `p` (commonly 0.2–0.5).  
2. For each mini‑batch, sample a binary mask `M ~ Bernoulli(1‑p)` of the same shape as the layer’s activations.  
3. Compute the forward pass as `â = M ⊙ a`, where `⊙` denotes element‑wise multiplication.  
4. At test time, use the full network but scale the outgoing weights by `1‑p` (or equivalently, keep the mask but set `p=0`).  

The expected activation remains unchanged: `E[â] = (1‑p) a`.

### Early stopping
1. Split the data into training and validation sets (or use cross‑validation).  
2. After each epoch, compute validation loss `L_val`.  
3. Keep track of the best `L_val` seen so far and the epoch index `t_best`.  
4. If `L_val` has not improved for `patience` epochs, stop training and restore the parameters from `t_best`.  

Early stopping can be seen as adding an implicit regularisation term that penalises model complexity proportional to training time.

### Data augmentation
1. Define a set of label‑preserving transforms `T = {t1, t2, …}` (e.g., random crop, horizontal flip, colour jitter).  
2. For each input `x` in a mini‑batch, sample a transform `t ~ Uniform(T)` and replace `x` with `t(x)`.  
3. Train on the transformed batch as usual.  

Mathematically, the training objective becomes an expectation over the augmentation distribution: `min_θ E_{(x,y)∼D} E_{t∼T} [ℓ(f_θ(t(x)), y)]`.

### Weight decay
Add a penalty term to the loss:  
`L_total(θ) = L_data(θ) + λ * sum_i θ_i^2`  
where `λ` is the decay coefficient.  

During gradient descent, the update becomes:  
`θ ← θ - η (∇L_data + 2λθ)`  
which is equivalent to scaling weights by `(1 - 2ηλ)` before the usual gradient step.  

## Worked example

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets

# Simple CNN on MNIST with dropout, early stopping, and weight decay
transform = transforms.Compose([
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),  # data augmentation
    transforms.ToTensor()
])

train_set = datasets.MNIST(root='.', train=True, download=True, transform=transform)
val_set   = datasets.MNIST(root='.', train=False, download=True,
                          transform=transforms.ToTensor())

train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
val_loader   = torch.utils.data.DataLoader(val_set, batch_size=256)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 32, 3, 1)
        self.dropout = nn.Dropout(p=0.3)          # dropout
        self.fc = nn.Linear(26*26*32, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = self.dropout(x)                      # applied during training only
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = Net()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4)  # weight decay

best_val = float('inf')
patience, wait = 5, 0

for epoch in range(50):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    # validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            val_loss += criterion(model(xb), yb).item()
    val_loss /= len(val_loader)

    print(f'Epoch {epoch:02d} val loss {val_loss:.4f}')

    # early stopping check
    if val_loss < best_val:
        best_val = val_loss
        best_state = model.state_dict()
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print('Early stopping')
            model.load_state_dict(best_state)
            break
```

The script demonstrates all four techniques in a compact form. With `p=0.3`, `weight_decay=1e-4`, and `patience=5`, the model typically reaches ~98 % test accuracy on MNIST while avoiding over‑fitting.

## When to use it and trade‑offs

| Technique          | Best suited for                     | Primary benefit                | Main cost / limitation                              |
|--------------------|-------------------------------------|--------------------------------|------------------------------------------------------|
| Dropout            | Fully‑connected or dense layers in deep nets | Reduces co‑adaptation of neurons | Slower convergence; may hurt small datasets        |
| Early stopping    | Any iterative learner with a validation split | Prevents over‑training          | Requires a reliable validation set; may stop before full optimisation |
| Data augmentation  | Vision, audio, text (with appropriate transforms) | Expands effective data size     | Needs domain‑specific transforms; can introduce label noise if mis‑applied |
| Weight decay       | Linear models, deep nets, especially with SGD | Encourages smaller weights, smoother solutions | Hyperparameter `λ` sensitive; too large harms under‑fitting |

Combine techniques judiciously: dropout and weight decay together can be redundant for the same layer, while early stopping works well with any regulariser.

## Common mistakes

* **Applying dropout at test time** – the mask should be disabled; otherwise predictions become stochastic and accuracy drops.  
* **Using a too‑large dropout rate** – e.g., `p>0.7` often destroys useful signal, especially in shallow networks.  
* **Early stopping on the training loss** – defeats the purpose; monitor a held‑out metric instead.  
* **Augmenting without preserving labels** – rotating a digit ‘6’ by 180° turns it into ‘9’, which changes the class.  
* **Setting weight decay too high** – drives weights to near zero, effectively under‑parameterising the model.  
* **Neglecting to reset optimizer state after early stopping** – momentum buffers may retain information from the over‑fitted phase.

## How interviewers test this

* **Typical question**: “Explain dropout and why it works.” A strong answer mentions random neuron masking, the expectation that keeps activations unchanged, and the bias‑variance perspective.  
* **Follow‑up**: “How would you implement dropout in PyTorch?” – expect code snippet or reference to `nn.Dropout`.  
* **Early stopping**: “What signals would you monitor and how would you choose patience?” – answer should discuss validation loss, possible use of a plateau detector, and trade‑off between training time and risk of stopping too early.  
* **Data augmentation**: “Give three augmentations for image classification and their effect on the data distribution.” – mention geometric (flip, rotate), colour jitter, and cutout, linking to label‑preserving property.  
* **Weight decay**: “How does weight decay differ from L2 regularisation?” – clarify that weight decay is the implementation of an L2 penalty in gradient‑based optimisation, and that some libraries (e.g., AdamW) decouple it from the adaptive moments.  
* **System design**: “Design a training pipeline for a limited‑data medical imaging task.” – expect a combination of augmentation, early stopping, and possibly a small weight decay, with justification referencing the bias‑variance trade‑off.

## Frequently asked questions

### How does dropout differ from ensembling?

Dropout can be interpreted as training an exponential number of thinned networks and averaging their predictions at test time. Unlike explicit ensembles, the models share weights, so the memory and compute overhead is minimal.

### Can early stopping be used with cross‑validation?

Yes. Perform early stopping within each fold using the fold‑specific validation set, then aggregate the selected models or their predictions. This preserves the unbiased estimate of generalisation.

### Does data augmentation always improve performance?

Not necessarily. If the augmentation distribution does not match the true data distribution, it can introduce bias. For example, aggressive random cropping on small objects may remove essential features.

### Why is weight decay sometimes called “L2 regularisation”?

Both add a term proportional to the sum of squared weights. The distinction lies in implementation: weight decay scales weights before the gradient step, while a naïve L2 term adds `2λθ` to the gradient. Modern optimisers like AdamW separate the two for better convergence.

### Is dropout useful for recurrent neural networks?

Standard dropout breaks temporal dependencies, so specialised variants (variational dropout, locked dropout) are preferred. They apply the same mask at every time step, preserving sequence structure.

### How do I choose the dropout probability?

Start with `p=0.2` for input layers and `p=0.5` for deeper hidden layers. Tune `p` as a hyperparameter, monitoring validation loss; larger models often tolerate higher `p`.
