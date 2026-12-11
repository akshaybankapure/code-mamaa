---
title: Fine‑tuning vs feature extraction in transfer learning
description: Discover how fine‑tuning versus feature extraction works in transfer learning, when to freeze layers, and see a concise Keras example.
track: deep-learning
updated: 2026-12-11
review: passed
---
Fine‑tuning updates all weights of a pre‑trained model, whereas feature extraction freezes early layers and trains only the newly added top layers.  
## Explanation  
Fine‑tuning applies the gradient update `θ ← θ − η ∇_θ L(θ)` to every parameter θ in the network. This allows low‑level filters to adapt to the target domain, potentially improving accuracy when the source and target tasks differ significantly.  
Feature extraction keeps a subset of weights fixed: `θ_frozen = θ_pretrained`. Only the parameters of the added layers receive gradients. This reduces the number of learnable parameters, speeds up training, and lowers the risk of overfitting on small datasets.  
A common strategy is to freeze the first N layers (often the convolutional base) and train the classifier head. The choice of N depends on the similarity of the source and target domains and the size of the target dataset.  
## Example  
```python
import tensorflow as tf
# Load a pre‑trained ResNet50 without its top classifier
base = tf.keras.applications.ResNet50(include_top=False,
                                     weights='imagenet',
                                     input_shape=(224,224,3))

# Feature extraction: freeze all base layers
for layer in base.layers:
    layer.trainable = False

# Add a new classification head
x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
x = tf.keras.layers.Dense(256, activation='relu')(x)
output = tf.keras.layers.Dense(10, activation='softmax')(x)
model = tf.keras.Model(base.input, output)

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Fine‑tuning: unfreeze the last 10 layers
base.trainable = True
for layer in base.layers[:-10]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
```
The code shows both strategies in a single script, highlighting the minimal changes needed to switch from feature extraction to fine‑tuning.  
## Why it matters in interviews  
Interviewers probe your grasp of transfer learning trade‑offs: computational cost, overfitting risk, and dataset size. They may ask you to design a layer‑freezing schedule, justify the choice of learning rate, or explain how to avoid catastrophic forgetting. Demonstrating a clear understanding of when to freeze and when to fine‑tune signals practical experience with real‑world pipelines.  
## Related terms  
- **Pre‑training** – training a model on a large source dataset before transfer.  
- **Domain adaptation** – adjusting a model to a target domain with minimal data.  
- **Layer freezing** – setting `trainable=False` to stop weight updates.  
- **Learning rate decay** – reducing η during fine‑tuning to avoid large updates.  
- **Early stopping** – halting training when validation loss plateaus.  
- **Weight decay** – L2 regularisation applied during optimisation.  
- **Batch normalisation** – stabilises training by normalising layer inputs.  
## Frequently asked questions  
### What if the target dataset is very small?  
Feature extraction is usually safer; freezing early layers reduces the number of parameters to learn and mitigates overfitting.  
### How many layers should I unfreeze when fine‑tuning?  
A common heuristic is to unfreeze the last 10–20 % of layers, then gradually unfreeze more if validation improves.  
### Does fine‑tuning always outperform feature extraction?  
Not always. For very similar domains, feature extraction can match or exceed fine‑tuning while being faster and more stable.
