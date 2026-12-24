---
title: Unsupervised representation learning methods
description: Learn interview‑ready questions and answers on autoencoders, contrastive loss, and evaluation of unsupervised representations, plus red‑flags to watch for.
track: ml-fundamentals
updated: 2026-12-24
review: passed
---
Unsupervised representation learning is a frequent topic for ML Engineer, Data Scientist, and AI/LLM Engineer roles. Junior interviews probe basic concepts; senior interviews expect design trade‑offs, debugging skills, and integration with downstream tasks. Use this page to rehearse concise answers, anticipate follow‑ups, and spot common pitfalls.  

## What interviewers are looking for
- Clear definition of autoencoders, contrastive learning, and why they are used.  
- Ability to relate loss design to representation quality.  
- Understanding of evaluation metrics that do not rely on labels (e.g., linear probing, clustering scores).  
- Insight into regularisation, optimisation stability, and scalability.  
- Experience designing end‑to‑end pipelines that combine unsupervised pre‑training with downstream fine‑tuning.  

## Interview questions and answers  

### 1. What is the core objective of an autoencoder, and how does it differ from PCA?  
A vanilla autoencoder learns a non‑linear mapping `f_encoder` that compresses input `x` into a latent vector `z`, and a decoder `f_decoder` that reconstructs `x̂`. The training objective minimises reconstruction loss, typically mean‑squared error `||x‑x̂||²`. Unlike PCA, which finds a linear subspace by eigen‑decomposition, an autoencoder can capture complex manifolds because both encoder and decoder are neural networks with non‑linear activations. However, without constraints the latent space may be unstructured, so regularisation (e.g., sparsity or KL divergence) is often added.  
**Follow‑up:** How would you encourage the latent space to follow a known distribution?  

### 2. Explain the role of the KL‑divergence term in a Variational Autoencoder (VAE).  
In a VAE the encoder outputs parameters of a Gaussian `q(z|x)`. The loss combines reconstruction error with a KL‑divergence `KL(q(z|x) || p(z))` where `p(z)` is a standard normal prior. This term penalises deviation from the prior, forcing the latent distribution to be roughly isotropic and continuous, which enables sampling and interpolation. It also acts as a regulariser, mitigating over‑fitting by limiting the amount of information each dimension can carry.  
**Follow‑up:** What happens if the KL weight is set too high?  

### 3. Contrastive learning relies on a particular loss formulation. Write the basic InfoNCE loss and explain its intuition.  
`L = -log ( exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) )` where `z_i` and `z_j` are embeddings of two augmented views of the same sample, `z_k` are embeddings of other samples in the batch, `sim` is cosine similarity, and `τ` is a temperature scalar. The loss encourages positive pairs to have higher similarity than all negatives, effectively pulling together views of the same instance while pushing apart different instances. It approximates a bound on mutual information between views, driving the encoder to capture features invariant to the augmentations.  
**Follow‑up:** Why is a large batch size often beneficial for contrastive training?  

### 4. How would you debug a situation where a contrastive model collapses to trivial solutions (all embeddings identical)?  
First, verify that augmentations produce sufficiently diverse views; identical augmentations remove the learning signal. Next, check the temperature `τ`; a very high value flattens the softmax, reducing gradient magnitude. Inspect the optimizer settings – a learning rate that is too low can stall training, while a too‑high rate may cause instability. Finally, ensure that the batch contains enough negative samples; using a small batch without a memory bank can lead to insufficient contrast. Adding a projection head can also help, as it provides a richer space for the contrastive objective.  
**Follow‑up:** What regularisation technique can explicitly prevent collapse?  

### 5. Describe linear probing as an evaluation method for unsupervised representations.  
Linear probing freezes the pre‑trained encoder and trains a simple linear classifier (or regressor) on a small labelled downstream dataset. Performance of the linear model reflects how linearly separable the useful information is in the learned latent space. High accuracy indicates that the encoder has captured discriminative features without task‑specific fine‑tuning. It is computationally cheap and isolates representation quality from downstream optimisation.  
**Follow‑up:** How would you compare two encoders using this metric statistically?  

### 6. What clustering metric is commonly used to assess representation quality, and what does it measure?  
The **Adjusted Rand Index (ARI)** compares the agreement between cluster assignments produced on the latent vectors and ground‑truth class labels, correcting for chance. ARI ranges from -1 (worse than random) to 1 (perfect match). It evaluates whether the geometry of the latent space groups similar instances together, independent of the specific clustering algorithm.  
**Follow‑up:** When would you prefer Normalised Mutual Information over ARI?  

### 7. In practice, how do you choose between a deterministic autoencoder and a VAE for a downstream task?  
If the downstream task requires sampling new data (e.g., generative modelling, data augmentation), a VAE’s probabilistic latent space is essential. For pure feature extraction where reconstruction fidelity and compactness matter, a deterministic autoencoder often yields sharper reconstructions and may learn more discriminative embeddings. Consider also training stability: VAEs can suffer from posterior collapse, especially with powerful decoders, whereas deterministic autoencoders are simpler to optimise.  
**Follow‑up:** How could you mitigate posterior collapse in a VAE?  

### 8. Explain how contrastive learning can be combined with a reconstruction loss in a single model.  
A hybrid model may share an encoder that feeds both a contrastive head (projection MLP) and a decoder. The total loss is `L = λ_contrastive * L_contrastive + λ_recon * L_recon`. The contrastive term enforces invariance to augmentations, while the reconstruction term preserves low‑level details. Balancing the two coefficients lets the model learn representations that are both semantically rich and faithful to the input, useful for tasks like downstream segmentation where spatial detail matters.  
**Follow‑up:** What risk does a high reconstruction weight pose for contrastive objectives?  

### 9. Discuss the impact of batch normalisation versus layer normalisation in contrastive frameworks.  
Batch Normalisation (BN) computes statistics across the batch, which can leak information about other samples and inadvertently provide a shortcut for the contrastive loss, especially with small batches. Layer Normalisation (LN) normalises across features per sample, avoiding this leakage and making the training more stable across varying batch sizes. Consequently, many recent contrastive pipelines replace BN with LN or Group Normalisation to reduce dependence on large batches.  
**Follow‑up:** How would you modify the loss if you must keep BN?  

### 10. A senior engineer is asked to design an unsupervised pre‑training pipeline for a multimodal dataset (image + text). Outline the high‑level architecture and key design choices.  
Start with two modality‑specific encoders (e.g., ResNet for images, BERT‑style transformer for text). Project both outputs into a shared latent space using modality‑specific projection heads. Apply a symmetric contrastive loss (e.g., CLIP’s InfoNCE) that treats each image–text pair as positives and all other cross‑modal pairs as negatives. Include temperature annealing and a large batch or memory bank for sufficient negatives. Optionally add a reconstruction branch per modality to preserve modality‑specific details. Regularise with weight decay and dropout, and validate representation quality via linear probing on downstream tasks such as image classification and text sentiment analysis.  
**Follow‑up:** How would you handle missing modalities during training?  

### 11. What are the limitations of using only unsupervised metrics (e.g., linear probe accuracy) to judge representation quality?  
Unsupervised metrics capture only a subset of downstream performance; linear probes assume linear separability, which may not hold for more complex tasks. They also ignore task‑specific constraints such as latency, memory, or calibration. Moreover, high probe scores can be achieved by over‑fitting to the probe dataset, especially if the probe data is large relative to the pre‑training set, leading to misleading conclusions about generalisation. Complementary evaluation with few‑shot fine‑tuning and downstream task‑specific metrics is recommended.  
**Follow‑up:** Which evaluation strategy would you add to address these concerns?  

### 12. Explain how the “stop‑gradient” trick is used in SimCLR and why it matters.  
*Correction:* SimCLR does **not** use a stop‑gradient; gradients flow through both augmented views. The stop‑gradient trick is employed in methods such as BYOL or SimSiam, where one view is treated as a target network and its gradients are blocked to avoid collapse. In SimCLR, both views are passed through the same encoder and projection head, and the contrastive loss updates the encoder parameters from both sides.  
**Follow‑up:** How does this differ from the momentum encoder used in MoCo?  

## Red flags in answers
- Claiming that autoencoders always produce disentangled features without mentioning regularisation.  
- Stating that contrastive loss “maximises similarity” without acknowledging the role of negatives.  
- Ignoring the temperature hyperparameter or batch size when discussing InfoNCE.  
- Suggesting that linear probing alone proves representation quality for all downstream tasks.  
- Confusing KL‑divergence in VAEs with a reconstruction loss term.  
- Over‑generalising that larger batches are always better, without noting memory constraints or diminishing returns.  
- Failing to mention evaluation pitfalls such as over‑fitting the probe dataset.
