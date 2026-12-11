---
title: Early stopping criteria and monitoring metrics
description: Learn how patience, delta and validation metrics shape early stopping, with a concise Keras callback example and interview relevance.
track: deep-learning
updated: 2026-12-11
review: passed
---
Early stopping terminates training when a monitored metric stops improving, preventing over‑fitting. It relies on a patience window, a delta threshold, and a chosen validation metric.  

## Explanation  
During training, a validation metric (e.g., validation loss or accuracy) is recorded each epoch. If the metric does not improve by at least `delta` for `patience` consecutive epochs, training stops. The improvement condition can be written as:  

```
improvement = current_metric - best_metric
```

For a loss metric, training stops when `improvement > -delta` for `patience` epochs; for accuracy, when `improvement < delta`. The `patience` parameter allows the optimiser to recover from temporary plateaus, while `delta` guards against noise.  

Choosing the validation metric depends on the task. For classification, validation accuracy or cross‑entropy loss are common; for regression, mean‑squared error or R². The metric should reflect the true objective and be monotonic with model quality.  

## Example  
```python
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    min_delta=0.001,
    restore_best_weights=True
)

model.fit(
    x_train, y_train,
    epochs=100,
    validation_data=(x_val, y_val),
    callbacks=[early_stop]
)
```
If `val_loss` does not decrease by at least `0.001` for 5 epochs, training stops and the weights from the epoch with the lowest `val_loss` are restored.  

## Why it matters in interviews  
Interviewers expect candidates to explain how early stopping balances bias and variance, and to justify choices of `patience`, `delta`, and the validation metric. Demonstrating a clear understanding of the stopping rule and its impact on generalisation shows depth in practical model training.  

## Related terms  
- **Learning rate schedulers** – adjust the step size during training, often compared to early stopping for controlling over‑fitting.  
- **Model checkpointing** – saves model weights at intervals, enabling recovery after early stopping.  
- **Validation curves** – plots of training vs validation metrics, useful for diagnosing over‑fitting.  
- **Batch normalization** – stabilises training, which can affect the shape of validation curves.  
- **Gradient clipping** – prevents exploding gradients, indirectly influencing when a metric plateaus.  

## Frequently asked questions  

### What happens if `patience` is set too high?  
Training may continue for many epochs after the model has stopped improving, wasting compute and risking over‑fitting.  

### Can I use multiple metrics for early stopping?  
Keras allows monitoring a single metric; to combine metrics, implement a custom callback that computes a composite score.  

### Is `min_delta` always necessary?  
Not required, but it helps ignore small fluctuations due to noise, making the stopping decision more robust.
