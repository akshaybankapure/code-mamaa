---
title: Sliding window pattern
description: Learn interview questions on the sliding window pattern for sequence data, covering fundamentals, complexity, coding, and senior‑level design.
track: ml-fundamentals
updated: 2026-12-24
review: passed
---
The sliding window technique is a staple in ML roles that involve time‑series, NLP, or any sequential data. Junior candidates may be asked to implement it; senior engineers are expected to discuss trade‑offs, optimisation, and integration with pipelines. Use this page to rehearse concepts, code snippets, and design discussions.

## What interviewers are looking for
- Clear definition of the sliding window and when it is appropriate.  
- Ability to analyse time and space complexity (typically O(n) time, O(k) space).  
- Correct implementation in Python, handling edge cases such as incomplete windows.  
- Understanding of how the pattern interacts with feature engineering, model input shapes, and streaming data.  
- Insight into extensions: variable‑size windows, overlapping vs non‑overlapping, and online updating.  
- Awareness of related concepts like [time‑series forecasting basics](/library/concepts/time-series-forecasting-basics/) and [feature engineering fundamentals](/library/concepts/feature-engineering-fundamentals/).

## Interview questions and answers

### 1. What is the sliding window pattern and why is it useful for sequence data?
A sliding window maintains a fixed‑size subset of consecutive elements as it moves across a sequence, enabling O(n) computation of aggregates that would otherwise require O(n · k) time. It is useful for calculating rolling statistics, generating fixed‑length inputs for models, and reducing memory when processing streams.  
**Follow-up:** How would you adapt the pattern for a variable‑length window?

### 2. Write a Python function that returns all length‑k windows of a list.
```python
def windows(seq, k):
    """Return a list of all consecutive windows of length k."""
    return [seq[i:i+k] for i in range(len(seq) - k + 1)]
```
The function runs in **O(n · k) time** because each of the (n‑k+1) slices copies *k* elements, and it uses **O(n · k) total space** for the list of windows (each slice occupies O(k) space).  
**Follow-up:** How can you avoid the copy to achieve true O(1) extra space?

### 3. Explain how you would compute a rolling mean without recomputing the sum each time.
Maintain a running sum `s`. For each step, add the new element and subtract the element leaving the window: `s += seq[i] - seq[i-k]`. The mean is `s / k`. This yields O(n) time and O(1) extra space.  
**Follow-up:** How does this change for a rolling median?

### 4. What is the time and space complexity of generating all overlapping windows of size k from an array of length n?
- **If you materialise every window as a separate list** (as in the `windows` function above), the operation costs **O(n · k) time** and **O(n · k) space** because each window is copied.  
- **If you generate windows lazily** (e.g., via an iterator or generator), each element is visited a constant number of times, giving **O(n) time** and **O(k) space** for the current buffer.  

**Follow-up:** When would you choose to store all windows versus streaming them?

### 5. How does the sliding window pattern relate to feature engineering for time‑series models?
It converts a raw series into a matrix where each row is a window, enabling models that expect fixed‑dimensional input (e.g., linear regression, CNNs). It also allows inclusion of lag features, moving averages, or differencing within the same window, directly supporting the concepts in [feature engineering fundamentals](/library/concepts/feature-engineering-fundamentals/).  
**Follow-up:** How would you handle non‑stationary data when using windows?

### 6. Implement a sliding‑window generator that yields windows lazily for a large file.
```python
import collections
import itertools

def window_generator(iterable, k):
    """Yield successive windows of length k from an iterable without loading it all into memory."""
    it = iter(iterable)
    window = collections.deque(itertools.islice(it, k), maxlen=k)
    if len(window) == k:
        yield list(window)          # copy if a concrete list is needed
    for item in it:
        window.append(item)
        yield list(window)          # each yield is O(k) time and space
```
Using a `deque` with `maxlen` provides O(1) amortised updates and avoids loading the whole file into memory.  
**Follow-up:** How would you modify this for a variable‑size window based on a condition?

### 7. Describe a scenario where a non‑overlapping (stride > 1) window is preferable.
When training a model on independent segments—e.g., speech phoneme classification—non‑overlapping windows reduce correlation between samples, improving statistical efficiency and speeding up training. It also matches hardware constraints where batch processing prefers distinct chunks.  
**Follow-up:** How would you compute the effective sample size in this case?

### 8. How can you extend the sliding window to work with streaming data that never ends?
Maintain the current window in a fixed‑size buffer (e.g., `deque`). As each new datum arrives, push it, pop the oldest, and update any aggregates incrementally. This enables online inference and aligns with concepts in real‑time anomaly detection.  
**Follow-up:** What challenges arise for model retraining with an infinite stream?

### 9. Compare the sliding window approach to using convolutional layers for sequence modeling.
Both apply a fixed‑size kernel across a sequence, but sliding windows are explicit data transformations performed before the model, while convolutions embed the operation inside the network and learn kernel weights. Sliding windows give deterministic features (e.g., mean, std), whereas convolutions can learn complex patterns but require more data and compute.  
**Follow-up:** When would you combine both techniques?

### 10. Discuss the impact of window size on bias‑variance trade‑off in a time‑series predictor.
A small window may under‑capture temporal dependencies, leading to high bias; a large window includes more context but increases variance due to noisy distant observations. Selecting *k* is therefore a bias‑variance optimisation problem, often tuned via cross‑validation ([cross‑validation strategies](/library/concepts/cross-validation-strategies/)).  
**Follow-up:** How would you automate window‑size selection?

### 11. How would you modify the sliding window to handle irregular time stamps?
First, resample the series onto a regular grid (e.g., using interpolation) or define windows based on time duration rather than count. Then apply the standard pattern on the resampled data. This decouples irregularity from the window logic.  
**Follow-up:** What are the pitfalls of interpolation for downstream models?

### 12. Design a pipeline that uses sliding windows for feature extraction, model training, and online inference.
1. **Ingestion:** Stream raw events.  
2. **Windowing:** `deque` buffer of size *k*, update aggregates incrementally.  
3. **Feature extraction:** Compute rolling statistics, lag values, and optional Fourier coefficients.  
4. **Model:** Train a lightweight model (e.g., linear regression) on the extracted matrix; store parameters.  
5. **Inference:** For each new window, compute features on‑the‑fly and feed to the model for prediction.  
The pipeline can be orchestrated with a framework like Apache Beam or a simple Python async loop.  
**Follow-up:** How would you monitor drift in this online system?

### 13. Explain how you would parallelise sliding‑window computation on a large dataset.
Partition the sequence into overlapping chunks where each chunk includes *k‑1* extra elements from the previous partition to preserve window continuity. Process each chunk independently (e.g., with multiprocessing or Spark `map`). After processing, discard duplicate windows at partition boundaries. This yields near‑linear speed‑up while maintaining correctness.  
**Follow-up:** What synchronization issues might arise with stateful aggregates?

### 14. Senior‑level: Propose a method to learn the optimal window size jointly with model parameters.
Treat the window size *k* as a discrete hyperparameter and embed it in a differentiable relaxation, such as using a gated attention mask that learns to weight past timesteps. During training, the mask parameters determine an effective receptive field, and a sparsity regulariser encourages compact windows. After training, the mask can be thresholded to obtain a concrete *k*. This integrates window selection with gradient descent and aligns with [gradient descent variants and convergence](/library/concepts/gradient-descent-variants-convergence/).  
**Follow-up:** How would you evaluate whether the learned window improves generalisation?

### 15. Debugging: Your rolling‑sum implementation returns incorrect values when the input contains NaNs. How do you fix it?
NaNs propagate through arithmetic, breaking the incremental update. Replace NaNs with a neutral value (e.g., zero) before updating, or maintain a count of valid elements and adjust the sum accordingly. Using `np.nansum` for batch updates or a masked deque that skips NaNs resolves the issue.  
**Follow-up:** How would you report the proportion of missing data to downstream stakeholders?

## Red flags in answers
- Claiming the sliding window always reduces memory without mentioning the O(k) buffer or the cost of storing all windows.  
- Ignoring edge cases such as sequences shorter than the window or handling NaNs.  
- Providing only the naïve O(n · k) nested‑loop solution and not discussing the O(n) incremental approach.  
- Stating that larger windows always improve accuracy; this overlooks the bias‑variance trade‑off.  
- Suggesting to recompute aggregates from scratch for each step, indicating a lack of optimisation awareness.  
- Failing to connect the pattern to real‑world ML pipelines or to discuss streaming constraints.
