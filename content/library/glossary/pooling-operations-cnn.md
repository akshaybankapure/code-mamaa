---
title: Pooling operations in CNNs
description: Learn how max, average and global pooling reduce feature maps, their formulas, code examples and interview relevance in CNNs
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
Pooling operations reduce spatial dimensions of feature maps while retaining salient information.  
They are applied after convolutional layers to down‑sample, reduce parameters and introduce translation invariance.  

## Explanation  
Max pooling selects the largest value in each window:  
`max_pool(x) = max_{i∈window} x_i`.  
Average pooling computes the mean:  
`avg_pool(x) = (1/|window|) * sum_{i∈window} x_i`.  
Global pooling collapses each channel to a single statistic (max or mean) over the entire spatial extent, producing a vector of channel‑wise summaries.  

## Example  
```python
import numpy as np

# 4x4 single‑channel feature map
feat = np.array([[1, 3, 2, 4],
                 [5, 6, 1, 0],
                 [3, 2, 4, 1],
                 [0, 1, 3, 2]])

# 2x2 max pooling, stride 2
def max_pool2d(x, k=2, s=2):
    h, w = x.shape
    out = np.zeros((h//s, w//s), dtype=x.dtype)
    for i in range(0, h, s):
        for j in range(0, w, s):
            out[i//s, j//s] = x[i:i+k, j:j+k].max()
    return out

print(max_pool2d(feat))
# Output:
# [[6 4]
#  [3 4]]
```  

## Why it matters in interviews  
Candidates should explain how pooling reduces overfitting by limiting parameters and how global pooling enables fully‑connected layers to work with variable‑size inputs.  
They should also discuss trade‑offs: max pooling preserves strong activations but discards weaker signals, whereas average pooling smooths features.  
Understanding these choices is key for architecture design questions and for interpreting model behaviour.  

## Related terms  
- **Stride** – the step size of the pooling window, controlling down‑sampling rate.  
- **Padding** – adding borders before pooling to preserve spatial dimensions.  
- **Dilated pooling** – pooling with gaps to enlarge receptive fields.  
- **Spatial pyramid pooling** – multi‑scale pooling to capture context.  
- **Bilinear interpolation** – alternative down‑sampling that preserves gradients.  

## Frequently asked questions  
### What is the difference between max and average pooling?  
Max pooling selects the strongest activation, making the network robust to small translations. Average pooling aggregates all activations, providing smoother feature maps but potentially losing peak information.  

### When should global pooling be used instead of flattening?  
Use global pooling when the input size varies or when you want a fixed‑size vector per channel without many parameters, which helps prevent overfitting in small datasets.  

### Can pooling be replaced by strided convolutions?  
Yes, a strided convolution with a 1×1 kernel can emulate pooling while allowing learnable parameters, but it increases model size and may introduce bias if not regularised.
