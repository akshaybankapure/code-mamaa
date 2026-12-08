---
title: Convolutional layer mathematics and padding
description: Learn how filter size, stride, and padding shape convolution outputs, with formulas, examples, and interview relevance.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
A convolutional layer applies a learnable filter to an input tensor, producing a feature map whose spatial dimensions depend on the filter size, stride, and padding. The output size is determined by the convolution formula:  
`output = floor((input + 2*pad - filter) / stride) + 1`  

## Explanation  
The filter (kernel) slides over the input, computing a weighted sum at each position. The stride controls the step size; a stride of 2 halves the spatial resolution. Padding adds zeros (or other values) around the input borders to preserve size or control output dimensions. Common padding schemes are *valid* (no padding, output smaller) and *same* (pad so output equals input size when stride=1).  

## Example  
```python
import numpy as np
input = np.arange(1, 17).reshape(4,4)  # 4x4 input
kernel = np.ones((2,2))                # 2x2 filter
stride, pad = 1, 0
output = np.zeros((3,3))
for i in range(3):
    for j in range(3):
        region = input[i:i+2, j:j+2]
        output[i,j] = np.sum(region * kernel)
print(output)
```
The output is a 3x3 feature map because `floor((4+0-2)/1)+1 = 3`.  

## Why it matters in interviews  
Interviewers often ask to compute output dimensions or explain how padding affects receptive fields. Understanding these calculations demonstrates grasp of network design, parameter count, and computational cost. It also links to regularisation choices and model capacity, relevant to bias‑variance trade‑off discussions.  

## Related terms  
- **Receptive field** – the input region influencing a single output neuron.  
- **Stride** – step size of the filter movement; larger stride reduces spatial resolution.  
- **Padding** – added border values to control output size and edge effects.  
- **Dilated convolution** – expands filter spacing without increasing parameters.  
- **Transposed convolution** – upsamples feature maps, often used in generators.  
- **Depthwise separable convolution** – factorises convolution into depthwise and pointwise steps for efficiency.  

## Frequently asked questions  
### How does padding affect the number of parameters?  
Padding does not change the filter size or number of parameters; it only alters the spatial extent of the output.  

### Why use 'same' padding instead of 'valid'?  
Same padding keeps the output size equal to the input (for stride = 1), simplifying architecture design and preserving spatial resolution, which is useful for tasks like segmentation.  

### Can stride be fractional?  
No, stride must be an integer. Fractional strides are approximated by interpolation or sub‑pixel convolutions, but standard CNNs use integer strides.
