---
title: Sequential testing and interim analysis
description: Learn how group‑sequential designs, alpha‑spending, and stopping rules shape clinical trials and A/B tests, with formulas, examples, and interview relevance
track: stats-experimentation
updated: 2026-12-13
review: passed
---
Sequential testing and interim analysis is a statistical framework that allows a study to be examined at multiple points before its planned end, adjusting significance thresholds to maintain an overall type‑I error rate.  

## Explanation  
Group‑sequential designs split the total type‑I error α (commonly 0.05) across interim looks. An alpha‑spending function α(t) specifies the cumulative error allowed up to information fraction t (0 < t ≤ 1). A common choice is the O’Brien–Fleming boundary:  
`α(t) = 2 * (1 - Φ( z_{α/2} / sqrt(t) ))`  
where Φ is the standard normal CDF and z_{α/2} is the two‑sided critical value. At each interim analysis, the test statistic is compared to a boundary that tightens as t increases, ensuring the overall α stays fixed.  

Stopping rules derive from these boundaries. If the test statistic exceeds the upper boundary, the trial stops early for efficacy; if it falls below the lower boundary, it stops for futility. The boundaries can be symmetric or one‑sided, depending on the hypothesis.  

## Example  
Suppose a two‑sided test with α = 0.05 and three interim looks at t = 0.33, 0.66, 1. Using O’Brien–Fleming:  
- t = 0.33 → α(0.33) ≈ 0.0006  
- t = 0.66 → α(0.66) ≈ 0.016  
- t = 1.00 → α(1.00) = 0.05  

If at the first look the z‑score is 3.5 (p ≈ 0.0005), it exceeds the 0.0006 boundary, so the study stops for efficacy.  

```python
import scipy.stats as st
z = 3.5
p = 2 * (1 - st.norm.cdf(abs(z)))  # two‑sided p‑value
print(p)  # ~0.0005
```  

## Why it matters in interviews  
Interviewers test your grasp of multiple‑testing control and adaptive designs. Understanding alpha‑spending shows you can design experiments that respect error rates while allowing early stopping, a key skill for product‑scale A/B testing and clinical trial optimisation.  

## Related terms  
- **Alpha‑spending function** – a rule that allocates overall type‑I error across interim looks.  
- **O’Brien–Fleming boundary** – a conservative, early‑look‑tightening alpha‑spending scheme.  
- **Pocock boundary** – a constant boundary across looks, less conservative early on.  
- **Futility stopping rule** – stops a trial when interim results suggest the treatment is unlikely to be superior.  
- **Information fraction** – proportion of total data collected at an interim analysis.  
- **Sequential probability ratio test (SPRT)** – a likelihood‑ratio‑based sequential test for simple hypotheses.  

## Frequently asked questions  
### What is the difference between group‑sequential and adaptive designs?  
Group‑sequential designs predefine the number and timing of interim looks, while adaptive designs may allow changes to the protocol (e.g., sample size re‑estimation) based on interim data.  

### How does alpha‑spending affect power?  
Conservative boundaries (e.g., O’Brien–Fleming) preserve power close to the planned sample size but make early stopping harder; less conservative boundaries (e.g., Pocock) increase early stopping chances but can slightly reduce final power.  

### Can I use group‑sequential designs in A/B testing?  
Yes, especially for large‑scale experiments where early stopping for clear winners or losers saves resources. The same alpha‑spending principles apply, though practical constraints (e.g., data latency) may influence look schedules.
