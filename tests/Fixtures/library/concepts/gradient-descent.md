---
title: Gradient descent explained
description: How gradient descent minimises a loss step by step, how to pick a learning rate, and what interviewers ask about it.
track: ml-fundamentals
related: glossary/learning-rate, concepts/missing-page
updated: 2026-12-08
review: passed
---
Gradient descent minimises a loss by repeatedly stepping against its gradient.

## How it works

Update rule: `w = w - lr * grad(L)(w)`. See the [learning rate](/library/glossary/learning-rate/) and [a page that does not exist](/library/concepts/nope/).

| Variant | Batch |
| --- | --- |
| SGD | 1 |

## Frequently asked questions

### Why can a large learning rate diverge?
Each step overshoots the minimum, so the loss grows instead of shrinking.

### Is <script> escaped?
Yes, raw HTML is escaped.
