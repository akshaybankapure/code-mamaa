---
title: Explainable AI via counterfactual explanations
description: Learn how counterfactual explanations generate minimal feature changes that flip a model’s prediction, with formulas, examples, and interview relevance
track: ml-system-design
updated: 2026-12-13
review: passed
---
A counterfactual explanation identifies the smallest change to an input that would alter a model’s output. It answers “what minimal tweak would change the decision?” and is model‑agnostic.  

## Explanation  
Counterfactuals are derived by solving an optimisation problem: minimise a distance metric \(d(x, x')\) subject to the model’s prediction on \(x'\) being the opposite of that on \(x\).  
Formally, for a classifier \(f\) and input \(x\) with prediction \(y = f(x)\), find  
\(x^* = \arg\min_{x'} d(x, x') \;\text{s.t.}\; f(x') \neq y\).  
The distance \(d\) is often the L1 or L2 norm over feature space, sometimes weighted by feature importance or feasibility constraints.  

## Example  
Consider a binary logistic regression with features \([age, income]\) and coefficients \([0.02, 0.03]\).  
Prediction:  
\(p = \sigma(0.02\times30 + 0.03\times50) = \sigma(2.1) \approx 0.89\) → class 1.  
To flip to class 0, we minimise \(|\Delta age| + |\Delta income|\) such that  
\(0.02(30+\Delta age) + 0.03(50+\Delta income) < 0\).  
Solving the linear inequality \(0.02\Delta age + 0.03\Delta income < -2.1\) gives the minimal L1 solution \(\Delta age = 0,\; \Delta income = -70\) (distance 70).  
Thus the counterfactual explanation is “reduce income by £70k to change the decision to class 0.”  

## Why it matters in interviews  
Interviewers probe your grasp of explainability and optimisation. Demonstrating counterfactual reasoning shows you can translate model behaviour into actionable insights. It also reveals familiarity with regularisation, feasibility constraints, and model‑agnostic techniques—key for production‑ready ML systems.  

## Related terms  
- **Feature importance** – ranking features by contribution to a single prediction.  
- **Local surrogate models** – approximating a complex model locally with a simple interpretable model.  
- **Causal inference** – estimating the effect of interventions on outcomes.  
- **Adversarial examples** – inputs crafted to fool a model, often with minimal perturbation.  
- **Model‑agnostic explanations** – methods that work regardless of model internals.  

## Frequently asked questions  
### What is the difference between counterfactuals and adversarial examples?  
Both seek minimal changes to alter a prediction, but counterfactuals aim for realistic, actionable changes that respect domain constraints, whereas adversarial examples often exploit model weaknesses with imperceptible perturbations.  

### How do you handle categorical features in counterfactual optimisation?  
Categorical variables are treated as discrete variables; the optimisation searches over valid categories, sometimes using a distance metric that counts mismatches or incorporates domain knowledge about category similarity.  

### Can counterfactuals be generated for large language models?  
Yes, but the search space is vast. Techniques like gradient‑based optimisation, sampling with prompts, or model‑parallel search are used, often combined with domain constraints to keep explanations interpretable.
