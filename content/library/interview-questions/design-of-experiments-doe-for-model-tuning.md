---
title: Design of Experiments (DoE) for Model Tuning
description: Learn interview‑ready concepts for using factorial, fractional factorial, and response‑surface designs to structure systematic hyper‑parameter tuning.
track: stats-experimentation
updated: 2026-12-29
review: flagged
---
Model‑tuning questions appear in senior ML‑engineer, data‑science lead, and research‑engineer interviews.  Junior roles may touch only on basic design‑of‑experiments ideas; senior positions expect you to design efficient, statistically sound search strategies.  Use this page to rehearse concise answers and to spot gaps in your knowledge.

## What interviewers are looking for
- Clear definition of factorial, fractional factorial, and response‑surface methods.  
- Ability to map hyper‑parameters to factors and justify the chosen resolution.  
- Understanding of aliasing, confounding, and how to detect it.  
- Knowledge of when to augment DoE with random search, Bayesian optimisation, or nested CV.  
- Skill in interpreting model‑performance surfaces and extracting optimal settings with confidence.  
- Awareness of multiple‑comparison issues and how to control false discoveries during tuning.

## Interview questions and answers

### 1. What is a full factorial design and when would you use it for hyper‑parameter tuning?
A full factorial design evaluates every combination of the chosen factor levels.  For *k* hyper‑parameters each set at *L* levels, the experiment requires *L^k* runs.  It is appropriate when *k* is small (typically ≤ 3) and the cost per run is modest, because it provides unbiased estimates of main effects and all interactions.  In tuning a small neural net (learning rate, batch size, dropout) with three levels each, a 3³ = 27‑run full factorial gives a complete picture of how the parameters interact.

**Follow‑up:** How would you reduce the number of runs if you added a fourth hyper‑parameter?

### 2. Explain a fractional factorial design and the concept of aliasing.
A fractional factorial design selects a subset of the full factorial runs, usually a 2ⁿ⁻ᵖ design, where *p* denotes the fraction’s resolution.  Aliasing occurs because the reduced set cannot separate certain effects; main effects may be confounded with higher‑order interactions.  For example, in a 2⁴⁻¹ design (half‑fraction of a 2⁴ full), the main effect of factor A is aliased with the three‑way interaction B·C·D.  Assuming higher‑order interactions are negligible lets us estimate main effects efficiently, cutting runs from 16 to 8.

**Follow‑up:** How would you verify that the aliasing assumption holds in practice?

### 3. What is a response surface methodology (RSM) and how does it differ from a factorial design?
RSM builds a second‑order (quadratic) model of the response as a function of the factors, typically using a central‑composite or Box‑Behnken design.  Unlike a pure factorial, which only estimates linear effects, RSM captures curvature, enabling you to locate a local optimum via gradient or canonical analysis.  In hyper‑parameter tuning, after an initial factorial screen identifies promising regions, an RSM can fine‑tune learning rate and regularisation strength around the optimum.

**Follow‑up:** When might a first‑order model be sufficient instead of a quadratic one?

### 4. How do you choose the number of levels for each factor in a factorial experiment?
Levels should span the plausible range of each hyper‑parameter and be spaced to capture non‑linear behaviour.  A common rule is three levels (low, medium, high) for factors expected to have curvature; two levels suffice for purely linear effects.  The range can be set using domain knowledge (e.g., learning rate 1e‑5 to 1e‑2) or a pilot study.  Too many levels inflate the run count; too few risk missing the optimum.

**Follow‑up:** What would you do if a factor is categorical with many possible values?

### 5. Describe how you would integrate a fractional factorial screen with nested cross‑validation.
First, define the hyper‑parameter factors and levels, then generate a fractional factorial matrix (e.g., 2⁵⁻²).  For each run, perform nested CV: the inner loop evaluates the hyper‑parameter setting on training folds, while the outer loop estimates generalisation performance.  Record the outer‑fold metric (e.g., AUC) as the response.  This preserves unbiased performance estimates while keeping the total number of model fits manageable.

**Follow‑up:** How does this approach affect the variance of the performance estimate?

### 6. A colleague suggests using random search after a 2‑level factorial screen.  What are the pros and cons?
Random search explores the space uniformly and can discover interactions missed by a low‑resolution factorial, especially when the response surface is highly non‑linear.  However, it discards the structured information about main effects and may waste budget on regions already shown to be sub‑optimal.  A hybrid approach—run the factorial screen, then concentrate random draws in the promising sub‑space—balances exploration and exploitation.

**Follow‑up:** How would you allocate the budget between the factorial and random phases?

### 7. How do you detect and handle lack of fit in a response‑surface model for hyper‑parameter tuning?
After fitting the quadratic model, compute the lack‑of‑fit test by comparing residual sum of squares to pure error from replicated centre points.  A significant lack of fit indicates the model cannot capture the true surface, perhaps due to higher‑order interactions or non‑quadratic curvature.  Remedies include adding centre‑point replicates, increasing the design resolution (e.g., moving from a Box‑Behnken to a central‑composite design), or switching to a non‑parametric surrogate such as Gaussian process optimisation.

**Follow‑up:** What diagnostic plots would you examine to assess lack of fit?

### 8. Explain how multiple‑comparison correction is relevant when evaluating many hyper‑parameter configurations.
Testing many configurations inflates the family‑wise error rate; a configuration that appears superior may be a false positive.  Techniques such as Bonferroni correction, Holm‑Šidák, or the Benjamini‑Hochberg false discovery rate can be applied to the p‑values from pairwise performance comparisons (e.g., using [multiple‑comparison correction in model selection](/library/concepts/multiple-comparison-correction-model-selection/)).  In practice, you may report adjusted confidence intervals for the best configuration’s metric.

**Follow‑up:** How would you incorporate this correction into an automated tuning pipeline?

### 9. You observe that two hyper‑parameters appear strongly correlated in the factorial results.  How do you interpret and act on this?
Correlation suggests interaction or confounding due to the design’s alias structure.  Examine the interaction term in the ANOVA table; if significant, retain the interaction in the model or redesign the experiment with higher resolution to de‑alias the effects.  Practically, you might fix one parameter at its optimal level and re‑run a finer search over the other, reducing dimensionality and computational cost.

**Follow‑up:** What design would you choose to resolve this confounding?

### 10. Compare the use of a central‑composite design (CCD) versus Bayesian optimisation for tuning a deep‑learning model.
CCD provides a deterministic set of runs that can estimate a quadratic response surface, useful when you need an interpretable model of hyper‑parameter effects and have a modest budget (e.g., ≤ 30 runs).  Bayesian optimisation treats the objective as a black‑box, using a surrogate (GP or Tree‑Parzen) to propose points adaptively, often achieving better performance with fewer evaluations for high‑dimensional spaces.  CCD is preferable when you need effect estimates for reporting; Bayesian optimisation excels when the search space is large and evaluation cost is high.

**Follow‑up:** Could you combine both methods? How?

### 11. Design a hyper‑parameter tuning experiment for a gradient‑boosted tree with five continuous parameters, given a budget of 60 model fits.
Choose a 2⁵⁻¹ fractional factorial (32 runs) to screen main effects, adding 8 centre‑point replicates to estimate pure error and detect curvature.  If the lack‑of‑fit test is significant, augment with a CCD on the most promising three factors (adding 2·3 + 1 = 7 runs).  The remaining budget (13 runs) can be allocated to random draws within the identified optimal region or to replicate the best configuration for variance reduction.

**Follow‑up:** How would you report the final chosen hyper‑parameters and their uncertainty?

### 12. How does the concept of “resolution” in fractional factorial designs affect the interpretation of results?
Resolution indicates the highest order of interaction that is not aliased with main effects.  A Resolution III design confounds each main effect with two‑factor interactions; a Resolution V design keeps main effects and two‑factor interactions free of aliasing, confounding only higher‑order terms.  Higher resolution requires more runs but yields cleaner effect estimates, which is crucial when you suspect important two‑way interactions among hyper‑parameters.

**Follow‑up:** What resolution would you target for a 4‑factor, 3‑level experiment with 81 runs?

### 13. Explain how you would use bootstrapping to obtain confidence intervals for the optimal hyper‑parameter settings identified by an RSM.
After fitting the quadratic model, generate B bootstrap samples of the original performance data (e.g., B = 1000).  For each sample, refit the RSM and locate the predicted optimum (by solving the gradient = 0).  The distribution of these bootstrap optima provides empirical confidence intervals for each hyper‑parameter.  This approach captures both model‑fit uncertainty and sampling variability without relying on asymptotic normality.

**Follow‑up:** How does this differ from a parametric delta‑method confidence interval?

### 14. A production model must be tuned under strict latency constraints.  How would DoE help you respect the budget?
Define latency as a hard constraint and treat it as a factor with two levels: acceptable vs. unacceptable.  Use a constrained factorial design where runs violating latency are discarded early, focusing the experimental region on feasible configurations.  Alternatively, incorporate latency as a response and apply a desirability function that combines performance and latency, then optimise the composite response via RSM.  This systematic approach avoids ad‑hoc trial‑and‑error that could exceed the latency budget.

**Follow‑up:** What statistical test would you use to confirm that latency constraints are met across folds?

### 15. Senior candidates are often asked to critique a given DoE plan.  Given a 3‑factor, 2‑level full factorial with no centre points, what are its limitations for tuning a neural network?
The design estimates only linear main effects and two‑factor interactions; it cannot capture curvature, which is common for learning‑rate or weight‑decay effects.  Absence of centre points prevents assessment of pure error and lack‑of‑fit, making it impossible to know whether a quadratic model would improve fit.  Moreover, with only two levels per factor, the design cannot detect non‑monotonic behaviour, potentially missing the true optimum that lies between the tested levels.

**Follow‑up:** How would you augment this design to address those issues while keeping the total runs ≤ 12?  

## Red flags in answers
- Claiming that a full factorial is always feasible regardless of dimensionality.  
- Ignoring aliasing and assuming main effects are independent in a fractional design.  
- Stating that random search is superior without discussing budget or interpretability.  
- Omitting the need for centre‑point replicates or lack‑of‑fit testing in RSM.  
- Failing to mention multiple‑comparison correction when evaluating many configurations.  
- Confusing confidence intervals for performance metrics with intervals for hyper‑parameter values.  
- Suggesting Bayesian optimisation without acknowledging its reliance on surrogate modelling assumptions.  
- Overlooking the impact of nested cross‑validation on variance estimates.  

These points indicate a superficial grasp of experimental design and may lead interviewers to question the candidate’s ability to run statistically sound tuning pipelines.
