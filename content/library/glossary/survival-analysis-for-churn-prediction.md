---
title: Survival analysis for churn prediction
description: Learn how Kaplan‑Meier curves and Cox proportional hazards model time‑to‑event churn, with formulas, code, interview relevance, and links
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Survival analysis models the time until an event, such as customer churn, occurs. Kaplan‑Meier curves estimate the survival function, while the Cox proportional hazards model relates covariates to the hazard rate.  

## Explanation  
Kaplan‑Meier estimates the probability of surviving past time t:  
`S(t) = Π_{t_i ≤ t} (1 - d_i / n_i)`  
where d_i is the number of churns at time t_i and n_i the customers at risk just before t_i. The curve drops at each churn event and can be compared across groups with a log‑rank test.  

The Cox model assumes a baseline hazard h0(t) multiplied by an exponential of covariates:  
`h(t | X) = h0(t) * exp(βᵀX)`  
The coefficients β are estimated by partial likelihood, yielding hazard ratios that quantify how each feature scales the churn risk.  

## Example  
Suppose 20 customers are followed for 12 months. At month 3, 5 churn; at month 6, 8 churn; at month 9, 4 churn; and 3 customers are censored at month 12.  
```python
import lifelines
import pandas as pd

data = pd.DataFrame({
    'duration': [3]*5 + [6]*8 + [9]*4 + [12]*3,
    'event':    [1]*5 + [1]*8 + [1]*4 + [0]*3
})
kmf = lifelines.KaplanMeierFitter()
kmf.fit(data['duration'], event_observed=data['event'])
kmf.plot_survival_function()
```  
A Cox model with age and subscription tier:  
```python
from lifelines import CoxPHFitter
df = pd.DataFrame({'duration':..., 'event':..., 'age':..., 'tier':...})
cph = CoxPHFitter()
cph.fit(df, duration_col='duration', event_col='event')
cph.summary
```  

## Why it matters in interviews  
Interviewers test your grasp of handling censored data, interpreting hazard ratios, and comparing survival curves. Demonstrating the ability to implement Kaplan‑Meier and Cox models shows you can model churn beyond binary classification and explain time‑dependent risk.  

## Related terms  
- **Censoring** – when the event has not occurred by study end, affecting survival estimates.  
- **Hazard ratio** – exponentiated Cox coefficient, the relative risk of churn.  
- **Log‑rank test** – non‑parametric test comparing survival curves.  
- **Baseline hazard** – the unspecified hazard function h0(t) in Cox models.  
- **Time‑to‑event** – the duration variable used in survival analysis.  

## Frequently asked questions  
### What is the difference between survival probability and hazard rate?  
Survival probability S(t) is the chance of surviving beyond time t, while the hazard rate h(t) is the instantaneous risk of event at t given survival up to t.  

### How do you handle tied event times in Cox regression?  
Common methods include Breslow, Efron, or exact partial likelihood; lifelines defaults to Efron, which approximates the effect of ties.  

### Can I use survival analysis for churn if I have only a binary label?  
No, survival analysis requires time‑to‑event data and censoring information; with only a binary label you would revert to classification models.
