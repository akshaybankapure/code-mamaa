---
title: Non‑linear regression diagnostics
description: Learn how residual plots, leverage, and Cook’s distance help spot model mis‑specification in non‑linear regression, with formulas, examples, and interview...
track: stats-experimentation
updated: 2026-12-14
review: passed
---
Non‑linear regression diagnostics are tools that assess whether a fitted model captures the underlying data structure or suffers from misspecification.  
They focus on the residuals, the differences between observed and predicted values, and quantify how individual observations influence the fitted curve.  

## Explanation  
Residual plots display residuals against fitted values or predictors. In a correctly specified model, residuals scatter randomly around zero with constant variance. Systematic patterns—such as curves or funnels—indicate non‑linearity, heteroscedasticity, or omitted variables.  

Leverage measures how far an observation’s predictor vector lies from the mean of the predictors. For observation *i*, leverage is  
```
h_i = x_i^T (X^T X)^{-1} x_i
```  
Values close to 1 suggest a high influence on the fitted parameters.  

Cook’s distance aggregates leverage and residual size to quantify an observation’s overall influence:  
```
D_i = (r_i^2 / p) * (h_i / (1 - h_i))
```  
where *r_i* is the standardized residual, *p* the number of parameters. Large *D_i* values (often > 4/(n−p)) flag potential outliers or influential points that distort the fit.  

**Note:** The formulas above are for linear regression. In non‑linear regression, leverage and Cook’s distance are computed using the Jacobian matrix of the model with respect to its parameters.  

## Example  
```python
import numpy as np
import statsmodels.api as sm

# simple non‑linear data
x = np.linspace(0, 10, 20)
y = 3 * np.exp(0.5 * x) + np.random.normal(scale=5, size=x.size)

# fit a polynomial of degree 3
X = sm.add_constant(np.column_stack([x, x**2, x**3]))
model = sm.OLS(y, X).fit()

# diagnostics
resid = model.resid
leverage = model.get_influence().hat_matrix_diag
cooks = model.get_influence().cooks_distance[0]

print("First 5 residuals:", resid[:5])
print("First 5 leverages:", leverage[:5])
print("First 5 Cook's D:", cooks[:5])
```
Plotting `resid` vs `model.fittedvalues` often reveals a curved pattern, while a few high leverage points coincide with large Cook’s distances.  

## Why it matters in interviews  
Interviewers expect you to recognise that residual plots expose non‑linearity and heteroscedasticity, and that leverage/Cook’s distance identify influential observations that can bias parameter estimates. Demonstrating how to compute and interpret these metrics shows depth in model diagnostics and an ability to troubleshoot real‑world data.  

## Related terms  
- **Heteroscedasticity** – non‑constant variance of residuals  
- **Influential observation** – data point that markedly changes fitted parameters  
- **Standardised residual** – residual divided by its estimated standard deviation  
- **Outlier** – observation with an unusually large residual  
- **Cross‑validation** – technique for assessing predictive performance  

## Frequently asked questions  
### What is the difference between leverage and influence?  
Leverage measures a point’s distance from the predictor mean; influence combines leverage with the residual size to assess the point’s effect on the fit.  

### How do I decide a Cook’s distance threshold?  
A common rule is `D_i > 4/(n-p)`; however, context matters—small datasets may require stricter thresholds.  

### Can I ignore high leverage points if residuals are small?  
High leverage points with small residuals may still distort the model if they lie in sparse regions of the predictor space; it is safer to investigate them.
