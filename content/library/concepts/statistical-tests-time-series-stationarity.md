---
title: Statistical tests for time‑series stationarity
description: Learn the intuition, mechanics, assumptions, and practical use of the Augmented Dickey‑Fuller and KPSS tests for detecting non‑stationarity in time‑series data.
track: stats-experimentation
updated: 2026-12-20
review: passed
---
Stationarity tests assess whether a time‑series’ statistical properties—mean, variance, autocorrelation—are constant over time. Detecting non‑stationarity is essential because most forecasting models (ARIMA, VAR, many ML pipelines) assume a stable generating process; violating this assumption leads to biased forecasts and invalid inference.

## Intuition  

A time‑series can drift (trend), have changing variance (heteroskedasticity), or exhibit structural breaks. The Augmented Dickey‑Fuller (ADF) test asks **“does the series contain a unit root?”** A unit root implies that shocks persist indefinitely, so the series is non‑stationary. The KPSS test asks the opposite question: **“is the series stationary around a deterministic trend?”** By framing the problem from two complementary null hypotheses, practitioners can triangulate the true nature of the data: if both tests reject their nulls, a structural break or mixed behaviour is likely.

## How it works  

### Augmented Dickey‑Fuller (ADF)  

1. **Model specification**  
   The test estimates the regression  

   `Δy_t = α + β t + γ y_{t‑1} + Σ_{i=1}^{p} δ_i Δy_{t‑i} + ε_t`  

   * `Δ` denotes first difference.  
   * `α` is an intercept (optional).  
   * `β t` adds a deterministic trend (optional).  
   * `γ` is the coefficient on the lagged level; the null hypothesis is `γ = 0` (unit root).  
   * `p` lagged differences are included to absorb autocorrelation in the residuals.  

2. **Choosing lags**  
   Common approaches: Akaike Information Criterion (AIC), Bayesian Information Criterion (BIC), or a rule‑of‑thumb `p = int(12*(n/100)^{1/4})`.  

3. **Test statistic**  
   Compute the t‑statistic for `γ`:  

   `t_γ = γ̂ / SE(γ̂)`  

   The distribution is non‑standard; critical values are tabulated (e.g., MacKinnon).  

4. **Decision**  
   If `t_γ` is **more negative** than the critical value, reject the null → series is stationary (no unit root). Otherwise, fail to reject → unit root present.

### KPSS (Kwiatkowski‑Phillips‑Schmidt‑Shin)  

1. **Model specification**  
   Decompose the series as  

   `y_t = μ_t + ε_t`  

   where, under the **null hypothesis**, `μ_t` is a deterministic component (a constant for level‑stationarity or a linear trend for trend‑stationarity) and `ε_t` is a stationary error. The **alternative hypothesis** allows `μ_t` to follow a random walk (i.e., a unit‑root process).  

2. **Estimate residuals**  
   Regress `y_t` on an intercept (and optionally a deterministic trend) and obtain residuals `e_t`.  

3. **Partial sum of residuals**  
   Compute the cumulative sum `S_t = Σ_{i=1}^{t} e_i`.  

4. **Long‑run variance estimator**  
   Estimate `η̂^2 = (1/T) Σ_{i=−q}^{q} w_i γ̂_i` where `γ̂_i` are autocovariances of `e_t`, `w_i` are Bartlett weights, and `q` is a truncation lag (often `q = int(4*(T/100)^{1/4})`).  

5. **KPSS statistic**  

   `KPSS = (1/(T^2 η̂^2)) Σ_{t=1}^{T} S_t^2`  

6. **Decision**  
   The null hypothesis is **stationarity**. Compare the statistic to KPSS critical values (10 %, 5 %, 1 %). If the statistic exceeds the critical value, reject the null → series is non‑stationary (has a unit root or trend).  

### Complementary use  

| Test | Null hypothesis | Alternative | Typical outcome for a trend‑stationary series |
|------|----------------|-------------|----------------------------------------------|
| ADF  | Unit root (non‑stationary) | No unit root (stationary) | **Reject** (p < 0.05) |
| KPSS | Stationary (around trend) | Unit root (non‑stationary) | **Fail to reject** (p > 0.05) |

If both tests reject, the series likely contains a structural break or a mixture of deterministic and stochastic trends.

## Worked example  

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

# Simulate a random walk with drift (non‑stationary)
np.random.seed(0)
n = 200
drift = 0.05
eps = np.random.normal(scale=1.0, size=n)
rw = np.cumsum(eps) + drift * np.arange(n)

# Add a deterministic linear trend to create a trend‑stationary series
trend = 0.1 * np.arange(n)
ts_stationary = rw - trend  # detrended random walk (still non‑stationary)
ts_trend_stationary = trend + np.random.normal(scale=0.5, size=n)  # stationary around trend

df = pd.DataFrame({
    "random_walk": rw,
    "trend_stationary": ts_trend_stationary
})

def report(name, series, kpss_reg='c'):
    adf_res = adfuller(series, autolag='AIC')
    kpss_res = kpss(series, regression=kpss_reg, nlags='auto')
    print(f"\n{name}")
    print(f"ADF statistic = {adf_res[0]:.4f}, p‑value = {adf_res[1]:.3f}")
    print(f"KPSS statistic = {kpss_res[0]:.4f}, p‑value = {kpss_res[1]:.3f}")

report("Random walk (unit root)", df["random_walk"], kpss_reg='c')
report("Trend‑stationary series", df["trend_stationary"], kpss_reg='ct')
```

**Interpretation**  

* Random walk: ADF p‑value ≈ 0.6 (fail to reject unit‑root null). KPSS statistic exceeds 0.463 (5 % critical) → reject stationarity. Both indicate non‑stationarity.  
* Trend‑stationary series: ADF p‑value < 0.01 (reject unit‑root). KPSS p‑value > 0.1 (fail to reject stationarity). The series is stationary around a deterministic trend, suitable for ARIMA with `d=0` and a trend term.

## When to use it and trade‑offs  

| Situation | Preferred test | Reason | Trade‑off |
|-----------|----------------|--------|-----------|
| Detecting a stochastic unit root in a series with unknown deterministic components | ADF (with trend & intercept) | Directly tests for unit root | Sensitive to lag selection; low power against near‑unit‑root processes |
| Verifying that a series is stationary around a trend (e.g., after differencing) | KPSS | Null is stationarity, so a significant result flags remaining non‑stationarity | Can over‑reject if long‑run variance estimator is imprecise; depends on truncation lag |
| Small sample (< 50 observations) | KPSS (with `regression='c'`) | KPSS critical values are less size‑distorted in tiny samples | Both tests lose power; consider bootstrapping or Monte‑Carlo simulation |
| Presence of structural breaks | Neither alone; combine ADF and KPSS, then apply break‑aware tests (e.g., Zivot‑Andrews) | Conflicting outcomes suggest a break | Additional complexity; need to locate break points |

## Common mistakes  

* **Mismatching null hypotheses** – interpreting a failure to reject ADF as “the series is stationary” without checking KPSS can hide a trend‑stationary process.  
* **Omitting deterministic terms** – dropping the trend term when the series has a deterministic trend leads to inflated type‑I error for ADF.  
* **Choosing too few lags** – residual autocorrelation biases the ADF t‑statistic; always verify with Ljung‑Box on residuals.  
* **Using KPSS with `regression='ct'` on a pure random walk** – the test then assumes a deterministic trend that does not exist, making the statistic inappropriate.  
* **Relying on p‑values alone** – both tests have non‑standard distributions; consult the appropriate critical values and consider effect size (e.g., magnitude of the KPSS statistic).  
* **Applying the tests to already differenced data without re‑evaluating** – differencing can remove the unit root but may introduce moving‑average dynamics that affect lag selection.

## How interviewers test this  

* **Typical question** – “Explain how you would check whether a time‑series is stationary before fitting an ARIMA model.”  
  *Strong answer* – Mention visual inspection (plot, ACF/PACF), then ADF and KPSS with rationale for complementary nulls, discuss lag selection, and describe actions (differencing, detrending).  
* **Follow‑up** – “What are the assumptions behind the ADF test?” Expect discussion of linearity, constant variance, and that the error term is white noise.  
* **Scenario** – “Your ADF test fails to reject the unit‑root null but KPSS also fails to reject stationarity. What do you do?” Look for recognition of a possible structural break or mixed trend, suggestion to run a Zivot‑Andrews test or to split the series.  
* **Depth probe** – “How does the choice of lag `p` affect the ADF statistic?” Expect explanation of bias‑variance trade‑off in autocorrelation removal and reference to information criteria.  
* **Coding test** – Write a short snippet using `statsmodels` to run both tests and interpret results; the candidate should handle warnings about `nlags` and show how to extract critical values.  

## Frequently asked questions  

### What is the difference between a unit‑root process and a trend‑stationary process?  
A unit‑root process contains a stochastic trend: shocks persist and the mean drifts over time. A trend‑stationary process has a deterministic trend; once the trend is removed, the residuals have constant mean and variance.

### Can I rely on a single test to decide stationarity?  
No. Because ADF and KPSS have opposite null hypotheses, using both reduces the risk of a false conclusion. Conflicting results often indicate a structural break or mixed behaviour.

### How many lags should I include in the ADF regression?  
Select lags that eliminate autocorrelation in the residuals. Common practice is to let an information criterion (AIC/BIC) choose `p`, or use the rule `p = int(12*(n/100)^{1/4})`. Always verify with a Lj
