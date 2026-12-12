---
title: Time‑series forecasting basics
description: Learn core time‑series forecasting concepts, covering ARIMA, SARIMA, Prophet, and state‑space models, their assumptions, mechanics, use‑cases, and interview...
track: ml-fundamentals
updated: 2026-12-10
review: flagged
---
Time‑series forecasting predicts future values of a sequential variable using its past observations. Accurate forecasts drive inventory planning, demand management, and financial risk mitigation, making the skill essential for data‑driven organisations.  

## Intuition  

A time‑series can be thought of as a signal that may contain three interpretable components:  

* **Trend** – a long‑term direction (upward or downward).  
* **Seasonality** – regular, calendar‑driven patterns (daily, weekly, yearly).  
* **Residual (noise)** – irregular fluctuations not captured by trend or seasonality.  

Classical models such as ARIMA assume the residual behaves like a stationary stochastic process that can be expressed as a linear combination of its own past values (autoregression) and past forecast errors (moving average). SARIMA extends this idea by adding seasonal lag terms, while Prophet builds a decomposable model with explicit trend, seasonality, and holiday regressors, fitting them with robust, piecewise‑linear optimisation. State‑space models treat the observed series as a noisy measurement of an unobserved latent state that evolves over time; Kalman filtering provides optimal recursive estimates of that state.  

Understanding these perspectives helps you choose a model that matches the data’s structure and the business’s interpretability requirements.  

## How it works  

### ARIMA(p,d,q)  

1. **Differencing**: Apply the differencing operator `Δ` `d` times to achieve stationarity: `y'_t = Δ^d y_t`.  
2. **Autoregressive (AR) part**: Model `y'_t` as a linear combination of its `p` past values:  
   `y'_t = φ_1 y'_{t-1} + … + φ_p y'_{t-p} + ε_t`.  
3. **Moving‑average (MA) part**: Add a linear combination of the last `q` forecast errors:  
   `ε_t = θ_1 ε_{t-1} + … + θ_q ε_{t-q} + w_t`, where `w_t` ~ N(0, σ²).  

The full ARIMA equation is:  

`(1 - Σ_{i=1}^p φ_i L^i)(1 - L)^d y_t = (1 + Σ_{j=1}^q θ_j L^j) w_t`  

`L` is the lag operator (`L y_t = y_{t-1}`).  

Parameter estimation is usually performed by maximum likelihood, often via the Kalman filter for computational efficiency.  

### SARIMA(p,d,q)(P,D,Q)_s  

Seasonal terms mirror the non‑seasonal ones but with lag `s` (the seasonal period). The model is:  

`Φ(L^s) φ(L) (1 - L)^d (1 - L^s)^D y_t = Θ(L^s) θ(L) w_t`  

where `Φ` and `Θ` are seasonal AR and MA polynomials of orders `P` and `Q`.  

### Prophet  

Prophet fits a sum of three components:  

* **Trend** `g(t)` – piecewise linear or logistic growth with changepoints.  
* **Seasonality** `s(t)` – Fourier series `Σ_{k=1}^K [a_k sin(2πkt/s) + b_k cos(2πkt/s)]`.  
* **Holiday effects** `h(t)` – binary regressors for known events.  

The model is:  

`y(t) = g(t) + s(t) + h(t) + ε_t`,  `ε_t` ~ Laplace(0, β) for robustness to outliers.  

Training uses gradient descent on a regularised loss that penalises the number and magnitude of changepoints.  

### State‑space (Linear Gaussian)  

A linear Gaussian state‑space model consists of:  

* **State equation**: `x_{t} = F x_{t-1} + B u_{t} + v_{t}`,  `v_t` ~ N(0, Q).  
* **Observation equation**: `y_{t} = H x_{t} + w_{t}`,  `w_t` ~ N(0, R).  

`F` is the transition matrix, `H` the observation matrix, `u_t` optional control inputs.  

The Kalman filter recursively computes the posterior mean `μ_t` and covariance `Σ_t` of the latent state given observations up to `t`. Forecasts are obtained by propagating `μ_t` forward with the state equation.  

## Worked example  

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
import prophet
import matplotlib.pyplot as plt

# Simulated monthly sales with trend, yearly seasonality, and noise
np.random.seed(0)
periods = 48
time = pd.date_range('2018-01-01', periods=periods, freq='M')
trend = 10 + 0.5 * np.arange(periods)               # linear upward trend
season = 5 * np.sin(2 * np.pi * np.arange(periods) / 12)  # yearly seasonality
noise = np.random.normal(scale=2, size=periods)
y = trend + season + noise

df = pd.DataFrame({'ds': time, 'y': y})

# 1. Fit SARIMA(1,1,1)(1,1,1)[12]
sarima = sm.tsa.statespace.SARIMAX(df['y'],
                                   order=(1,1,1),
                                   seasonal_order=(1,1,1,12),
                                   enforce_stationarity=False,
                                   enforce_invertibility=False)
sarima_res = sarima.fit(disp=False)

# 2. Fit Prophet
prophet_df = df.rename(columns={'ds':'ds', 'y':'y'})
m = prophet.Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
m.fit(prophet_df)

# 3. Forecast next 12 months
future = m.make_future_dataframe(periods=12, freq='M')
forecast = m.predict(future)

# Plot SARIMA forecast vs Prophet
sarima_fore = sarima_res.get_forecast(steps=12)
sarima_ci = sarima_fore.conf_int()

plt.figure(figsize=(10,4))
plt.plot(df['ds'], df['y'], label='observed')
plt.plot(sarima_fore.predicted_mean.index, sarima_fore.predicted_mean, label='SARIMA')
plt.fill_between(sarima_ci.index,
                 sarima_ci.iloc[:,0], sarima_ci.iloc[:,1],
                 color='k', alpha=0.1)
plt.plot(forecast['ds'], forecast['yhat'], label='Prophet')
plt.legend()
plt.show()
```  

The code demonstrates:  

* Differencing and seasonal lag handling are hidden inside `SARIMAX`.  
* Prophet automatically creates Fourier terms for yearly seasonality and fits changepoints.  
* Both models produce a 12‑step ahead forecast with confidence intervals.  

## When to use it and trade‑offs  

| Model | Strengths | Weaknesses | Typical use‑case |
|-------|-----------|------------|------------------|
| ARIMA / SARIMA | Well‑understood theory; fast on moderate data; explicit control of AR/MA orders | Requires stationarity; manual order selection; struggles with multiple seasonalities | Short‑ to medium‑range demand forecasting with a single dominant season |
| Prophet | Handles missing data, outliers, and holiday effects; minimal tuning; good for business analysts | Linear/logistic trend may be too simple for complex dynamics; less efficient on very high‑frequency data | Daily web‑traffic or marketing KPI forecasts with known events |
| State‑space (Kalman) | Flexible; can incorporate exogenous regressors, time‑varying parameters; optimal linear estimator | Assumes Gaussian noise; model specification can be intricate | Sensor fusion, finance where latent factors (e.g., hidden volatility) are modelled |

Choose the simplest model that satisfies accuracy and interpretability requirements; move to more complex state‑space or machine‑learning hybrids only if residual diagnostics indicate systematic structure.  

## Common mistakes  

* **Ignoring stationarity** – fitting ARIMA to a non‑stationary series without differencing leads to spurious coefficients and poor forecasts.  
* **Over‑differencing** – applying too many differences removes genuine signal and inflates variance.  
* **Mismatched seasonal period** – SARIMA seasonal lag `s` must match the true cycle (e.g., 24 for hourly data with daily seasonality).  
* **Treating holidays as noise** – Prophet’s holiday regressors are optional; omitting them when holidays cause large spikes creates biased residuals.  
* **Using default hyper‑parameters blindly** – Prophet’s changepoint prior scale controls trend flexibility; a default value may under‑fit rapidly changing series.  
* **Neglecting forecast evaluation** – relying solely on in‑sample fit ignores over‑fitting; use out‑of‑sample metrics such as MAE, RMSE, or MAPE ([time‑series forecasting evaluation metrics](/library/interview-questions/time-series-forecasting-evaluation-metrics/)).  

## How interviewers test this  

**Typical question**: “Explain the components of an ARIMA model and how you would select its order on a new dataset.”  

A strong answer should:  

1. Define AR, I, MA parts and the role of differencing.  
2. Mention stationarity checks (ADF test, KPSS) and visual inspection of ACF/PACF.  
3. Describe a systematic order‑selection workflow: start with `d` from differencing, then use ACF/PACF to propose `p` and `q`, refine with information criteria (AIC, BIC).  
4. Discuss validation via rolling‑origin cross‑validation ([cross‑validation strategies](/library/concepts/cross-validation-strategies/)).  

**Follow‑ups** may include:  

* “When would you prefer SARIMA over ARIMA?” – talk about multiple seasonal periods and the `s` parameter.  
* “How does Prophet handle trend changes?” – explain changepoints and the regularisation term.  
* “What are the assumptions behind the Kalman filter?” – linear Gaussian dynamics, known noise covariances.  

Interviewers also like to see code snippets or pseudo‑code, and may ask you to interpret a plotted ACF/PACF.  

## Frequently asked questions  

### How do I test for stationarity before fitting ARIMA?  
Use the Augmented Dickey‑Fuller (ADF) test; a p‑value below 0.05 suggests the series is stationary. Complement the test with visual checks for constant mean and variance, and with the KPSS test for robustness.  

### Can I combine Prophet with exogenous regressors?  
Yes. Prophet accepts a dataframe `add_regressor(name, prior_scale=…)` and you can supply additional columns in the training set. The regressors are treated as linear terms added to the model’s additive structure.  

### What is the difference between a state‑space model and an ARIMA model?  
ARIMA can be expressed as a special case of a linear Gaussian state‑space model where the state vector contains lagged observations and errors. General state‑space models allow time‑varying transition matrices, control inputs, and non‑Gaussian noise, offering greater flexibility.  

### How many Fourier terms should I use for seasonality in Prophet?  
The number `K` controls the smoothness of the seasonal component; a common rule is `K = floor(2 * period / frequency)`. Increase `K` if the seasonal pattern is sharp, but beware of over‑fitting.  

### Why might a SARIMA model still leave autocorrelated residuals?  
Possible reasons include: an incorrect seasonal period, omitted higher‑order seasonal lags, or non‑linear dynamics that linear SARIMA cannot capture. Check residual ACF and consider adding exogenous variables or switching to a state‑space or machine‑learning approach.  

### Should I always use the AIC to pick the best model?  
AIC balances fit and complexity, but it assumes the true model is among the candidates and that errors are Gaussian. For small samples, BIC may be preferable; for business‑critical forecasts, out‑of‑sample predictive performance is the ultimate criterion.
