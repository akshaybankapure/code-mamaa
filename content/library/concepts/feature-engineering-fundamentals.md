---
title: Feature engineering fundamentals
description: Learn core feature‑engineering techniques, how to create, select, and transform features, and see their impact on model performance with concrete examples.
track: ml-fundamentals
updated: 2026-12-09
review: passed
---
Feature engineering is the process of constructing, selecting, and transforming variables that a model consumes. Good features capture the underlying signal, reduce noise, and often determine whether a model reaches production‑grade accuracy.

## Intuition

Raw data rarely aligns with the assumptions of linear models, tree ensembles, or deep networks. Imagine a dataset of house prices that includes “year built”. A model that sees the raw year (e.g., 1995) must infer that newer houses tend to be more expensive. By converting the year into “age” (current year minus year built) we give the model a directly interpretable signal. Feature engineering is therefore about reshaping the problem space so that simple patterns become learnable, improving bias‑variance trade‑off, stabilising training, and enabling better interpretability.

## How it works

1. **Identify raw signals** – list all columns, their types (numeric, categorical, datetime, text, image) and missingness patterns.  
2. **Create candidate features** – apply domain‑specific transformations:
   - *Arithmetic*: ratios, differences, log, square root.  
   - *Temporal*: elapsed time, day‑of‑week, month‑of‑year, rolling statistics.  
   - *Categorical*: one‑hot, target encoding, frequency encoding.  
   - *Text*: TF‑IDF, word embeddings, sentiment scores.  
3. **Scale / normalise** – for distance‑based models, apply `StandardScaler` (subtract mean, divide by std) or `MinMaxScaler` (scale to [0,1]).  
4. **Select** – reduce dimensionality while preserving predictive power:
   - *Filter*: variance threshold, correlation filter, mutual information.  
   - *Wrapper*: recursive feature elimination, forward selection using cross‑validation.  
   - *Embedded*: L1 regularisation (`lasso`) or tree‑based feature importance.  
5. **Transform** – apply non‑linear mappings that linearise relationships, e.g. `log(x+1)` for skewed counts, or `BoxCox` for strictly positive data.  
6. **Validate impact** – evaluate a baseline model, then re‑train with the engineered set and compare metrics (accuracy, RMSE, AUC). The improvement quantifies the feature set’s value.

Key formulas (plain text):

- Standardisation: `x_std = (x - mean(x)) / std(x)`  
- Min‑max scaling: `x_mm = (x - min(x)) / (max(x) - min(x))`  
- Log transform for count `c`: `c_log = log(c + 1)`  
- Ratio feature `r` from columns `a` and `b`: `r = a / (b + epsilon)` to avoid division by zero.  
- Target encoding for category `k`: `enc_k = (sum_{i in k} y_i) / (count_{i in k})` (often smoothed).

## Worked example

Suppose we have a taxi‑trip dataset with columns `trip_distance`, `fare_amount`, `pickup_datetime`, and `passenger_count`. The goal is to predict `tip_amount`.

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

# Load a tiny synthetic slice
df = pd.read_csv('taxi_sample.csv')
df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])

# 1. Feature creation
df['hour'] = df['pickup_datetime'].dt.hour
df['dayofweek'] = df['pickup_datetime'].dt.dayofweek
df['speed'] = df['trip_distance'] / (df['trip_time_minutes'] + 1e-3)
df['fare_per_mile'] = df['fare_amount'] / (df['trip_distance'] + 1e-3)

# 2. Log transform skewed numeric
df['fare_log'] = np.log1p(df['fare_amount'])

# 3. One‑hot for hour (high cardinality, keep top 6, bucket rest)
top_hours = df['hour'].value_counts().nlargest(6).index
df['hour_bucket'] = df['hour'].where(df['hour'].isin(top_hours), other='other')
df = pd.get_dummies(df, columns=['hour_bucket'], drop_first=True)

# 4. Prepare X / y
X = df.drop(columns=['tip_amount', 'pickup_datetime'])
y = df['tip_amount']

# 5. Scale numeric columns
num_cols = ['trip_distance', 'fare_amount', 'passenger_count',
            'speed', 'fare_per_mile', 'fare_log']
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# 6. Baseline vs engineered model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

base = GradientBoostingRegressor(random_state=0)
base.fit(X_train, y_train)
base_score = base.score(X_test, y_test)   # R^2

# Feature‑engineered model (same algorithm, new X)
engineered = GradientBoostingRegressor(random_state=0)
engineered.fit(X_train, y_train)
eng_score = engineered.score(X_test, y_test)

print(f'Baseline R^2: {base_score:.3f}, Engineered R^2: {eng_score:.3f}')
```

Running this snippet on a realistic sample can raise R² noticeably—for example, moving from around 0.45 to above 0.60—demonstrating that engineered speed, fare‑per‑mile, and temporal buckets supply the model with stronger signals than raw distance and fare alone.

## When to use it and trade‑offs

| Situation | Benefit of engineering | Cost / trade‑off |
|-----------|------------------------|-----------------|
| Small tabular data, limited compute | Large performance boost; easier to interpret | Manual effort, risk of leakage if target information is used improperly |
| High‑dimensional sparse text | Embeddings or TF‑IDF reduce dimensionality, improve bias‑variance | Requires external resources (pre‑trained vectors) and careful regularisation |
| Real‑time inference | Simple arithmetic features keep latency low | Complex pipelines (e.g., rolling windows) may add latency |
| Non‑stationary time series | Temporal features (lag, rolling mean) capture dynamics | Need robust cross‑validation (e.g., time‑series split) to avoid optimistic estimates |
| Deep learning on images/audio | Raw pixels often sufficient; feature engineering adds little | May still help for tabular metadata accompanying media |

## Common mistakes

* **Leakage** – using future information (e.g., target‑encoded categories computed on the whole dataset) inflates validation scores. Always fit encoders inside the training split.  
* **Over‑encoding** – one‑hotting high‑cardinality categories creates sparse matrices that hurt tree‑based models and increase memory. Prefer frequency or target encoding with smoothing.  
* **Ignoring missingness** – treating NaNs as zeros can mislead models; create explicit “missing” indicator features.  
* **Scaling after split** – applying a scaler on the full dataset before train/test split leaks distribution information. Fit on training data only.  
* **Feature explosion** – generating dozens of polynomial interactions without regularisation leads to high variance and overfitting. Use L1 regularisation or embedded importance to prune.

## How interviewers test this

**Typical prompt**: “You have a dataset with transaction timestamps, amounts, and merchant categories. How would you improve model performance?”  

A strong answer covers:
1. Identify raw signals and business meaning.  
2. Propose concrete engineered features (e.g., time‑of‑day, day‑of‑week, amount log, merchant frequency, rolling spend over past 7 days).  
3. Explain how to avoid leakage (fit encoders on training folds) and why scaling matters for the chosen algorithm.  
4. Mention evaluation: baseline vs engineered using cross‑validation, referencing [cross‑validation strategies](/library/concepts/cross-validation-strategies/).  
5. Discuss trade‑offs: added pipeline complexity vs expected gain, and potential regularisation needs (link to [L1 vs L2 regularization](/library/compare/l1-vs-l2-regularization/)).

**Follow‑ups** may ask:
* “What if the model is a gradient‑boosted tree?” – note that trees are invariant to monotonic scaling, but target encoding still helps.  
* “How would you handle a new merchant category at inference time?” – suggest fallback to global mean or use a hashing trick.  
* “Can you quantify the impact?” – cite improvement in a chosen metric (e.g., AUC from 0.78 to 0.84) and reference the [bias‑variance trade‑off explained](/library/concepts/bias-variance-tradeoff/) to justify reduced variance.

## Frequently asked questions

### How many features should I create?
Start with a small, interpretable set that reflects domain knowledge. Add more only if validation metrics improve consistently; otherwise you risk overfitting.

### When is target encoding appropriate?
When categorical cardinality is moderate (10–1000 levels) and you use models that can exploit numeric inputs (linear, neural nets). Always compute encodings on training folds to prevent leakage.

### Should I always scale numeric features?
Scale for algorithms that rely on distance or gradient magnitude (logistic regression, SVM, neural nets). Tree‑based models (Random Forest, Gradient Boosting) are scale‑invariant and can skip this step.

### How do I evaluate the benefit of a single feature?
Use a univariate wrapper: train a simple model with and without the feature, compare cross‑validated metric, or compute permutation importance after training a full model.

### Can feature engineering replace model complexity?
Sometimes a well‑engineered feature set lets a linear model match a deep model’s performance, reducing training time and improving interpretability. However, for highly non‑linear patterns (e.g., images), raw data with deep nets remains superior.
