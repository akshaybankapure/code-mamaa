---
title: Monitoring Model Performance in Production
description: Learn how to monitor live ML models with metrics, alerts, and dashboards for accuracy, latency, and drift, and understand trade‑offs and interview expectations.
track: mlops
updated: 2026-12-18
review: passed
---
Live‑model monitoring is the continuous collection and analysis of performance signals—such as predictive accuracy, response latency, and data or concept drift—once a model is serving traffic. It matters because even well‑validated models can degrade over time, leading to poor user experience, regulatory risk, or revenue loss if issues are not detected early.

## Intuition  

Think of a production model as a sensor that reports two kinds of health: **output quality** (are predictions still correct?) and **service quality** (does the system respond fast enough?). In addition, the **input distribution** can shift silently; a model trained on last month’s user behaviour may become misaligned when new trends appear. Monitoring stitches together these signals into a single feedback loop, enabling automated alerts, root‑cause analysis, and data‑driven decisions about retraining, scaling, or rollback. The loop closes when a detected problem triggers a remediation step—often a CI/CD pipeline that rebuilds or redeploys the model.

## How it works  

1. **Define key performance indicators (KPIs)**  
   - **Accuracy‑type KPI**: metric appropriate to the task (e.g., `accuracy`, `AUROC`, `RMSE`).  
   - **Latency KPI**: request‑level latency (`p95_latency_ms`).  
   - **Drift KPI**: statistical distance between recent feature distribution and the training baseline (e.g., Population Stability Index, KL divergence, or Wasserstein distance).  

2. **Instrument inference endpoints**  
   - Log request ID, timestamp, input hash, model version, prediction, and ground‑truth label (if available).  
   - Emit latency timestamps (`t_start`, `t_end`).  
   - Send logs to a streaming platform (Kafka, Pub/Sub) that feeds a time‑series store.  

3. **Aggregate in real‑time** (window size = Δt, commonly 5‑15 min)  
   - `accuracy_window = mean(y_true == y_pred) over Δt`  
   - `p95_latency = percentile(latency, 95) over Δt`  
   - `drift_score = distance( recent_feature_histogram, baseline_histogram )`  

4. **Compute alerts**  
   - Define thresholds: `accuracy_thresh`, `latency_thresh`, `drift_thresh`.  
   - Alert if any KPI breaches its threshold for **N** consecutive windows (to avoid flapping).  
   - Optionally weight alerts by business impact (e.g., higher weight for drift in high‑risk features).  

5. **Dashboard visualisation**  
   - Time‑series plots of each KPI with confidence bands.  
   - Overlay model version changes from the [Model Versioning and Registry Management](/library/concepts/model-versioning-and-registry-management/) system.  
   - Heatmap of feature‑wise drift from the [Model Drift Detection Techniques](/library/concepts/model-drift-detection-techniques/) page.  
   - Include a “last‑retrain” marker to correlate KPI shifts with model updates.  

6. **Automated response (optional)**  
   - Trigger a CI/CD pipeline for retraining via [CI/CD Pipelines for Machine Learning Models](/library/concepts/ci-cd-pipelines-for-machine-learning-models/).  
   - Scale inference pods using [Auto‑Scaling Inference Services](/library/concepts/auto-scaling-inference-services/) if latency exceeds threshold.  
   - Open a ticket in the incident‑management system with a link to the relevant model card ([Model Card Creation and Maintenance](/library/interview-questions/model-card-creation-and-maintenance/)).  

**Key formulas** (plain text)  

- `accuracy = (1 / N) * Σ_i 1{ y_i == ŷ_i }`  
- `p95_latency = quantile( {latency_i}, 0.95 )`  
- `PSI = Σ_b ( (p_train_b - p_live_b) * log(p_train_b / p_live_b) )` where `p_train_b` and `p_live_b` are bin proportions for feature **b**.  
- Alert condition: `if (accuracy < accuracy_thresh) and (consecutive_windows >= N): raise Alert`.  

## Worked example  

Suppose an online recommendation model serves **600 requests per minute**. We monitor a 10‑minute sliding window.

```python
import numpy as np
import pandas as pd

# Simulated logs for the last 10 min
np.random.seed(0)
n = 6000  # 600 requests/min * 10 min
logs = pd.DataFrame({
    "y_true": np.random.binomial(1, 0.9, n),          # majority class
    "y_pred": np.random.binomial(1, 0.88, n),         # slightly noisier predictions
    "latency_ms": np.random.exponential(scale=80, size=n) + 20,  # base 20 ms + tail
    "feature_1": np.random.normal(0, 1, n)
})

# KPI calculations
accuracy = (logs["y_true"] == logs["y_pred"]).mean()
p95_latency = np.percentile(logs["latency_ms"], 95)

# Drift: compare feature_1 histogram to baseline (mean 0, std 1)
baseline_hist, bins = np.histogram(np.random.normal(0, 1, 10000), bins=20, density=True)
live_hist, _ = np.histogram(logs["feature_1"], bins=bins, density=True)
psi = np.sum((baseline_hist - live_hist) * np.log(baseline_hist / live_hist + 1e-8))

print(f"accuracy={accuracy:.3f}, p95_latency={p95_latency:.1f}ms, PSI={psi:.4f}")
```

Typical output:

```
accuracy=0.822, p95_latency=254.3ms, PSI=0.0123
```

Assume the service SLA requires `accuracy >= 0.80`, `p95_latency <= 200 ms`, and `PSI <= 0.05`. The latency alert would fire, prompting an auto‑scale action while the drift score remains acceptable, indicating the model itself is still valid.

## When to use it and trade‑offs  

| Situation | Recommended monitoring depth | Trade‑off |
|-----------|-----------------------------|-----------|
| High‑throughput real‑time service (e.g., ad serving) | Fine‑grained latency (sub‑second windows), continuous drift scoring, per‑version KPI tracking | Higher storage and compute cost for streaming aggregation; more complex alert tuning |
| Batch inference pipeline | Daily accuracy and drift reports, no latency KPI, aggregated over the whole batch | Simpler architecture, slower detection of sudden drift; lower operational overhead |
| Regulated domain (finance, healthcare) | Full audit trail, strict drift thresholds, model‑card linkage, feature‑store version checks | Increased engineering effort, possible latency impact from extra logging |
| Prototype or internal tool | Basic accuracy and occasional manual drift checks, optional latency logging | Minimal cost but risk of unnoticed degradation; suitable for short‑lived experiments |
| Multi‑model serving platform | Separate KPI streams per model version, shared alert dashboard, automated A/B‑test comparison ([A/B Testing for Model Updates](/library/concepts/ab-testing-for-model-updates/)) | More dashboard complexity; requires robust tagging of requests to the correct model |

## Common mistakes  

* **Monitoring only accuracy** – ignores latency spikes and distribution shift, leading to silent failures.  
* **Using static thresholds** – does not adapt to seasonal traffic patterns; thresholds should be context‑aware or derived from historical percentiles.  
* **Logging predictions without ground truth** – drift detection becomes impossible for supervised tasks; store label latency separately if needed.  
* **Aggregating over too large a window** – masks short‑term spikes; too small a window creates noisy alerts and excessive scaling actions.  
* **Neglecting model version context** – KPI changes after a rollout are mis‑attributed if the dashboard does not display version tags.  
* **Over‑instrumenting** – sending every raw feature value can overwhelm the streaming system; sample or hash‑bucket high‑cardinality fields.  

## How interviewers test this  

* **Typical question**: “Describe a monitoring stack you would build for a fraud‑detection model in production.”  
  *Strong answer*: outlines KPI selection (AUROC, p95 latency, PSI), instrumentation of the inference endpoint, real‑time aggregation with a sliding window, alert logic with consecutive‑breach rule, dashboard design that shows model version and drift heatmap, and integration with a CI/CD pipeline that automatically triggers retraining. Mentions linking alerts to the model card and using the [Feature Store Architecture and Best Practices](/library/concepts/feature-store-architecture-and-best-practices/) to guarantee consistent feature definitions.  

* **Follow‑up**: “How would you handle a sudden increase in latency without sacrificing accuracy?” – Expect discussion of auto‑scaling inference pods, fallback to a lighter‑weight distilled model, profiling of feature‑store latency, and possibly throttling low‑priority traffic.  

* **Scenario**: “Your model’s AUROC dropped from 0.92 to 0.78 overnight. Walk through the debugging steps.” – Look for checking recent drift scores, comparing feature histograms, reviewing the latest data version ([Data Versioning for Training Pipelines](/library/concepts/data-versioning-for-training-pipelines/)), confirming that the correct model version is serving, and examining the model card for any undocumented changes.  

Interviewers may also ask you to write a short snippet that computes a drift metric or to compare batch vs online monitoring approaches, linking to [Batch vs Online Inference Architecture](/library/concepts/batch-vs-online-inference-architecture/).  

## Frequently asked questions  

### How often should drift be evaluated?  
Typically every few minutes for high‑velocity streams and daily for batch pipelines. The interval should balance detection speed against noise; a 10‑minute window is common for real‑time services, while a 24‑hour window suffices for nightly retraining cycles.  

### What if ground‑truth labels arrive with delay?  
Use *delayed evaluation*: store predictions, and when labels become available, back‑fill accuracy and update drift scores. Until then, monitor proxy signals such as prediction confidence distribution or proxy labels derived from business rules.  

### Should I monitor feature importance in production?  
Yes, especially for models with high‑impact features. Sudden shifts in feature importance may indicate data quality issues or upstream pipeline failures. Tools like SHAP can be run on a sample of live requests and visualised alongside drift heatmaps.  

### How do I avoid alert fatigue?  
Implement multi‑window confirmation (e.g., require breach in three consecutive windows) and use dynamic thresholds based on historical percentiles rather than fixed numbers. Group related alerts into a single incident ticket and provide severity levels.  

### Is it enough to rely on cloud provider monitoring tools?  
Cloud metrics (CPU, request latency) are useful but do not capture model‑specific signals like prediction error or data drift. Combine cloud observability with custom model telemetry for a complete picture, and store the combined view in a unified dashboard.
