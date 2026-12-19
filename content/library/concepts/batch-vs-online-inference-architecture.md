---
title: Batch vs Online Inference Architecture
description: Learn the trade‑offs between batch and online inference, when to choose each, common pitfalls, and how interviewers evaluate your understanding.
track: mlops
updated: 2026-12-18
review: passed
---
What batch and online inference are, and why they matter: batch inference runs predictions on large data sets at scheduled intervals, while online (real‑time) inference serves a single request instantly. Choosing the right mode impacts latency, cost, scalability, and model freshness for production systems.  

## Intuition  

Think of batch inference as a nightly report that processes all transactions from the previous day. The system can afford minutes or hours of latency because the result is used for downstream analytics, risk scoring, or model retraining. Online inference is like a recommendation engine that must respond within milliseconds to a user’s click. The core tension is between **throughput** (how many predictions per second you can handle) and **latency** (how quickly each prediction is returned).  

Batch pipelines can amortise expensive preprocessing, heavy feature joins, and GPU utilisation across millions of rows. They also simplify versioning because the entire input snapshot is immutable. Online pipelines must keep feature stores, model servers, and routing logic hot, often at higher infrastructure cost, but they enable per‑event personalization and immediate feedback loops.  

## How it works  

1. **Data ingestion**  
   *Batch*: Pull a static snapshot from a data lake or warehouse (e.g., a Parquet file for the previous hour).  
   *Online*: Stream a single event from a message broker or HTTP request.  

2. **Feature preparation**  
   *Batch*: Run a full feature pipeline, possibly joining several tables, applying heavy transformations, and writing the result to a temporary store.  
   *Online*: Query a low‑latency feature store (see [Feature Store Architecture and Best Practices](/library/concepts/feature-store-architecture-and-best-practices/)) and apply only deterministic, fast transforms.  

3. **Model loading**  
   *Batch*: Load the model once per job, optionally using a larger batch size to maximise GPU utilisation.  
   *Online*: Keep the model resident in memory inside a serving container; use lightweight frameworks (e.g., TorchServe, TensorFlow Serving).  

4. **Prediction**  
   *Batch*: Compute `pred = model(batch_features)` where `batch_features` is a matrix `N × D`. Throughput is `N / time`.  
   *Online*: Compute `pred = model(single_feature)`; latency is measured as `time_per_request`.  

5. **Post‑processing & delivery**  
   *Batch*: Write predictions to a data lake, trigger downstream jobs, or update a model‑training dataset.  
   *Online*: Return the prediction over HTTP, push to a downstream service, or log for immediate monitoring.  

**Key formulas**  

- **Throughput** (batch) = `N / T_batch` where `N` is number of records, `T_batch` total wall‑clock time.  
- **Latency** (online) = `T_inference + T_feature + T_network`.  
- **Cost per prediction** (approx.) = `(instance_cost_per_hour * runtime_hours) / N`. Batch typically reduces this ratio because `runtime_hours` is shared across many predictions.  

## Worked example  

Suppose a fraud detection model processes 10 million transactions daily.  

```python
import numpy as np
import torch
from torch import nn

# Dummy model: single linear layer
class FraudModel(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(x))

model = FraudModel(d=20).eval()
model.cuda()                     # <-- move model to GPU

# Batch inference simulation
batch_size = 100_000
num_records = 10_000_000
features = torch.randn(num_records, 20)          # pretend feature matrix
start = torch.cuda.Event(enable_timing=True)
end   = torch.cuda.Event(enable_timing=True)

torch.cuda.synchronize()
start.record()
with torch.no_grad():
    for i in range(0, num_records, batch_size):
        batch = features[i:i+batch_size].cuda()
        _ = model(batch)
end.record()
torch.cuda.synchronize()
elapsed_ms = start.elapsed_time(end)
print(f"Batch throughput: {num_records/ (elapsed_ms/1000):.0f} preds/sec")
```

Running on a single V100 GPU typically yields **≈ 250 k predictions per second**, so the whole day’s data finishes in ~40 seconds of GPU time.  

For online inference, the same model serves a single request:

```python
import time, torch

model.cuda()                     # <-- ensure model is on the same device

def serve_one(sample):
    start = time.time()
    with torch.no_grad():
        pred = model(sample.cuda())
    latency = (time.time() - start) * 1000   # ms
    return pred.item(), latency

sample = torch.randn(1, 20)
pred, ms = serve_one(sample)
print(f"Latency: {ms:.2f} ms, prediction={pred:.3f}")
```

A well‑tuned serving container typically reports **1–3 ms latency** per request, dominated by network and feature‑lookup overhead.  

## When to use it and trade‑offs  

| Aspect                | Batch inference                              | Online (real‑time) inference                     |
|-----------------------|----------------------------------------------|--------------------------------------------------|
| Latency requirement   | Minutes–hours acceptable                     | Sub‑second (often < 100 ms)                      |
| Throughput need       | Very high (10⁶–10⁸ records per run)          | Moderate (10–10 k rps)                           |
| Feature complexity    | Heavy joins, expensive aggregations          | Low‑latency, pre‑materialised features           |
| Cost efficiency       | High (GPU utilisation amortised)             | Higher (always‑on instances, auto‑scaling)      |
| Model freshness       | Updated per schedule (e.g., nightly)        | Can incorporate latest weights via hot‑swap      |
| Failure impact        | Delayed batch can be re‑run                  | Single request failure visible to user          |
| Monitoring            | Batch‑level drift detection (see [Model Drift Detection Techniques](/library/concepts/model-drift-detection-techniques/)) | Per‑request latency & error rates (see [Monitoring Model Performance in Production](/library/concepts/monitoring-model-performance-in-production/)) |

Choose batch when the business tolerates delay and the feature pipeline is heavyweight. Choose online when user experience or downstream control loops depend on immediate predictions.  

## Common mistakes  

1. **Treating batch as “cheaper” without measuring** – ignoring the cost of data movement and storage can make batch more expensive than a modestly sized online service.  
2. **Loading the model per request** – defeats the purpose of online serving; leads to high latency and resource churn.  
3. **Using the same feature pipeline for both modes** – batch pipelines often contain non‑deterministic steps (e.g., time‑window aggregations) that break real‑time consistency.  
4. **Neglecting versioning** – batch jobs may run with stale model versions if the deployment pipeline (see [Model Deployment Strategies for Production](/library/concepts/model-deployment-strategies-for-production/)) is not integrated.  
5. **Over‑provisioning online capacity** – failing to configure auto‑scaling (see [Auto‑Scaling Inference Services](/library/concepts/auto-scaling-inference-services/)) leads to wasted spend during low traffic.  

## How interviewers test this  

*Typical question*: “Explain the difference between batch and online inference and when you would pick each.”  
A strong answer: define both modes, cite latency vs throughput, discuss feature store implications, and mention cost and model‑freshness considerations.  

*Follow‑up probes*:  
- “How would you minimise latency for an online service?” (answer: keep model warm, use low‑latency feature store, optimise request path, enable hardware acceleration).  
- “What monitoring would you put in place for each mode?” (answer: batch‑level drift checks, online latency histograms, error‑rate alerts).  
- “Describe a scenario where you would combine both.” (answer: run nightly batch scoring for risk‑tier assignment, but also expose an online endpoint for high‑value customers).  

Interviewers may also ask you to sketch a simple pipeline diagram or write pseudo‑code for the feature lookup step.  

## Frequently asked questions  

### How does model versioning differ between batch and online inference?  
Batch jobs can pin a specific model version at start time, ensuring reproducibility. Online services usually reference a mutable endpoint; a deployment strategy must support atomic swaps (e.g., blue‑green) to avoid serving mixed versions.  

### Can I use the same hardware for both modes?  
Yes, but you typically separate workloads: batch jobs run on spot or pre‑emptible instances to reduce cost, while online serving runs on reserved or autoscaled instances to guarantee latency.  

### What role does a feature store play in online inference?  
A feature store provides low‑latency, point‑lookup access to pre‑computed features, eliminating costly joins at request time. It also enforces consistency between training and serving data.  

### How do I handle data drift in a batch pipeline?  
Run drift detection after each batch run (see [Data Drift Detection and Mitigation](/library/interview-questions/data-drift-detection-and-mitigation/)) and trigger a retraining job if the drift exceeds a threshold.  

### Is it ever acceptable to serve stale predictions from a batch job in a real‑time UI?  
Only if the business impact of stale data is negligible (e.g., daily sales forecasts displayed on a dashboard). For user‑facing decisions, freshness is usually a hard requirement, so online inference is preferred.  

### How does auto‑scaling differ for batch versus online services?  
Batch jobs scale horizontally at the job level (e.g., Spark executors) based on data size. Online services use request‑rate metrics to spin up or down containers, often via Kubernetes Horizontal Pod Autoscaler configured with latency targets.
