---
title: Model Deployment Strategies for Production
description: Learn the differences between container‑based, serverless, and edge model deployment, how they work, when to choose each, common pitfalls, and interview tips.
track: mlops
updated: 2026-12-17
review: passed
---
Deploying a trained model to production means turning a static artifact into a service that can receive real‑time or batch requests, meet latency and scaling requirements, and stay maintainable. The three dominant strategies—container‑based, serverless, and edge deployment—address different trade‑offs in resource control, cost, and proximity to data sources, making the choice a core MLOps decision.  

## Intuition  

Think of model serving as delivering a product to customers.  

* **Container‑based** deployment is like shipping a ready‑made package to a warehouse you control. You decide the hardware, networking, and scaling policies, and you can run many instances behind a load balancer.  
* **Serverless** deployment is comparable to using a courier service that only charges when a package is actually delivered. The platform provisions compute on demand, abstracts the underlying servers, and automatically scales to zero when idle.  
* **Edge** deployment moves the warehouse to the customer’s doorstep—running inference on devices or gateways close to the data source. This reduces round‑trip latency and bandwidth usage but limits compute resources and update frequency.  

Choosing among them depends on three axes: latency requirements, traffic pattern (steady vs spiky), and operational overhead.  

## How it works  

### Container‑based serving  

1. **Container image**: Model artefact, inference code, and runtime (e.g., Python + PyTorch) are baked into a Docker image.  
2. **Registry**: Image is pushed to a container registry; versioning is tracked via tags, often coordinated with a model registry ([Model Versioning and Registry Management](/library/concepts/model-versioning-and-registry-management/)).  
3. **Orchestration**: A platform such as Kubernetes schedules pods. Each pod runs a server (e.g., FastAPI, TorchServe) exposing an HTTP/gRPC endpoint.  
4. **Scaling**: Horizontal Pod Autoscaler (HPA) uses a metric `requests_per_second` or CPU utilisation. The scaling rule can be expressed as  

   `desired_replicas = ceil(current_RPS / target_RPS_per_pod)`  

5. **Routing**: An Ingress or Service Mesh routes traffic, enabling A/B testing or canary releases.  

### Serverless serving  

1. **Function package**: The model file and a lightweight handler (e.g., AWS Lambda, Google Cloud Functions) are zipped.  
2. **Cold start**: First request triggers container creation; subsequent requests reuse the warm instance. Latency = `cold_start_latency + inference_latency`.  
3. **Auto‑scaling**: The platform creates as many instances as concurrent invocations, bounded by a concurrency limit.  
4. **Billing**:  

   `cost = (duration_ms / 1000) * (memory_MB / 1024) * price_per_GB_sec`  

Key formula for expected cost per million requests:  

`cost = (average_duration_ms / 1000) * memory_MB/1024 * price_per_GB_sec * 1e6`  

### Edge serving  

1. **Model conversion**: Large models are quantised or pruned (e.g., using ONNX Runtime, TensorRT) to fit device constraints.  
2. **Deployment artifact**: A binary or container is installed on the device, often via OTA (over‑the‑air) update pipelines.  
3. **Inference loop**: Sensor data triggers local inference; results may be sent upstream only when needed.  
4. **Resource budgeting**: On‑device inference latency ≈ `model_FLOPs / compute_throughput` (i.e., the number of arithmetic operations divided by the device’s compute throughput).  

Edge systems often combine a tiny inference engine with periodic batch uploads to a cloud for monitoring ([Monitoring Model Performance in Production](/library/concepts/monitoring-model-performance-in-production/)).  

## Worked example  

Suppose a fraud detection model (binary classifier) must serve 200 RPS with < 50 ms latency.  

```python
import torch, time
from fastapi import FastAPI
app = FastAPI()

model = torch.jit.load("fraud_classifier.pt")
model.eval()

@app.post("/predict")
def predict(features: list):
    start = time.time()
    x = torch.tensor(features).float()
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    latency = (time.time() - start) * 1000   # ms
    return {"prob": prob, "latency_ms": latency}
```

**Container‑based**: Build a Docker image, push to ECR, deploy on a 4‑core node pool. Set HPA target `RPS_per_pod = 80`. Desired replicas = `ceil(200/80) = 3`.  

**Serverless**: Package the same FastAPI app with `Mangum` for AWS Lambda. Allocate 1024 MB memory; measured average duration = 30 ms. Expected cost per million requests (price ≈ $0.00001667 per GB‑sec):  

```
cost = (0.03 s) * (1 GB) * 0.00001667 $/GB‑s * 1e6 ≈ $0.50
```

**Edge**: Quantise the model to int8, size drops from 120 MB to 30 MB. Deploy on an ARM Cortex‑A53 gateway with 1 GHz CPU; measured latency = 45 ms, satisfying the SLA while eliminating network hop.  

## When to use it and trade‑offs  

| Strategy      | Latency | Scaling pattern | Operational overhead | Cost model | Typical use case |
|---------------|---------|-----------------|----------------------|-----------|------------------|
| Container‑based | Low‑to‑moderate (10‑100 ms) | Predictable or bursty, can pre‑warm | High (cluster ops, CI/CD) | Fixed + variable (node hours) | High‑throughput APIs, multi‑model serving |
| Serverless    | Moderate (cold start 100‑500 ms, warm < 50 ms) | Highly variable, zero‑to‑many | Low (no infra) | Pay‑per‑invocation | Event‑driven pipelines, infrequent inference |
| Edge          | Very low (sub‑10 ms) | Limited by device count | High (model optimisation, OTA) | Device‑level cost, minimal cloud | IoT, AR/VR, privacy‑sensitive data |

Choose the column that aligns with your SLA, traffic predictability, and team expertise.  

## Common mistakes  

* **Ignoring cold‑start impact** – deploying large models to Lambda without warm‑up leads to SLA violations.  
* **Over‑provisioning containers** – allocating more CPU/GPU than needed inflates cost without latency benefit.  
* **Deploying un‑quantised models to edge** – exceeds memory and power budgets, causing crashes.  
* **Skipping version control** – mixing model artefacts with code changes makes rollback difficult; integrate with a model registry.  
* **Neglecting monitoring** – without drift detection or latency alerts, performance degradation goes unnoticed.  

## How interviewers test this  

* **Typical question**: “Explain the three main ways to deploy a model and when you would pick each.” A strong answer names container‑based, serverless, edge; describes latency, scaling, and ops trade‑offs; cites a concrete example.  
* **Follow‑up**: “How would you handle a sudden traffic spike for a containerised service?” Expect discussion of autoscaling policies, HPA metrics, and warm‑up strategies.  
* **Scenario**: “Your fraud model must run on a point‑of‑sale terminal with 5 ms latency. What changes are required?” Look for quantisation, model pruning, and edge OTA pipelines.  
* **Depth probe**: “What are the cost implications of moving from containers to serverless?” Candidate should write the cost formula and discuss cold‑start vs per‑invocation pricing.  

Interviewers may also ask you to sketch a CI/CD pipeline that integrates model versioning ([CI/CD Pipelines for Machine Learning Models](/library/concepts/ci-cd-pipelines-for-machine-learning-models/)) with the chosen deployment strategy.  

## Frequently asked questions  

### How does autoscaling differ between Kubernetes and serverless platforms?  
Kubernetes uses explicit metrics (CPU, custom RPS) and a scaling rule to add pods; scaling granularity is at the pod level and may have a minimum of one replica. Serverless platforms scale at the request level, creating new function instances per concurrent invocation, often with a hard concurrency limit.  

### Can I mix deployment strategies for the same model?  
Yes. A common pattern is to serve the majority of traffic via containers for steady load, while using a serverless endpoint for bursty, low‑volume features (e.g., ad‑hoc scoring). Edge devices can run a distilled version for latency‑critical paths.  

### What monitoring should I add for edge deployments?  
Collect local inference latency, device CPU/memory usage, and occasional health pings to a central service. Use these signals to trigger OTA model updates or roll back faulty versions.  

### Does quantisation affect model accuracy?  
Int8 quantisation typically introduces < 1 % absolute drop for well‑behaved networks, but it must be validated on a representative dataset. Calibration data and per‑channel scaling reduce error.  

### How do I handle model versioning across containers, serverless, and edge?  
Store each artefact (Docker image tag, Lambda version ARN, OTA bundle hash) alongside the model ID in a model registry. This enables reproducible rollbacks and audit trails.  

### When is it acceptable to ignore cold‑start latency?  
If the service processes a high volume of continuous requests (e.g., > 10 RPS) and the platform keeps instances warm, cold‑start impact becomes negligible. For sporadic workloads, serverless may still be cheaper despite occasional latency spikes.
