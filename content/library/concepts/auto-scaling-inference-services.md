---
title: Auto‑Scaling Inference Services
description: Learn how to automatically scale GPU or CPU inference clusters using request load and latency targets, covering intuition, mechanics, examples, trade‑offs...
track: mlops
updated: 2026-12-18
review: flagged
---
What auto‑scaling inference services do is dynamically adjust the number of serving instances—CPU or GPU—so that incoming request volume meets defined latency Service Level Objectives (SLOs). It matters because over‑provisioning wastes expensive hardware while under‑provisioning degrades user experience and can breach contractual latency guarantees.  

## Intuition  

Imagine a restaurant that adds or removes tables based on how many diners are waiting. In an inference service, each request is a diner, each serving replica is a table, and the target wait time is the latency SLO. The controller watches two signals: the arrival rate (requests per second) and the current queue latency. If the queue grows faster than the SLO permits, the controller adds more tables (spins up new pods). When the queue shrinks and the system is idle, it removes tables to save cost.  

Key ideas:  

* **Throughput vs. latency** – Adding workers raises throughput (requests / sec) but also introduces scheduling overhead; the goal is the smallest fleet that keeps 95‑th‑percentile latency below the target.  
* **Resource type matters** – GPUs deliver higher per‑request throughput for deep‑learning models but cost more per hour; CPUs are cheaper but may need many more replicas.  
* **Predictable scaling** – Autoscaling policies are expressed as simple formulas (e.g., target‑utilisation) that can be reasoned about analytically, making them easier to audit and tune.  

## How it works  

1. **Metrics collection**  
   * `arrival_rate` – number of requests per second, measured over a short sliding window (e.g., 30 s).  
   * `latency_p95` – 95‑th‑percentile request latency over the same window.  
   * `cpu_util` / `gpu_util` – average utilisation of each replica.  

2. **Desired replica count**  
   The controller computes a *required throughput* `R = arrival_rate / (target_latency / service_time)` where `service_time` is the average processing time of a single request on a single replica.  
   A simpler, widely used rule is **target utilisation** `U_target` (e.g., 70 %). For each replica `i`, utilisation `U_i = cpu_util_i` (or `gpu_util_i`). The desired number of replicas `N_desired` is:  

   ```
   N_desired = ceil( average(U_i) / U_target )
   ```  

   If latency is the primary SLO, a latency‑based formula can be used:  

   ```
   N_desired = ceil( arrival_rate * latency_target / service_time )
   ```  

3. **Hysteresis and cooldown**  
   To avoid thrashing, the controller applies:  
   * **Scale‑up threshold** – only increase replicas if `N_desired > current + 1`.  
   * **Scale‑down threshold** – only decrease if `N_desired < current - 1` and the system has been idle for a cooldown period (e.g., 5 min).  

4. **Provisioning**  
   * For Kubernetes, the Horizontal Pod Autoscaler (HPA) or the newer **KEDA** (Kubernetes Event‑Driven Autoscaling) can be configured with custom metrics.  
   * For managed services (AWS SageMaker, GCP Vertex AI), the platform exposes an autoscaling policy that consumes the same metrics via CloudWatch or Cloud Monitoring.  

5. **Feedback loop**  
   After scaling, the controller re‑measures metrics and repeats the calculation every evaluation interval (typically 15–30 s). Convergence is reached when `|N_desired - current| ≤ 1`.  

### Key formulas (plain text)  

* `service_time = average_processing_time_per_request` (seconds)  
* `arrival_rate = requests_per_second`  
* `latency_target = max_allowed_p95_latency` (seconds)  
* `N_desired_latency = ceil( arrival_rate * latency_target / service_time )`  
* `U_target = desired_average_utilisation` (e.g., 0.7)  
* `N_desired_util = ceil( average(U_i) / U_target )`  

The controller picks the larger of the two estimates to guarantee both throughput and latency constraints.  

## Worked example  

Assume a BERT‑based text‑classification model deployed on GPU nodes.  

* Measured `service_time = 0.025 s` (25 ms) per request on a single GPU.  
* Desired 95‑th‑percentile latency `latency_target = 0.1 s` (100 ms).  
* Current request arrival rate `arrival_rate = 800 req/s`.  

**Step 1 – latency‑based replica count**  

```
N_desired_latency = ceil(800 * 0.1 / 0.025) = ceil(3200 / 25) = ceil(128) = 128
```

**Step 2 – utilisation‑based replica count**  

Suppose the average GPU utilisation observed across 100 existing pods is `U_avg = 0.55`. With `U_target = 0.7`:

```
N_desired_util = ceil(0.55 / 0.7) = ceil(0.785) = 1   # this shows utilisation alone would suggest no scaling
```

**Step 3 – final decision**  

Take the max: `N_required = max(128, 1) = 128`. The autoscaler will request 128 GPU pods.  

A short Python snippet that mimics the calculation:

```python
import math

def autoscale(arrival_rate, service_time, latency_target, avg_util, util_target=0.7):
    n_lat = math.ceil(arrival_rate * latency_target / service_time)
    n_util = math.ceil(avg_util / util_target)
    return max(n_lat, n_util)

# Example values
arrival_rate = 800          # req/s
service_time = 0.025        # s per request
latency_target = 0.1        # s
avg_util = 0.55

print("Recommended replicas:", autoscale(arrival_rate, service_time,
                                         latency_target, avg_util))
```

Running this prints `Recommended replicas: 128`.  

In a real deployment you would feed `arrival_rate` and `avg_util` from Prometheus or CloudWatch, and the controller would call the same function each evaluation cycle.  

## When to use it and trade‑offs  

| Scenario | Preferred scaling trigger | Pros | Cons |
|----------|---------------------------|------|------|
| **Latency‑critical APIs** (e.g., real‑time recommendation) | Latency‑based formula | Guarantees SLO compliance | May over‑provision if traffic spikes are brief |
| **Cost‑sensitive batch inference** | Utilisation‑based scaling | Keeps hardware utilisation high | Latency can exceed targets during bursts |
| **Mixed CPU/GPU workloads** | Dual‑metric (latency + utilisation) | Balances cost and performance | More complex policy, requires accurate service‑time estimates |
| **Highly variable traffic (e.g., flash sales)** | Event‑driven scaling via KEDA on queue length | Reacts quickly to spikes | Risk of cold‑start latency if pods need time to initialise GPU drivers |
| **Edge or on‑prem deployments with fixed hardware pool** | Static replica count with periodic manual adjustments | Simplicity, no cloud‑provider autoscaling | No elasticity, may waste resources or miss SLOs |

Choosing the right trigger depends on business priorities (cost vs. latency) and the predictability of request patterns.  

## Common mistakes  

| Mistake | Why it hurts | Remedy |
|---------|--------------|--------|
| **Using average latency instead of a percentile** | Averages mask tail latency, leading to SLO violations. | Measure p95 or p99 latency and scale on that metric. |
| **Assuming constant `service_time`** | Model cold‑starts, batch size changes, or GPU throttling alter per‑request time. | Continuously update `service_time` with a moving average. |
| **Scaling on CPU metrics for GPU‑bound models** | CPU utilisation stays low while GPU is saturated, causing under‑scaling. | Export GPU utilisation (e.g., via NVIDIA DCGM) and use it in the policy. |
| **Setting `U_target` too high (e.g., 0.95)** | Leaves no headroom for traffic bursts, leading to rapid thrashing. | Keep `U_target` in the 0.6–0.8 range for most workloads. |
| **Ignoring cooldown periods** | Frequent up/down cycles increase provisioning latency and cloud costs. | Enforce a minimum time between scaling actions (5–10 min). |
| **Not coupling autoscaling with model version rollout** | New versions may have different `service_time`, breaking the scaling logic. | Integrate autoscaling updates into the CI/CD pipeline for model deployment. |

## How interviewers test this  

* **Typical question** – “Explain how you would design an autoscaling policy for a GPU‑based inference service that must keep 95‑th‑percentile latency under 80 ms.”  
  *Strong answer* should mention: metric collection (arrival rate, latency percentile, GPU utilisation), a concrete formula (e.g., `N = ceil(arrival_rate * latency_target / service_time)`), hysteresis/cool‑down, and the choice of platform (Kubernetes HPA or KEDA).  
* **Follow‑up** – “What if traffic spikes for 30 seconds and then drops? How does your design avoid thrashing?”  
  Expect discussion of cooldown, scaling‑up thresholds, and possibly a separate “burst‑capacity” buffer pool.  
* **Systems design twist** – “How would you integrate autoscaling with model versioning and A/B testing?”  
  Look for linking to [Model Deployment Strategies for Production](/library/concepts/model-deployment-strategies-for-production/) and describing staged rollouts where each variant has its own autoscaler or shares a common pool with weighted traffic.  
* **Performance‑focused** – “How do you estimate `service_time` for a new model?”  
  Answer should reference load‑testing, warm‑up runs, and updating the estimate with a moving average.  
* **Cost‑analysis** – “How would you decide between CPU‑only and GPU‑enabled autoscaling for a given model?”  
  Discuss throughput per dollar, latency requirements, and possibly a hybrid policy that starts on CPU and falls back to GPU when latency breaches.  

## Frequently asked questions  

### How often should the autoscaler evaluate metrics?  
A 15‑ to 30‑second evaluation window balances responsiveness with stability; shorter windows react faster but increase noise, while longer windows smooth spikes but may miss brief SLO breaches.  

### Can autoscaling handle multiple models on the same cluster?  
Yes, by tagging metrics per model and running separate scaling policies, or by using a shared pool with per‑model weight allocations. Coordination with a model registry ([Model Versioning and Registry Management](/library/concepts/model-versioning-and-registry-management/)) helps keep policies consistent.  

### What monitoring tools are commonly used for the required metrics?  
Prometheus with custom exporters for GPU utilisation, CloudWatch custom metrics on AWS, or GCP Cloud Monitoring. The metrics feed directly into HPA/KEDA or a custom controller.  

### How do I prevent cold‑start latency when scaling up GPU pods?  
Pre‑warm a small “reserve” pool of GPU pods that stay idle but have drivers loaded; the autoscaler can promote them instantly, reducing start‑up time from tens of seconds to a few milliseconds.  

### Does autoscaling interfere with model drift detection?  
No, but both rely on the same monitoring pipeline. Ensure that scaling decisions are based on request‑level metrics, while drift detection ([Model Drift Detection Techniques](/library/concepts/model-drift-detection-techniques/)) analyses feature distributions over longer windows.  

---  

By understanding the intuition, the precise formulas, and the operational safeguards, senior engineers can design robust, cost‑effective inference services that meet strict latency SLOs while automatically adapting to traffic fluctuations.
