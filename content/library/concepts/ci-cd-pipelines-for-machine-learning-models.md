---
title: CI/CD Pipelines for Machine Learning Models
description: Learn how to build end‑to‑end CI/CD pipelines for ML models using GitHub Actions and Argo, covering automation of training, testing, versioning, and deployment.
track: mlops
updated: 2026-12-17
review: flagged
---
What a CI/CD pipeline for machine learning does is automate the repetitive steps of training, validating, and releasing models so that code changes reliably produce reproducible artefacts. It matters because manual hand‑offs cause drift, hidden bugs, and long time‑to‑market, especially when models must be refreshed frequently.

## Intuition

Think of a traditional software CI/CD pipeline as a conveyor belt that turns source code into a running service. In MLOps the belt must also handle data, model artefacts, and experiment metadata. Each commit triggers a *training job* that consumes a frozen snapshot of data, produces a model file, runs unit‑style tests (e.g., schema checks, fairness checks), and registers the model in a model registry. If the tests pass, the artefact is promoted to a staging environment where integration tests (e.g., inference latency, A/B test sanity) run. Finally a deployment step pushes the model to production—often as a containerised service managed by Kubernetes and orchestrated by Argo Workflows. The intuition is that every change follows the same deterministic path, making failures easy to locate and roll‑backs trivial.

## How it works

1. **Source control trigger** – A push or pull‑request to the `main` branch fires a GitHub Actions workflow (`on: push`).  
2. **Environment provisioning** – The workflow spins up a Docker image defined in `Dockerfile.ml` that contains the same Python, library, and OS versions used in production.  
3. **Data version checkout** – Using a data‑versioning tool (e.g., DVC or LakeFS) the workflow pulls a specific data snapshot identified by a tag or hash. This guarantees reproducibility; the same code always sees the same training set.  
4. **Training step** – A Python script runs the training loop. Key formula:  

   `model = train(X_train, y_train, hyperparams)`  

   where `hyperparams` may be supplied by a hyperparameter‑optimisation job (e.g., Bayesian optimisation).  
5. **Model artefact creation** – The trained model is saved to `model.pkl` (or a Torch `state_dict`).  
6. **Testing stage** –  
   * **Unit tests**: `pytest` checks that the model can load, that feature columns match the feature store schema, and that inference on a tiny validation set meets a minimum accuracy (`accuracy >= 0.78`).  
   * **Statistical tests**: Compute a confidence interval for the validation metric; fail if the lower bound drops below a threshold.  
   * **Performance tests**: Run a short inference benchmark (`latency_ms = median(inference_time)`).  
7. **Model registration** – If all tests pass, the artefact is uploaded to a model registry (e.g., MLflow). The registry records: version, git SHA, data tag, hyperparameters, and metrics. This links to the concept of [Model Versioning and Registry Management](/library/concepts/model-versioning-and-registry-management/).  
8. **Argo workflow trigger** – GitHub Actions calls the Argo API (`argo submit`) with a parameter file that points to the newly registered model version.  
9. **Argo steps** –  
   * **Staging deployment**: Deploy the model container to a Kubernetes namespace `staging`.  
   * **Integration tests**: Run end‑to‑end tests against the staging service (e.g., send a batch of requests, verify response schema, compare predictions to a hold‑out set).  
   * **Canary promotion**: If integration passes, update a traffic‑splitting rule (e.g., Istio VirtualService) to route a small percentage of production traffic to the new version.  
   * **Monitoring hook**: Attach a Prometheus alert that watches for sudden degradation; if triggered, Argo automatically rolls back.  
10. **Production rollout** – After a configurable observation window (e.g., 30 minutes) without alerts, Argo promotes the model to the `production` namespace, optionally scaling it with the pattern described in [Auto‑Scaling Inference Services](/library/concepts/auto-scaling-inference-services/).  

The core “formula” for promotion can be expressed as:  

`promote = (unit_pass && stat_pass && perf_pass && canary_success && no_alerts)`  

If any term is false, the pipeline aborts and creates a GitHub issue with logs.

## Worked example

Below is a minimal GitHub Actions workflow that trains a scikit‑learn model, runs a pytest suite, registers the model with MLflow, and triggers an Argo workflow.

```yaml
name: ml-ci-cd
on:
  push:
    branches: [main]

jobs:
  train-test-deploy:
    runs-on: ubuntu-latest
    container:
      image: ghcr.io/yourorg/ml-base:latest   # contains Python, scikit‑learn, mlflow
    steps:
      - uses: actions/checkout@v3

      - name: Pull data snapshot
        run: |
          dvc pull data/train.parquet -r origin
          dvc pull data/val.parquet -r origin

      - name: Train model
        run: |
          python train.py --out model.pkl

      - name: Run tests
        run: |
          pytest tests/ --junitxml=report.xml
        env:
          DATA_TAG: ${{ steps.pull-data.outputs.tag }}

      - name: Register model
        env:
          MLFLOW_TRACKING_URI: https://mlflow.yourorg.com
        run: |
          mlflow models serve -m model.pkl -p 5000 &
          mlflow register -m model.pkl -n churn-model -v $(git rev-parse --short HEAD)

      - name: Trigger Argo
        run: |
          curl -X POST -H "Authorization: Bearer ${{ secrets.ARGO_TOKEN }}" \
          -d '{"parameters": {"model_version": "${{ steps.register.outputs.version }}"}}' \
          https://argo.yourorg.com/api/v1/workflows/default/submit
```

`train.py` (simplified):

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True)
args = parser.parse_args()

train = pd.read_parquet('data/train.parquet')
X, y = train.drop('target', axis=1), train['target']

model = RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42)
model.fit(X, y)

joblib.dump(model, args.out)
```

The corresponding `tests/test_model.py` checks loading, feature alignment, and a minimum ROC‑AUC:

```python
import joblib, pandas as pd
from sklearn.metrics import roc_auc_score

def test_load():
    m = joblib.load('model.pkl')
    assert hasattr(m, 'predict_proba')

def test_features():
    m = joblib.load('model.pkl')
    val = pd.read_parquet('data/val.parquet')
    X = val.drop('target', axis=1)
    # ensure columns match feature store schema
    assert list(X.columns) == ['age', 'income', 'tenure']

def test_accuracy():
    m = joblib.load('model.pkl')
    val = pd.read_parquet('data/val.parquet')
    X, y = val.drop('target', axis=1), val['target']
    preds = m.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, preds)
    assert auc >= 0.80
```

When the pipeline succeeds, Argo creates a workflow that deploys the Docker image `yourorg/churn-model:${GIT_SHA}` to the `staging` namespace, runs a curl‑based health check, and finally updates the production service.

## When to use it and trade‑offs

| Situation | Recommended pipeline | Benefits | Drawbacks |
|-----------|----------------------|----------|-----------|
| Frequent model retraining (daily/weekly) | Full CI/CD with GitHub Actions + Argo | Automated reproducibility, fast feedback, easy roll‑back | Higher infrastructure cost, more complex tooling |
| One‑off research experiments | Lightweight CI (only GitHub Actions, no Argo) | Simpler, low overhead | No automated canary, manual deployment steps |
| Multi‑team governance (audit, compliance) | CI/CD + model registry + strict gating | Traceability, audit logs, enforced standards | Longer cycle time, need for policy management |
| Edge or mobile inference | CI/CD that builds platform‑specific containers | Consistent builds across architectures | Requires cross‑compilation steps, larger CI matrix |

Use a full pipeline when the cost of a failed production rollout outweighs the added CI complexity. For exploratory work, a stripped‑down version saves time.

## Common mistakes

* **Versioning data but not code** – Forgetting to pin the exact data snapshot leads to nondeterministic models. Always couple a git SHA with a data tag.  
* **Hard‑coding credentials** – Storing API keys in the repository causes security breaches; use GitHub Secrets and Kubernetes secrets instead.  
* **Skipping performance tests** – Accuracy alone does not guarantee that the model meets latency SLAs; include latency benchmarks in the test suite.  
* **Deploying directly from the training container** – Mixing training and serving dependencies inflates image size and can cause runtime conflicts; build separate serving images.  
* **Ignoring canary failures** – If the canary step is omitted, a broken model can instantly affect all users. Implement automated rollback logic in Argo.  

## How interviewers test this

* **Typical question** – “Describe a CI/CD pipeline you would build for a churn‑prediction model that must be updated weekly.”  
  *Strong answer* outlines the trigger, data versioning, training container, unit & performance tests, model registration, Argo canary rollout, and monitoring hooks.  
* **Follow‑up** – “How do you guarantee reproducibility across runs?” – Mention data tags, Docker image immutability, and storing hyperparameters in the registry.  
* **Scenario** – “Your canary deployment shows a 5 % latency increase. What do you do?” – Explain automated rollback, investigation of resource limits, and possible model‑size optimisation (e.g., weight pruning).  
* **Depth probe** – “What metrics would you store in the model registry to support A/B testing?” – Accuracy, ROC‑AUC, latency, resource utilisation, and data‑drift indicators.  

Interviewers look for awareness of both tooling (GitHub Actions, Argo, MLflow) and the underlying principles (reproducibility, gating, observability).

## Frequently asked questions

### How does CI/CD differ for ML versus traditional software?
ML pipelines must version not only code but also data and model artefacts; they also need domain‑specific tests such as statistical validation and latency benchmarks.

### Can I use the same pipeline for both batch and online inference?
Yes, but the deployment step diverges: batch jobs may be scheduled via Airflow, while online services require a containerised endpoint and possibly auto‑scaling as described in [Auto‑Scaling Inference Services](/library/concepts/auto-scaling-inference-services/).

### What role does a feature store play in CI/CD?
A feature store provides a single source of truth for feature definitions, enabling the training step to import the same schema that the serving code will use, reducing feature‑drift bugs.

### How do I handle model drift detection in the pipeline?
Include a periodic validation job that compares recent prediction distributions against the training distribution; if drift exceeds a threshold, trigger a new training run automatically.

### Is it necessary to run hyperparameter optimisation inside the CI pipeline?
Not for every commit; usually run it as a separate nightly job. The CI pipeline should consume the best‑known hyperparameters from the registry to keep builds fast.
