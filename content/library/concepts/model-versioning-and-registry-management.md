---
title: Model Versioning and Registry Management
description: Learn how to track model artifacts, metadata, and lineage using registries like MLflow or DVC, covering intuition, mechanics, examples, trade‑offs, and...
track: mlops
updated: 2026-12-17
review: passed
---
Model versioning and registry management record every trained model, its parameters, data dependencies, and evaluation metrics so teams can reproduce, compare, and safely promote models to production. Without a reliable registry, models become opaque, rollbacks are risky, and regulatory audits are impossible.

## Intuition  

Think of a model registry as a **source‑code repository for trained models**. Just as Git stores code snapshots, a registry stores immutable model artifacts (weights, serialized pipelines) together with structured metadata (hyper‑parameters, training data version, performance numbers). This creates a single source of truth that links a model to the exact code, data, and environment that produced it, enabling:

* **Reproducibility** – anyone can retrieve a model artifact and either re‑run the same training pipeline (using the logged code, data hash, and environment) to obtain the same model, or load the artifact to obtain identical inference results.  
* **Traceability** – lineage graphs show which data version, feature set, and code commit led to a particular model version.  
* **Governance** – auditors can query who created a model, when, and under what conditions.  
* **Collaboration** – multiple engineers can experiment in parallel without overwriting each other’s work.  

Registries also expose APIs that CI/CD pipelines and deployment tools can call, turning model promotion into a repeatable, automated step.

## How it works  

A typical registry (MLflow, DVC, or a custom solution) follows these steps:

1. **Artifact storage** – Model files are written to an immutable object store (e.g., S3, GCS, Azure Blob). The registry records the storage URI.  
2. **Metadata capture** – At the end of a training run, a JSON/YAML payload is generated containing:  
   * `run_id` – unique identifier for the training execution.  
   * `model_version` – monotonic integer or semantic tag (e.g., `v1.2.0`).  
   * `parameters` – dictionary of hyper‑parameters.  
   * `metrics` – key‑value pairs such as `accuracy: 0.92`, `val_loss: 0.31`.  
   * `data_version` – hash or tag of the training dataset (often produced by a data versioning tool).  
   * `environment` – Docker image digest, conda env file, or pip freeze output.  
3. **Lineage linking** – The registry stores foreign keys to related entities:  
   * `parent_model_version` (if the model was fine‑tuned).  
   * `feature_store_snapshot_id` (when a feature store is used).  
4. **Version increment** – When a new model is logged, the registry atomically increments the version counter, ensuring no two runs receive the same version.  
5. **Transition stages** – Registries expose a state machine (`None` → `Staging` → `Production` → `Archived`). Transitions are recorded with timestamps and the user who performed them.  
6. **Query API** – Clients can request the “latest production model”, list all models that meet a metric threshold, or retrieve the full lineage graph.  

### Core formulas  

* **Artifact hash** – `hash = SHA256(file_bytes)`. Guarantees immutability; any change yields a new hash and thus a new version.  
* **Metric aggregation for promotion** – A simple rule might be `promote if accuracy >= 0.90 and val_loss <= 0.35`. More complex policies can use weighted scores:  
  `score = w1 * accuracy - w2 * val_loss` where `w1, w2` are chosen by the product team.  
* **Lineage depth** – For a model `M`, `depth = 1 + max(depth(parent))` if a parent exists, else `0`. This helps visualise how many fine‑tuning steps have occurred.

## Worked example  

Below is a minimal MLflow‑based workflow that trains a scikit‑learn model, logs the artifact and metadata, and promotes the model to production if it meets a threshold.

```python
import mlflow
import mlflow.sklearn
import hashlib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def deterministic_hash(*arrays):
    """Create a reproducible SHA‑256 hash from NumPy arrays."""
    hasher = hashlib.sha256()
    for arr in arrays:
        hasher.update(np.ascontiguousarray(arr).view(np.uint8))
    return hasher.hexdigest()

# 1. Load data and version it (here we just compute a hash)
X, y = load_breast_cancer(return_X_y=True)
data_hash = deterministic_hash(X, y)  # deterministic hash

# 2. Start an MLflow run
with mlflow.start_run(run_name="rf_experiment") as run:
    # Log data version
    mlflow.log_param("data_hash", data_hash)

    # Train
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=200, max_depth=5, random_state=0
    )
    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    mlflow.log_metric("val_accuracy", acc)

    # Log model artifact
    mlflow.sklearn.log_model(model, artifact_path="model")

    # Register model (creates a new version)
    model_uri = f"runs:/{run.info.run_id}/model"
    registered_name = "breast_cancer_rf"
    result = mlflow.register_model(model_uri, registered_name)

    # Transition stage if accuracy threshold met
    if acc >= 0.90:
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=registered_name,
            version=result.version,
            stage="Production",
            archive_existing_versions=True,
        )
```

Key points illustrated:

* The **data hash** links the model to the exact training data.  
* `mlflow.register_model` creates an immutable version entry.  
* `transition_model_version_stage` moves the model to the `Production` stage only when the metric threshold is satisfied.  

In a DVC‑centric pipeline, the same concepts appear as `.dvc` files tracking model files and a `dvc.yaml` stage that records parameters and metrics. The DVC remote (e.g., S3) stores the artifact, while `dvc metrics show` retrieves the latest values.

## When to use it and trade‑offs  

| Situation | Recommended tool | Benefits | Drawbacks |
|-----------|------------------|----------|-----------|
| Small team, single‑cloud storage | MLflow tracking server + local file store | Easy to set up, UI for model browsing | Limited built‑in data versioning; you need separate DVC or similar for data |
| Multi‑cloud, heavy data assets | DVC + remote object store (S3/GCS) | Strong data‑model coupling, Git‑like commands | No native UI for model stages; requires custom scripts for promotion |
| Enterprise governance, audit logs | Databricks‑hosted MLflow (managed service) or Azure ML Model Registry | Fine‑grained access control, lineage graphs, CI/CD hooks | Higher operational overhead, possible licensing cost |
| Rapid experimentation with many short‑lived models | Simple folder‑based versioning + metadata JSON | Minimal latency, no server process | Hard to enforce consistency, no central query API |

Choose a registry that matches the **scale of collaboration**, **regulatory requirements**, and **integration needs** (e.g., linking to CI/CD pipelines described in [/library/concepts/ci-cd-pipelines-for-machine-learning-models/](/library/concepts/ci-cd-pipelines-for-machine-learning-models/)).

## Common mistakes  

| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Overwriting model files instead of creating new versions | Breaks reproducibility; old runs cannot be rebuilt | Use immutable storage URIs; let the registry generate version numbers |
| Storing only performance metrics, not data or code hashes | Lineage is incomplete; you cannot prove the model’s provenance | Log `data_version`, `git_commit`, and environment specs together with metrics |
| Mixing development and production stages in the same registry without access control | Accidental promotion of untested models | Enforce role‑based permissions; separate staging and production namespaces |
| Ignoring model‑to‑model lineage (e.g., fine‑tuning) | Hard to trace bugs introduced by a parent model | Log `parent_model_version` whenever you load a previous model for further training |
| Relying on manual promotion steps | Human error, delayed rollbacks | Automate stage transitions in CI pipelines, as shown in [/library/concepts/ci-cd-pipelines-for-machine-learning-models/](/library/concepts/ci-cd-pipelines-for-machine-learning-models/) |

## How interviewers test this  

* **Typical question**: “Explain how you would ensure that a model deployed to production can be traced back to the exact training data and code version.”  
  *Strong answer*: Mention immutable artifact storage, logging of data hash, git commit SHA, environment descriptor, and registering the model with a versioned registry. Highlight automated promotion via CI/CD and audit‑ready metadata.  
* **Follow‑up**: “What would you do if two models have the same performance but different data versions?” – Discuss governance policies, data drift considerations, and possibly A/B testing (link to [/library/concepts/ab-testing-for-model-updates/](/library/concepts/ab-testing-for-model-updates/)).  
* **Scenario**: “Your team uses DVC for data versioning but has no model registry. How would you add one without disrupting existing pipelines?” – Answer should propose adding an MLflow tracking server, logging model artifacts as DVC outputs, and using DVC tags to link data versions.  
* **Depth probe**: “How do you handle model rollback when a production model shows sudden performance degradation?” – Talk about retrieving the previous `Production` version from the registry, redeploying, and triggering a drift detection job (see [/library/concepts/model-drift-detection-techniques/](/library/concepts/model-drift-detection-techniques/)).  

Interviewers look for awareness of **immutability**, **metadata completeness**, **automation**, and **auditability**.

## Frequently asked questions  

### How does a model registry differ from a simple file system bucket?  
A bucket stores files but lacks version counters, metadata schemas, and stage transitions. A registry couples each artifact with structured metadata and provides APIs for querying lineage and enforcing promotion policies.

### Can I use the same registry for both models and data?  
Yes, tools like DVC treat data and models uniformly as versioned artifacts. However, mixing them in a single namespace can complicate permission management; many teams keep a separate data versioning repo and a model registry for clarity.

### What is the role of a “stage” in MLflow?  
Stages (`None`, `Staging`, `Production`, `Archived`) encode the lifecycle state of a model version. Transitions are recorded with timestamps and user IDs, enabling controlled rollouts and rollbacks.

### How do I guarantee reproducibility across different compute environments?  
Log the full environment specification (Docker image digest, conda env file, or pip freeze) as part of the run metadata. When reproducing, spin up the exact environment before re‑training or inference.

### Is it safe to delete old model versions to save storage?  
Only if you have retained the necessary artifacts for compliance and reproducibility. A common practice is to archive older versions in cheaper
