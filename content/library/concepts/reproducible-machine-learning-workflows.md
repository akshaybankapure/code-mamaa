---
title: Reproducible Machine Learning Workflows
description: Learn deterministic seeding, environment locking, and container snapshots to make ML pipelines reproducible, with code, trade‑offs, and interview tips.
track: mlops
updated: 2026-12-18
review: passed
---
## Intuition  

Think of a reproducible workflow as a locked‑down experiment: every variable that can influence the outcome—random number generators, library versions, OS packages, and even hardware quirks—is fixed. When you rerun the experiment months later or hand it to a teammate, the model’s metrics and predictions stay the same, just as a scientific paper should allow others to replicate its findings.

## How it works  

1. **Deterministic seeds**  
   * Set a global seed for all randomness sources. In Python:  
     ```python
     import random, numpy as np, torch
     SEED = 42
     random.seed(SEED)
     np.random.seed(SEED)
     torch.manual_seed(SEED)
     torch.cuda.manual_seed_all(SEED)
     torch.backends.cudnn.deterministic = True
     torch.backends.cudnn.benchmark = False
     ```  
   * The key rule is to **set the seed after importing the libraries but before any operation that draws random numbers** (e.g., before calling `torch.nn.init` or any other function that uses RNG).  

2. **Environment locking**  
   * Record exact versions of the interpreter and every dependency. Two common formats:  
     - `requirements.txt` generated with `pip freeze > requirements.txt`.  
     - `conda env export --no-builds > environment.yml`.  
   * For compiled libraries (e.g., OpenBLAS, cuDNN) capture the binary build hash or use a Docker base image tag that includes the exact CUDA version.  

3. **Container snapshots**  
   * Build a Docker image that contains the locked environment and the code. Example Dockerfile fragment:  
     ```dockerfile
     FROM python:3.11-slim
     COPY requirements.txt .
     RUN pip install --no-cache-dir -r requirements.txt
     COPY src/ /app/
     WORKDIR /app
     CMD ["python", "train.py"]
     ```  
   * Tag the image with a semantic version (`my-model:1.2.0`) and push to a registry. The image acts as an immutable snapshot; running it on any host yields the same environment.  

4. **Data versioning**  
   * Store raw and processed datasets in a version‑controlled store (e.g., DVC, LakeFS). Each training run records the data hash it consumed, enabling exact recreation of the input.  

5. **Pipeline orchestration**  
   * Encode the steps (data fetch → preprocessing → training → evaluation) in a declarative workflow tool such as Airflow or Kubeflow. The DAG definition, together with the container image tag, forms a complete reproducibility manifest.  

**Formulaic view**  
Reproducibility can be expressed as a deterministic function:  

`output = f(code, seed, env, data_hash)`  

where `f` is the training pipeline. If any argument changes, the output may diverge. The goal is to keep all four arguments constant across runs.

## Worked example  

Below is a minimal end‑to‑end script that demonstrates deterministic training of a scikit‑learn logistic regression on the Iris dataset, with environment locking via `requirements.txt` and a Docker snapshot.

```python
# train.py
import random, numpy as np, os
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

SEED = 123
random.seed(SEED)
np.random.seed(SEED)

iris = load_iris()
X, y = iris.data, iris.target

# Shuffle deterministically
perm = np.random.permutation(len(y))
X, y = X[perm], y[perm]

model = LogisticRegression(random_state=SEED, max_iter=200, solver='lbfgs')
model.fit(X, y)
pred = model.predict(X)
print("Accuracy:", accuracy_score(y, pred))
```

Create `requirements.txt`:

```
scikit-learn==1.3.2
numpy==1.26.2
```

Build and run:

```bash
docker build -t reproducible-iris:0.1 .
docker run --rm reproducible-iris:0.1
# Example output (deterministic with the pinned versions):
# Accuracy: 0.97
```

Running the same image on a different machine yields the identical accuracy because the seed, library versions, and code are frozen.

## When to use it and trade‑offs  

| Scenario                              | Recommended technique                              | Trade‑off |
|--------------------------------------|-----------------------------------------------------|-----------|
| Academic research replication         | Seed + requirements.txt + data hash                | Slight overhead in data versioning |
| Production model updates (CI/CD)     | Container snapshots + pipeline orchestration       | Larger build artifacts, slower iteration |
| Rapid prototyping                    | Seed only (no env lock)                             | Risk of nondeterministic bugs later |
| Multi‑GPU or distributed training    | Seed + deterministic ops (`torch.backends.cudnn.deterministic=True`) + exact CUDA image | May reduce throughput due to disabled optimisations |
| Regulatory compliance (e.g., finance) | Full stack: seed, env lock, container, data versioning, audit logs | Higher operational complexity and storage cost |

## Common mistakes  

| Mistake | Why it breaks reproducibility | Fix |
|---------|------------------------------|-----|
| Setting the seed after calling a function that already used randomness (e.g., `torch.nn.init` before seeding) | Early random state is already fixed, leading to hidden variability | Seed **before** any operation that draws random numbers |
| Ignoring nondeterministic GPU kernels (e.g., atomic operations) | Results differ across GPU models or driver versions | Use deterministic flags (`torch.backends.cudnn.deterministic=True`) and pin the CUDA/cuDNN versions in the Docker base image |
| Relying on `pip install -r requirements.txt` without exact version pins | Minor patch updates can change behaviour | Pin every package (`package==x.y.z`) or use a lock file (`pip freeze`) |
| Not versioning preprocessed data | Changes in feature engineering scripts produce different inputs | Store preprocessing artefacts in a data versioning system and reference their hash in the training run |
| Over‑looking OS‑level libraries (e.g., OpenBLAS) | Numerical libraries may use different threading or SIMD paths | Choose a base image that includes a known BLAS version, or compile from source with fixed flags |

## How interviewers test this  

*Typical question*: “Explain how you would make a machine‑learning experiment reproducible from development to production.”  

A strong answer covers:  

1. **Seeding** – list Python, NumPy, PyTorch/TensorFlow, and any library‑specific RNGs.  
2. **Environment locking** – mention `requirements.txt`/`environment.yml`, Docker base image tags, and why exact version pins matter.  
3. **Data versioning** – describe storing raw and processed data with hashes (e.g., DVC).  
4. **Container snapshots** – explain building a Docker image, tagging with semantic version, and pushing to a registry.  
5. **Pipeline orchestration** – tie the above into an Airflow/Kubeflow DAG that records the image tag and data hash for each run.  

*Follow‑up probes*:  

- “What changes when you move from a single‑GPU notebook to a multi‑node training job?” (expect discussion of deterministic GPU kernels and pinned CUDA versions)  
- “How would you verify that two runs are truly identical?” (suggest comparing model checkpoints byte‑for‑byte, metrics, and data hashes)  
- “What would you do if a third‑party library does not expose a seed?” (answer: isolate it in a separate process or container, or replace with a deterministic alternative)  

## Frequently asked questions  

### How does deterministic seeding interact with parallel data loading?  
Parallel loaders (e.g., `torch.utils.data.DataLoader` with `num_workers>0`) each spawn a worker process that inherits the main RNG state. To keep determinism, set the worker seed explicitly via `worker_init_fn` or use `torch.manual_seed` inside each worker.

### Can I achieve reproducibility without Docker?  
Yes, by using virtual environments and exact version pins, but you lose guarantees about OS‑level libraries and hardware drivers. Docker adds a lightweight, portable OS layer that eliminates most hidden differences.

### What if I need to use nondeterministic ops for performance?  
You can run two pipelines: one deterministic for validation and debugging, another optimized for speed in production. Record both configurations and document the expected variance.

### How do I handle randomness introduced by external services (e.g., cloud‑based data augmentation APIs)?  
Treat the service call as a data versioning step: store the returned artefacts and their hash. If the service is truly nondeterministic, capture the exact output used for training.

### Does reproducibility guarantee the same model performance on new data?  
No. Reproducibility ensures identical results on the same inputs and code. Model generalisation still depends on data distribution shifts, which are addressed by drift detection and monitoring ([Model Drift Detection Techniques](/library/concepts/model-drift-detection-techniques/)).
