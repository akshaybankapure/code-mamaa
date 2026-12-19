---
title: Data Versioning for Training Pipelines
description: Learn how to version raw and processed data with DVC or LakeFS, keep training pipelines reproducible, and manage experiment consistency.
track: mlops
updated: 2026-12-18
review: passed
---
## Intuition  

Think of source‑code version control: each commit captures the state of the codebase at a point in time. Data versioning does the same for datasets and preprocessing steps. When a model is trained, the exact inputs—raw files, cleaning scripts, feature‑engineering pipelines—are tied to a version identifier. If a colleague later reruns the experiment, the system can fetch the same data snapshot, guaranteeing identical results. This also supports branching: you can experiment with a new cleaning rule on a separate data branch without affecting the production dataset.  

## How it works  

1. **Repository layout** – A typical DVC/LakeFS project contains:  
   * `data/raw/` – immutable source files (e.g., CSVs, images).  
   * `data/processed/` – outputs of preprocessing scripts.  
   * `src/` – code that reads raw data, applies transforms, writes processed data.  
   * `.dvc` files – lightweight pointers that store checksums (e.g., MD5) of the actual files in a remote object store.  

2. **Adding a file** –  
   * Run `dvc add data/raw/train.csv`.  
   * DVC computes `hash = md5(train.csv)`.  
   * It creates `data/raw/train.csv.dvc` containing `md5: <hash>` and a relative path to the remote storage.  

3. **Committing** – The `.dvc` file is added to Git. The data itself lives in the remote (S3, GCS, Azure). The Git commit now references a precise data snapshot.  

4. **Pipeline definition** – DVC pipelines are declared in `dvc.yaml`:  

   ```yaml
   stages:
     preprocess:
       cmd: python src/preprocess.py data/raw/train.csv data/processed/train.parquet
       deps:
         - data/raw/train.csv
         - src/preprocess.py
       outs:
         - data/processed/train.parquet
   ```  

   * `deps` are version‑controlled inputs; `outs` are versioned outputs.  

5. **Reproducing** – `dvc repro` walks the DAG, pulls required data versions from the remote, runs the commands, and stores new outputs with their own checksums.  

6. **Branching and merging** – Because the data pointers live in Git, standard Git operations apply. Merging a branch that modifies a preprocessing script automatically creates a new data version for the downstream outputs.  

7. **Key formulas** –  
   * Checksum: `hash = md5(file_bytes)` (DVC’s default; can be changed via `dvc config core.checksum_algo sha256`).  
   * Data version identifier = `hash`.  
   * Pipeline reproducibility condition: for a stage *s*, if `hash(dep_i)` and `hash(script)` are unchanged **and** the execution environment is identical, then `hash(out_j)` is deterministic.  

## Worked example  

Assume a CSV with 1 M rows (≈ 50 MB) and a simple preprocessing step that drops rows with missing labels and writes a Parquet file.

```python
# src/preprocess.py
import pandas as pd
import sys

raw_path, proc_path = sys.argv[1], sys.argv[2]
df = pd.read_csv(raw_path)
df = df.dropna(subset=['label'])
df.to_parquet(proc_path, compression='snappy')
```

```bash
# Initialise DVC and remote (once)
git init
dvc init
dvc remote add -d myremote s3://my-bucket/dvc-store
dvc remote modify myremote access_key_id $AWS_ACCESS_KEY_ID
dvc remote modify myremote secret_access_key $AWS_SECRET_ACCESS_KEY

# Version the raw file
dvc add data/raw/train.csv
git add data/raw/train.csv.dvc .gitignore
git commit -m "Add raw training data v1"

# Define the pipeline
dvc stage add -n preprocess \
  -d data/raw/train.csv -d src/preprocess.py \
  -o data/processed/train.parquet \
  python src/preprocess.py data/raw/train.csv data/processed/train.parquet

git commit -am "Add preprocessing stage"

# Run the pipeline
dvc repro
git tag data-v1   # optional tag for the whole data state
```

Later, a teammate discovers a labeling error and creates a new branch:

```bash
git checkout -b fix-labels
# Fix the CSV (e.g., edit a few rows) and re‑add
dvc add data/raw/train.csv
git commit -am "Fix label errors, new raw data v2"
dvc repro   # regenerates processed data with a new hash
git tag data-v2
```

Now the experiment logs can store `data-v1` or `data-v2` alongside model version numbers, ensuring full reproducibility.  

## When to use it and trade‑offs  

| Situation | Recommended tool | Benefits | Drawbacks |
|-----------|------------------|----------|-----------|
| Small team, modest data (< 100 GB) | DVC with Git | Simple setup, integrates with existing CI/CD | Remote storage must be manually managed; Git history can bloat with many `.dvc` files |
| Large organization, multi‑regional data lakes | LakeFS on top of object store | Branch‑level isolation, atomic commits, fine‑grained access control | Requires separate service deployment; learning curve for LakeFS CLI |
| Need tight coupling with model registry | DVC + Model Versioning and Registry Management | Can store model artefacts and data version in same repo | Extra coordination between two registries |
| Real‑time feature pipelines | Feature Store Architecture and Best Practices | Feature store already handles versioned feature tables | May duplicate effort if feature store already provides lineage |

Use data versioning whenever you need reproducible experiments, audit trails for compliance, or the ability to roll back to a known good dataset. Avoid it for one‑off ad‑hoc analyses where the overhead outweighs the benefit.  

## Common mistakes  

* **Versioning the entire raw data lake** – Storing petabytes of immutable raw files in DVC leads to massive remote storage costs and slow pulls. Instead version only the logical slice used for a given experiment.  
* **Committing large binary files to Git** – Only the `.dvc` pointer files belong in Git; the data itself must stay in the remote. Accidentally adding a 10 GB CSV to Git will cripple the repo.  
* **Ignoring pipeline dependencies** – Forgetting to list a script or a config file as a `dep` means DVC will not re‑run the stage when that file changes, breaking reproducibility.  
* **Mixing mutable and immutable branches** – Overwriting a file on the `main` branch that is also referenced by an older tag creates divergent hashes and can cause confusion. Use a dedicated “raw‑data” branch that is never mutated.  
* **Neglecting storage lifecycle policies** – Remote objects accumulate indefinitely; without TTL or archival policies you’ll incur unnecessary storage fees.  

## How interviewers test this  

* **Typical question** – “Explain how you would ensure that two engineers can reproduce each other’s training runs when the data preprocessing code changes.”  
  * **Strong answer** – Mention storing raw data in an immutable object store, using DVC (or LakeFS) to track checksums, defining a DVC pipeline that lists both data files and preprocessing scripts as dependencies, and committing the `.dvc` files to Git. Highlight that the pipeline guarantees that any change to code or data produces a new data version, which can be referenced alongside the model version.  
* **Follow‑up** – “What would you do if the raw dataset is 5 TB and you cannot afford to copy it for every branch?”  
  * Expect discussion of LakeFS branch semantics (no data copy, only metadata changes) or using data “views” and selective versioning of subsets.  
* **Scenario** – “Your CI/CD pipeline fails because a downstream stage cannot find a processed file.”  
  * Look for answer about missing `dvc pull` in the CI step, ensuring the remote is configured, and that the pipeline’s `deps`/`outs` are correctly declared.  

## Frequently asked questions  

### How does data versioning differ from a feature store?  
A feature store focuses on serving ready‑to‑use feature tables at inference time, often with online/offline layers. Data versioning tracks the entire dataset lineage, including raw files and intermediate artefacts, regardless of whether they become features.  

### Can I use DVC with a cloud‑native CI/CD system?  
Yes. In a CI job you run `dvc pull` to fetch the exact data version, then `dvc repro` to rebuild the pipeline. This integrates with the [/library/concepts/ci-cd-pipelines-for-machine-learning-models/] page for full automation.  

### What remote storage backends are supported?  
DVC supports S3, GCS, Azure Blob, SSH, HDFS, and any S3‑compatible object store. LakeFS works on top of object stores such as S3, GCS, and Azure Blob, providing Git‑like versioning semantics.  

### How do I handle data that must be kept confidential?  
Store encrypted blobs in the remote and restrict access via IAM policies. DVC does not encrypt data itself, so encryption must be handled at the storage layer.  

### Is it possible to version only a subset of columns?  
Yes. You can create a derived dataset (e.g., `data/processed/selected.parquet`) that contains only the needed columns and version that file. The original raw file remains unchanged.  

### How does data versioning support model governance?  
Each model artefact can be linked to a specific data tag (e.g., `data-v2`). Auditors can trace model performance back to the exact raw and processed inputs, satisfying compliance requirements outlined in [/library/interview-questions/model-governance-and-auditing/].
