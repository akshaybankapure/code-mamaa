---
title: Data Version Control and Reproducibility
description: Learn interview‑ready concepts, tools, and best practices for dataset versioning, deterministic training, and reproducible ML results, with model answers...
track: ml-system-design
updated: 2026-12-26
review: flagged
---
Data‑version‑control and reproducibility questions appear for ML engineers, LLM engineers, and senior data scientists. Junior roles may be asked about basic tooling; senior candidates must discuss end‑to‑end pipelines, audit trails, and deterministic training at scale. Use this page to rehearse concise answers, anticipate follow‑ups, and spot weak responses.  

## What interviewers are looking for  

- Understanding of version‑control concepts applied to data (hashes, snapshots, lineage).  
- Familiarity with popular DVC‑style tools (DVC, LakeFS, Pachyderm, Quilt, MLflow tracking) and their trade‑offs.  
- Ability to guarantee deterministic training: seed handling, environment capture, containerisation, and hardware determinism.  
- Design of reproducible pipelines: immutable artefacts, CI/CD for ML, provenance metadata.  
- Practical debugging skills when results diverge across runs or environments.  

## Interview questions and answers  

### 1. What is data version control and why is it needed in ML projects?  
**Answer:** Data version control extends source‑code VCS ideas to datasets and model artefacts. It records a hash of every file, stores snapshots in a remote object store, and tracks lineage between code, data, and parameters. This enables reproducible experiments, roll‑backs to a known good dataset, and auditability for compliance. Without it, a model may be trained on a subtly changed CSV, breaking downstream validation and making debugging impossible.  
**Follow‑up:** How does DVC store large files without bloating the Git repository?  

### 2. Compare DVC and MLflow Tracking for managing dataset versions.  
**Answer:** DVC stores data files as external objects referenced by a small `.dvc` file committed to Git; it provides `dvc push/pull` to sync with S3, GCS, etc., and a built‑in pipeline DAG. MLflow Tracking focuses on logging parameters, metrics, and artefacts, but its data‑versioning is optional; artefacts are stored in a configured backend but lack native diff/checkout commands. DVC gives explicit data lineage and integrates with Git workflows, while MLflow excels at experiment UI and model registry. Choice depends on whether the team needs tight Git integration (DVC) or a centralised experiment server (MLflow).  
**Follow‑up:** Can you combine DVC and MLflow in a single workflow?  

### 3. How would you ensure deterministic training on a GPU cluster?  
**Answer:** Set the same random seed for Python (`numpy.random.seed`), PyTorch (`torch.manual_seed`), and any library that draws randomness (e.g., `random.seed`). Disable nondeterministic CuDNN algorithms with `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`. Capture the exact library versions in a `requirements.txt` or conda environment file, and run the job inside a Docker image built from that spec. Finally, log the container hash and GPU driver version. These steps make the forward and backward passes repeatable across runs.  
**Follow‑up:** What are the performance trade‑offs of forcing CuDNN determinism?  

### 4. Describe a workflow to reproduce a model that was trained three months ago on a different compute cluster.  
**Answer:** Retrieve the Git commit hash for the training code, the DVC tag or commit that points to the exact dataset snapshot, and the Docker image digest used at the time. Re‑create the environment by pulling the image, installing the same Python dependencies, and loading the dataset with `dvc checkout`. Use the stored random seed and any hyper‑parameter JSON logged in MLflow. Run the training script with `--resume` if a checkpoint artefact is available. Verify reproducibility by comparing the final checkpoint hash and logged metrics to the original run.  
**Follow‑up:** How would you handle a missing checkpoint artefact?  

### 5. What metadata should be stored alongside each dataset version to support reproducibility?  
**Answer:** At minimum store: (1) a content hash (e.g., SHA‑256) of the raw files, (2) source provenance (origin URL, extraction script version, timestamp), (3) preprocessing pipeline version (code hash or container image), (4) schema definition (column types, missing‑value handling), and (5) any data‑quality reports (statistics, outlier counts). Including these items in a DVC `meta.yaml` or MLflow tags enables auditors to trace exactly how the training data was produced.  
**Follow‑up:** How would you automate the generation of this metadata?  

### 6. A colleague reports that training the same code on the same dataset yields a 2 % higher validation loss. What debugging steps do you take?  
**Answer:** First verify the dataset hash matches the expected DVC version. Next, compare the environment: run `pip freeze` and `docker images` to ensure identical library versions and container IDs. Check the random seed and CuDNN settings; a missing `torch.backends.cudnn.deterministic` flag can introduce nondeterminism. Inspect data‑loading workers for nondeterministic ordering (`shuffle=True` with multiple workers). Finally, look at any external services (e.g., feature store) for version drift. Re‑run with a single data‑loader worker and deterministic flags to isolate the cause.  
**Follow‑up:** How would you modify the data loader to guarantee deterministic shuffling?  

### 7. Explain how a feature store can complement data version control in a production pipeline.  
**Answer:** A feature store centralises engineered features as immutable tables, versioned by a timestamp or hash. It decouples raw data versioning (handled by DVC) from feature generation, allowing downstream models to request a specific feature snapshot. This reduces recomputation, enforces consistency between training and serving, and provides lineage: each feature version records the raw data version and transformation code hash. Together, they form a two‑layer provenance system—raw data at the bottom, derived features on top—supporting reproducible inference.  
**Follow‑up:** What challenges arise when rolling back a feature version in an online serving system?  

### 8. Design a CI/CD pipeline that validates reproducibility for every pull request.  
**Answer:** The pipeline triggers on PR creation and performs: (1) `git checkout` of the PR branch, (2) `dvc pull` to fetch the dataset version referenced in the changed `.dvc` files, (3) build the Docker image defined in `Dockerfile` and compute its digest, (4) run the training script with a fixed seed and `--dry-run` flag that only trains for a few epochs, (5) compare the resulting checkpoint hash and logged metrics against a baseline stored in the CI cache. If any hash differs, the job fails, alerting the author to unintended data or code changes. The pipeline also publishes a reproducibility badge to the PR.  
**Follow‑up:** How would you scale this to large datasets without pulling the full data for every PR?  

### 9. What are the limitations of using simple file hashes for dataset versioning, and how can they be mitigated?  
**Answer:** File hashes detect content changes but not logical changes such as reordering rows, adding a column with default values, or modifying metadata that does not affect the hash (e.g., whitespace). They also cannot capture lineage when a dataset is derived from multiple sources. Mitigation strategies include: (1) storing a schema version alongside the hash, (2) using a manifest that records source identifiers and transformation scripts, and (3) employing tools like LakeFS that support branching and merge semantics for data, allowing explicit diffs and conflict resolution.  
**Follow‑up:** How does LakeFS handle concurrent writes to the same dataset?  

### 10. How would you version control a streaming dataset used for online learning?  
**Answer:** For streaming data, snapshotting the entire stream is impractical. Instead, version the ingestion pipeline (code hash, container image) and store immutable chunks (e.g., hourly Parquet files) in an object store with a manifest that records the chunk’s start timestamp and hash. Use a data lake that supports time‑travel queries (e.g., Delta Lake) so a model can be trained on a reproducible view of the stream up to a given timestamp. The manifest itself is versioned in Git or DVC, providing a reproducible “window” of the stream for any experiment.  
**Follow‑up:** What consistency guarantees does Delta Lake provide for concurrent readers?  

### 11. Discuss how you would audit a model that was trained on a dataset containing personally identifiable information (PII).  
**Answer:** First, retrieve the dataset version hash and the preprocessing script hash from DVC metadata. Verify that the preprocessing pipeline includes a PII‑scrubbing step (e.g., regex removal, tokenisation) and that the step’s code version matches the recorded hash. Log the exact library versions used for any third‑party anonymisation tools. Store a compliance artefact (e.g., a JSON report) in the MLflow run that records the number of records removed or masked. Finally, ensure the Docker image used for training is archived, providing a full reproducibility trail for regulators.  
**Follow‑up:** How would you automate the generation of the compliance report?  

### 12. A model trained on a version‑controlled dataset shows a sudden performance drop after a minor data update. How do you investigate?  
**Answer:** Identify the changed dataset version via `dvc diff` to list added, removed, or modified files. Compute summary statistics (mean, std, class distribution) for both old and new versions to spot distribution shifts. If the change is localized (e.g., a new source added), isolate its impact by training on a subset that excludes the new data. Use a feature importance tool to see which features are most affected. If the shift is undesirable, either revert the dataset version or augment the model with robustness techniques such as domain adaptation.  
**Follow‑up:** What metric would you use to quantify the distribution shift?  

### 13. Explain how container image digests contribute to reproducibility and how you would store them.  
**Answer:** A container image digest (e.g., `sha256:...`) uniquely identifies the exact filesystem layers, ensuring that the same runtime environment can be re‑created. By logging the digest in experiment metadata (MLflow tags or DVC `metrics.yaml`), you guarantee that future runs can pull the identical image. Store the digest alongside the code commit in a `docker_manifest.json` file versioned in Git, and optionally push the image to a private registry with immutable tags. This eliminates “works on my machine” discrepancies caused by silent library upgrades.  
**Follow‑up:** How would you enforce immutable tags in a CI pipeline?  

### 14. How do you handle nondeterminism introduced by parallel data loading in PyTorch?  
**Answer:** Set `worker_init_fn` to a function that seeds each worker based on the global seed plus the worker ID, e.g., `np.random.seed(seed + worker_id)`. Disable `torch.backends.cudnn.benchmark` to prevent algorithm selection based on input size. Use `torch.utils.data.RandomSampler` with a fixed seed to guarantee the same ordering across runs. If absolute determinism is required, set `num_workers=0`, though this reduces throughput. Document these choices in the training script and version the script with Git.  
**Follow‑up:** What impact does `num_workers=0` have on training time for large image datasets?  

### 15. Propose a strategy to keep model artefacts reproducible when using large‑scale hyperparameter tuning frameworks (e.g., Ray Tune).  
**Answer:** For each trial, generate a unique experiment ID and create a dedicated DVC branch or sub‑directory that records the exact dataset version, code commit, and Docker image digest. Store the hyper‑parameter configuration as a JSON file and log it to MLflow. Use Ray Tune’s `sync_config` to copy the trial’s output artefacts (model checkpoints, logs) to a remote object store, then run `dvc add` on the checkpoint directory and commit the resulting `.dvc` file. This way, any trial can be re‑run by checking out its branch and reproducing the exact environment.  
**Follow‑up:** How would you prune old trial artefacts to control storage costs?  

## Red flags in answers  

- Claiming “setting a random seed is enough” without mentioning CuDNN determinism, container images, or library versions.  
- Ignoring data‑lineage metadata; saying “just keep the CSV files” shows lack of provenance awareness.  
- Suggesting to version only raw data but not preprocessing code, which breaks reproducibility when feature engineering changes.  
- Over‑reliance on manual file copies instead of automated DVC or LakeFS commands, indicating poor scalability.  
- Dismissing the need for immutable container tags, which leads to hidden environment drift.  
- Providing vague debugging steps (e.g., “check the logs”) without concrete reproducibility checks such as hash comparisons or `dvc diff`.  
- Claiming that deterministic training has no performance impact, ignoring the trade‑off of disabling CuDNN optimisations.
