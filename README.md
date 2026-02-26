# ML-CLAPPS: Multilabel Class-Prioritized Probabilistic Sampler

Anonymous code release accompanying the paper:

- **ML-CLAPPS: A Probabilistic Framework for Imbalanced Multilabel Learning under Class Prioritization**

### Overview

Real-world datasets often exhibit severe class imbalance, degrading the performance of deep learning models, particularly on rare classes. While imbalance is well studied in binary and multiclass settings, it is substantially more challenging in multilabel problems due to complex label co-occurrence.

In clinical applications such as ECG classification, this challenge is coupled with a second critical challenge: the need to prioritize high-risk conditions, regardless of their prevalence, to mitigate the high cost of false negatives.

This repository implements **ML-CLAPPS**, Multilabel Class-Prioritized Probabilistic Sampler (ML-CLAPPS), a learnable sampler that optimizes a distribution over training instances to control the model’s exposure to different classes. This approach addresses multilabel imbalance while enabling prioritization of significant conditions via a user-defined importance vector.

### Repository layout

- **`mains/main_notebool.ipynb`**: main entrypoint used for experiments (dataset, model, sampler selection, training).
- **`datasets_module/`**: datasets and label utilities.
  - **`datasets_module/samplers/multilabel_samplers.py`**: ML-CLAPPS and multilabel baseline samplers.
- **`trainers/generic_trainer.py`**: training loop and evaluation.
- **`models/`**: model wrappers (ResNet, timm backbones).
- **`utilities/`**: metrics, plots, config utilities, logging.

### Environment setup

This project is pure Python. We recommend **`uv`** for fast, reproducible installs.

#### Option A: `uv` (recommended)

```bash
python -m venv .venv
source .venv/bin/activate

pip install -U uv
uv pip install -r requirements.txt
```

#### Option B: pip

```bash
python -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

Notes:

- **PyTorch**: if you want CUDA, install the correct `torch`/`torchvision` wheels for your system per the official PyTorch instructions, then install the remaining dependencies.

### Running the main notebook

- In `mains/main_notebool.ipynb`, choose a sampler in the "Multilabel Stratification and Samplers" cell.
- Run the notebook end-to-end to train and evaluate.

### Implemented samplers

All multilabel samplers live in `datasets_module/samplers/multilabel_samplers.py`.

#### Proposed in this work

- **ML-CLAPPS**: `InteriorPointMLCLAPPSSampler`
  - Formulates multilabel sampling as a continuous optimization problem, learning a probability distribution over training instances.
  - Solves a convex Quadratic Program (QP) to balance exposure-importance alignment (matching expected class exposure to a user-defined importance vector) with dataset utilization (regularizing the distribution towards uniform).
  - The QP is solved exactly and efficiently using an interior-point method via CVXPY and the CLARABEL solver.
  - This approach provides fine-grained control over class exposure, enabling explicit prioritization of clinically critical conditions while mitigating severe multilabel imbalance.

#### Literature / external baselines

- **UniformSampler (baseline)**: `UniformSampler`
  - uniform sampling over labeled instances (with replacement).
- **LP-ROS**: `LPROSSampler`
  - label-powerset oversampling (Charte et al., 2013).
- **LeastSampledClassSampler**: `LeastSampledClassSampler`
  - based on the PyTorch Multilabel Balanced Sampler implementation (Memari et al., 2021).
- **ClusterClip**: `ClusterUniformSampler`
  - adapts ClusterClip Sampling (Shao et al., 2024) to multilabel learning by clustering multi-hot label vectors (KMeans) and sampling approximately uniformly over clusters with a per-cluster cap.

### References (sampler baselines)

- **ClusterClip Sampling**: Shao et al., "Balanced Data Sampling for Language Model Training with Clustering", ACL Findings 2024. See: `https://aclanthology.org/2024.findings-acl.833/`
- **LP-ROS**: Charte et al., "A First Approach to Deal with Imbalance in Multi-label Datasets", HAIS 2013.
- **LeastSampledClassSampler implementation**: Memari et al., "PyTorch Multilabel Balanced Sampler", 2021. See: `https://github.com/issamemari/pytorch-multilabel-balanced-sampler`

### License

MIT License (anonymous authorship for double-blind review). See `LICENSE`.
