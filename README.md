# Federated Learning with Non-IID Data

This repository contains the implementation and experimental framework used to evaluate the behavior of multiple Federated Learning paradigms under structured non-IID data distributions.

The study compares:

- Centralized Machine Learning (CML)
- Centralized Federated Learning (CFL)
- Semi-Decentralized Federated Learning (SDFL)
- Decentralized Federated Learning (DFL)
- Hierarchical Federated Learning (HFL)

using:

- Multiple tabular datasets
- Two neural network architectures (MLP-Base and MLP-Deep)
- Three aggregation strategies (FedAvg, FedProx, and FedNova)
- Multiple random seeds
- Structured non-IID partitioning based on K-Means regions

The framework is designed to isolate the effects of communication topology, aggregation strategy, and data heterogeneity on federated learning performance.

## Software Configuration

The experiments were executed in a controlled environment using the following hardware and software configuration.

### Hardware

| Component | Specification |
|------------|--------------|
| CPU | AMD Ryzen 7 7445HS @ 3.20 GHz |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) |
| CUDA Version | 13.1 |

### Operating System

| Component | Version |
|------------|----------|
| OS | Windows 11 Pro |
| Version | 25H2 |
| Build | 26200.8457 |
| Architecture | x64 |

### Python Environment

The project was executed using a dedicated Conda environment:

```bash
conda create -n fl_env python=3.11.14
conda activate fl_env
```

### Main Software Dependencies

| Package | Version |
|----------|----------|
| Python | 3.11.14 |
| TensorFlow | 2.21.0 |
| NumPy | 2.4.2 |
| Pandas | 3.0.0 |
| Scikit-Learn | 1.8.0 |
| SciPy | 1.17.0 |
| Matplotlib | 3.10.8 |
| Seaborn | 0.13.2 |

### Reproducibility

All experiments were executed using fixed random seeds and identical preprocessing pipelines across all learning paradigms. The software environment was managed with Miniconda to ensure reproducibility of the reported results.

## Running the Complete Experiment

The complete experimental pipeline can be executed from the project's root directory through the main entry point located in the `src` folder.

```bash
python src/main.py
```

This script orchestrates the full benchmarking workflow, including:

- Dataset loading and preprocessing
- Non-IID client and region generation
- Centralized learning (CML)
- Centralized Federated Learning (CFL)
- Semi-Decentralized Federated Learning (SDFL)
- Decentralized Federated Learning (DFL)
- Hierarchical Federated Learning (HFL)
- Multi-seed experimental repetitions
- Result generation and storage

Before execution, ensure that the Conda environment is activated:

```bash
conda activate fl_env
```

Depending on the selected experimental configuration and hardware resources, the complete benchmark may require several hours to finish.
