"""Filesystem locations used by training, testing, and benchmarking.

Cluster defaults are unchanged from the original hardcoded paths. Override any
root with an environment variable when running somewhere else:

    PACT_DATA_ROOT   datasets            (default /scratch/zb7df/data)
    PACT_MODEL_ROOT  checkpoints         (default /scratch/zb7df/models)
    PACT_LOG_ROOT    TensorBoard + logs  (default /scratch/zb7df/logs)
    PACT_ROOT        this repository     (default: the folder containing src/)
"""
import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("PACT_ROOT", Path(__file__).resolve().parents[1]))
DATA_ROOT = os.environ.get("PACT_DATA_ROOT", "/scratch/zb7df/data")
MODEL_ROOT = os.environ.get("PACT_MODEL_ROOT", "/scratch/zb7df/models")
LOG_ROOT = os.environ.get("PACT_LOG_ROOT", "/scratch/zb7df/logs")

# Paper artifacts tracked in the repo
RESULTS_DIR = REPO_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
RECON_DIR = RESULTS_DIR / "recon"


def data_dir(dataset, split, pol="HH"):
    """NGA keeps one folder per polarization; Sandia is single-pol."""
    if dataset == "nga":
        return os.path.join(DATA_ROOT, dataset, split, f"gt_{pol}")
    if dataset == "sandia":
        return os.path.join(DATA_ROOT, dataset, split)
    raise ValueError("Unknown dataset structure. Please check the data_path.")


def model_dir(run_name, dataset):
    return os.path.join(MODEL_ROOT, run_name, dataset)


def checkpoint_path(run_name, dataset, lmbda):
    return os.path.join(model_dir(run_name, dataset), f"lambda_{lmbda}.pth.tar")


def log_dir(run_name, dataset, lmbda):
    return os.path.join(LOG_ROOT, run_name, dataset, f"lambda_{lmbda}")
