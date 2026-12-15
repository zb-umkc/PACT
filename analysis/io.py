"""Shared loading for the analysis notebooks.

Notebooks live in analysis/ but read and write repo-level folders, so every
path here is anchored at the repo root rather than the notebook's cwd.
"""
import pandas as pd

from src.paths import METRICS_DIR, PLOTS_DIR, RECON_DIR, REPO_ROOT  # noqa: F401

SORT_COLUMNS = ["arch", "model", "lmbda"]
MIN_BPP = 0.1


def load_results(filename, sort=True, min_bpp=MIN_BPP):
    """Read a CSV from results/metrics/ and drop near-zero-rate rows (bpp <= 0.1)."""
    df = pd.read_csv(METRICS_DIR / filename, header=0)
    if sort:
        df = df.sort_values(SORT_COLUMNS)
    if min_bpp is not None:
        df = df[df["bpp"] > min_bpp]
    return df


def load_all_results():
    """The four paper result tables, filtered exactly as analysis.ipynb did."""
    return {
        "test_256": load_results("results_256.csv"),
        "test_1024": load_results("results_1024.csv"),
        "full": load_results("results_full.csv"),
        "bench": load_results("results_bench.csv", sort=False),
    }
