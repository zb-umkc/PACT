# SAR-PACT: learned compression for complex SAR imagery

Code, results, and figures for SAR-PACT and SAR-PACT+, learned image codecs for complex-valued (I/Q) synthetic aperture radar data. Each model is trained with a rate-distortion loss on I/Q and amplitude, and evaluated on amplitude PSNR/SQNR and phase error.

| `-a` flag  | Paper name  | File                                                 |
|------------|-------------|------------------------------------------------------|
| `AHT`      | AHT baseline| [src/models/AHT.py](src/models/AHT.py)               |
| `PACT`     | SAR-PACT    | [src/models/PACT.py](src/models/PACT.py)             |
| `PACT_EGH` | SAR-PACT+   | [src/models/PACT_EGH.py](src/models/PACT_EGH.py)     |

Only HH polarization is used so far. A project that adds VV, HV, or VH (cross-pol) should add a new model file and use `--pol`, without changing these three.

A poster summary is in [docs/UMKC RaT 2026 - PACT.pdf](docs/UMKC%20RaT%202026%20-%20PACT.pdf).

## Repository layout

```
train.py, test.py        entry points (commands below)
src/models/              the three paper models + factory.py (-a name -> constructor)
src/data.py              dataset loading and normalization
src/losses.py            RateDistortionLoss
src/metrics.py           PSNR / SQNR / MS-SSIM / phase MAE / NRCS metrics
src/paths.py             data, checkpoint, and log locations (env-overridable)
src/bench/               JPEG2000 / HEVC / VVC / AV1 benchmark harness
scripts/                 shell drivers: train/test, timing, benchmarks, sbatch, downloads
results/metrics/         every metrics CSV (test.py and src.bench append here)
results/plots/           paper figures
results/recon/           saved reconstructions used by the residual figures
analysis/                notebooks + shared helpers (io.py, rd.py, plots.py)
docs/                    poster and example image
```

## Setup

```bash
conda env create -f environment.yml    # Python 3.8, torch 2.4 (requirements.txt is an older export)
conda activate pact
```

The entropy coder ships as prebuilt Linux x86-64 extensions (`src/entropy_models/*.so`, for Python 3.8 and 3.10). On any other platform, rebuild them:

```bash
cd src/entropy_models/entropy_coders/unbounded_rans && bash setup.sh
# then copy build/lib.*/_CXX*.so and unbounded_ans*.so into src/entropy_models/
```

### Data and pretrained models

Data comes from Hugging Face:

```bash
hf auth login --token <token>          # once
bash scripts/hf_download.sh            # NGA + Sandia datasets and sar-pact checkpoints
```

Or download them one at a time:

```bash
hf download --repo-type dataset umkc-mcc/nga    --local-dir /scratch/zb7df/data/nga
hf download --repo-type dataset umkc-mcc/sandia --local-dir /scratch/zb7df/data/sandia
hf download zb-umkc/sar-pact --local-dir /scratch/zb7df/models/sar-pact
```

| Dataset | Train | Validation | Test patches | Full-res test |
|---|---|---|---|---|
| NGA (`.../nga/{split}/gt_HH/`) | 9,000 × 256² | 1,000 × 256² | 1,000 × 256², 2 × 1024² | 1 × 3904×6656 |
| Sandia (`.../sandia/{split}/`) | 17,000 × 256² | 1,000 × 256² | 1 × 1024² | 1 × 1664×2560 |

Splits are `train`, `validation`, `test_256`, `test_1024`, `full`. Each `.npy` is `H × W × 2` (I, Q). Values are normalized from ±5000 (NGA) or ±500 (Sandia) to [0, 1].

### Running somewhere other than the UMKC cluster

All paths default to the original cluster locations. Override them with:

| Variable | Default | Holds |
|---|---|---|
| `PACT_DATA_ROOT`  | `/scratch/zb7df/data`   | `nga/`, `sandia/` |
| `PACT_MODEL_ROOT` | `/scratch/zb7df/models` | `{run-name}/{dataset}/lambda_{λ}.pth.tar` |
| `PACT_LOG_ROOT`   | `/scratch/zb7df/logs`   | TensorBoard and latent-statistics logs |
| `PACT_ROOT`       | this repo               | used by `scripts/sbatch_job.sh` |

## Commands

Run these from the repo root. The scripts under `scripts/` `cd` there themselves.

**Check a configuration (prints tensor shapes, no checkpoint written):**
```bash
python train.py --size-check -a PACT_EGH -d sandia --lambda 0.5 -g 8 --run-name sar-pact/size_check
```

**Train** (two stages: I/Q only, then I/Q + amplitude). Uncomment the blocks you want in [scripts/train_test.sh](scripts/train_test.sh), then:
```bash
bash scripts/train_test.sh             # SAR-PACT / SAR-PACT+
bash scripts/train_test_aht.sh         # AHT baseline
```
A single run looks like this:
```bash
torchrun --nproc_per_node=4 train.py -a PACT_EGH -d sandia --lambda 0.0067 --alpha 1.0 --gamma 1.0 \
    -g 8 -e 250 -bs 4 --run-name sar-pact/g8_egh_alpha1.0_bs16
```
Useful flags:
- `--checkpoint` loads a checkpoint (model weights).
- `--reset-lr` resets the learning rate to `-lr`.
- `--resume-optimizer` / `--resume-scheduler` continue the optimizer and scheduler state.
- `--latent-dct` / `--latent-dct-grps` only work with `PACT_EGH`.

**TensorBoard:**
```bash
tensorboard --logdir /scratch/zb7df/logs/sar-pact
```

**Test.** Each run appends one row to a CSV that depends on the split: `results/metrics/results_{256,1024,full}.csv`, or `results.csv` for any other split.
```bash
python test.py -a PACT_EGH -d sandia --split test_1024 -g 8 --lambda 0.5 --run-name sar-pact/g8_egh_alpha0.01
```

**Inference timing.** Appends to `results/metrics/timing_inference.csv`:
```bash
bash scripts/timing_inference.sh
# or: python test.py ... --timing-only
```

**Traditional-codec benchmarks.** The external codec builds (VTM, HM, aom) are passed as arguments in the script and are not part of this repo. Results append to `results/metrics/results_bench.csv`:
```bash
source scripts/benchmark_setup.sh
bash scripts/benchmark.sh test_1024    # or full, test_256, validation
```

**Upload models:**
```bash
hf upload zb-umkc/sar-pact /scratch/zb7df/models/sar-pact .
hf upload zb-umkc/aht /scratch/zb7df/models/aht/benchmarking ./benchmarking
```

## On the cluster

The main workflow is interactive: an Open OnDemand session with a VS Code terminal.

```bash
conda activate pact
source scripts/ssh.sh                  # GitHub SSH agent; `source`, not `bash`, so it persists
bash scripts/train_test.sh
```

To run the same thing as a batch job (1 GPU, 8 CPUs, `research` partition):

```bash
sbatch scripts/sbatch_job.sh                           # runs scripts/train_test.sh
sbatch scripts/sbatch_job.sh scripts/train_test_aht.sh # or any other script
```

The job script `cd`s to `$PACT_ROOT` (default `/home/zb7df/dev/PACT`). It activates conda through `etc/profile.d/conda.sh` and finds conda from `conda info --base`. If conda isn't on `PATH` in the batch shell, set `CONDA_BASE`. Logs go to `PACT-latentDCT-<jobid>.txt` in the directory you submitted from.

## Results and analysis

| Notebook | Contents |
|---|---|
| [analysis/rd_curves.ipynb](analysis/rd_curves.ipynb) | Paper RD curves and BD-rate tables (G=8 benchmarks) → `results/plots/rd_*.png` |
| [analysis/latent.ipynb](analysis/latent.ipynb) | Latent-DCT ablation, latent statistics, `g_a` channel energy |
| [analysis/figures.ipynb](analysis/figures.ipynb) | Dataset examples, residuals (`results/recon/`), DCT energy, histogram matching |
| [analysis/archive.ipynb](analysis/archive.ipynb) | Earlier ablations and one-off data-management cells |

The notebooks run from either `analysis/` or the repo root. Shared code lives in [analysis/io.py](analysis/io.py) (CSV loading and the `bpp > 0.1` filter), [analysis/rd.py](analysis/rd.py) (RD series and BD-rate), and [analysis/plots.py](analysis/plots.py) (RD figure styling).

The December 2026 cleanup moved these files:

| Before | After |
|---|---|
| `results_{256,1024,full,bench}.csv`, `timing_inference.csv` | `results/metrics/` |
| `old_results.csv`, `old_results_highres.csv` | `results/metrics/archive/` |
| `plots/`, `recon/` | `results/plots/`, `results/recon/` |
| `*.sh` | `scripts/` |
| `analysis.ipynb` | `analysis/*.ipynb` |

## Citation

Paper in preparation; citation to follow.
