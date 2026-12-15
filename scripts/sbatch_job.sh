#!/usr/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --partition=research
#SBATCH --account=zb7df-research-acct
#SBATCH --job-name=PACT-latentDCT
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --output=PACT-latentDCT-%j.txt

# Batch wrapper around the same scripts you run interactively.
#   sbatch scripts/sbatch_job.sh                         # runs scripts/train_test.sh
#   sbatch scripts/sbatch_job.sh scripts/train_test_aht.sh
#
# Slurm copies this file to a spool dir, so locate the repo via PACT_ROOT
# rather than $0.
set -e
PACT_ROOT="${PACT_ROOT:-/home/zb7df/dev/PACT}"
cd "$PACT_ROOT"

# `conda init` + `conda activate` fails in non-interactive batch shells;
# source conda's shell hook directly instead.
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate pact

bash "${1:-scripts/train_test.sh}"
