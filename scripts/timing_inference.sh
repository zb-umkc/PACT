#!/bin/bash
# Encode/decode timing; appends to results/metrics/timing_inference.csv.
# Usage (from anywhere):  bash scripts/timing_inference.sh
cd "$(dirname "$0")/.."

# Lambdas
  # NGA: 0.013, 0.375
  # Sandia: 0.013, 0.5

# python test.py -a AHT -d sandia --split full \
#   --lambda 0.013 --run-name aht/benchmarking --timing-only

python test.py -a PACT -d sandia --split full -g 8 \
  --lambda 0.5 --run-name sar-pact/g8_alpha0.01 --timing-only

# python test.py -a PACT_EGH -d sandia --split full -g 8 \
#   --lambda 0.5 --run-name sar-pact/g8_egh_alpha0.01 --timing-only