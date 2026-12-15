#!/bin/bash -e
# Train/test driver for SAR-PACT (-a PACT) and SAR-PACT+ (-a PACT_EGH).
# AHT lives in scripts/train_test_aht.sh.
#
# Uncomment the block you want. As committed, this runs only the
# SAR-PACT+ test_1024 evaluation on Sandia.
#
# Usage (from anywhere):  bash scripts/train_test.sh
cd "$(dirname "$0")/.."

# Lambdas are scaled by 75 to approximate scale difference
# between I/Q L1-SSIM Loss and Amplitude SQNR Loss.
# Each pair is "<phase-1 lambda>,<phase-2 lambda>".

# # For NGA data
# lambdas=(
#     "0.0008,0.0625"
#     "0.0017,0.125"
#     "0.0033,0.25"
#     "0.005,0.375"
#     "0.0067,0.5"
#     "0.0083,0.6225"
#     "0.01,0.75"
# )

# For Sandia data
lambdas=(
    # "0.0008,0.0625"
    # "0.0016,0.125"
    # "0.0033,0.25"
    "0.0067,0.5"
    # "0.0175,1.3125"
    # "0.03,2.25"
)

# 8 Latent DCT Groups
for pair in "${lambdas[@]}"; do
    IFS=',' read -r lmbda1 lmbda2 <<< "$pair"

    ##################################################################
    ### SAR-PACT+ (-a PACT_EGH)
    ##################################################################

    # # Phase 1: Optimize for I/Q only (alpha=1.0)
    # echo "PHASE 1: Lambda=${lmbda1} | Groups=8"
    # torchrun --nproc_per_node=4 train.py \
    #     -a "PACT_EGH" \
    #     --lambda "${lmbda1}" \
    #     --alpha 1.0 \
    #     --gamma 1.0 \
    #     -g "8" \
    #     -e 250 \
    #     -bs 4 \
    #     --dataset "sandia" \
    #     --run-name "sar-pact/g8_egh_alpha1.0_bs16"

    # # Phase 2: I/Q + Amplitude balance (alpha=0.01)
    # echo "PHASE 2: Lambda=${lmbda2} | Groups=8"
    # torchrun --nproc_per_node=4 train.py \
    #     -a "PACT_EGH" \
    #     --lambda "${lmbda2}" \
    #     --alpha 0.01 \
    #     --gamma 1.0 \
    #     -g "8" \
    #     -e 1000 \
    #     -bs 4 \
    #     --reset-lr \
    #     -lr 1e-4 \
    #     --dataset "sandia" \
    #     --checkpoint "/scratch/zb7df/models/sar-pact/g8_egh_alpha1.0_bs16/sandia/lambda_${lmbda1}.pth.tar" \
    #     --run-name "sar-pact/g8_egh_alpha0.01_bs16"

    # # Test: Full
    # python test.py \
    #     -a "PACT_EGH" \
    #     --lambda "${lmbda2}" \
    #     -d "nga" \
    #     --split "full" \
    #     -g "8" \
    #     --run-name "sar-pact/g8_egh_alpha0.01_bs16"

    # Test: 1024x1024
    python test.py \
        -a "PACT_EGH" \
        --lambda "${lmbda2}" \
        -d "sandia" \
        --split "test_1024" \
        -g "8" \
        --run-name "sar-pact/g8_egh_alpha0.01"

    ##################################################################
    ### SAR-PACT (-a PACT)
    ##################################################################

    # # Test: 256x256 (n=1000)
    # python test.py \
    #     -a "PACT" \
    #     --lambda "${lmbda2}" \
    #     -d "sandia" \
    #     --split "test_256" \
    #     -g "8" \
    #     --run-name "sar-pact/g8_alpha0.01"

done
