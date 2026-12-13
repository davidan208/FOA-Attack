#!/usr/bin/env bash
# M = 1..7, lambda 0.5, flexible crop scale 0.5-0.9, views batched, 3 seeds: 21 runs of 100 images.
# One run per GPU at a time, longest first; about 23 h on four RTX 5090.
#
#   bash run_m17.sh                  # make the adversarial images (GPUS=0,1,2,3)
#   STAGE=eval bash run_m17.sh       # then: victim descriptions, DeepSeek judge, tables (needs .env)
#
# Everything resumes: run the same command again after an interruption. Output: ablation_m17/
set -euo pipefail
cd "$(dirname "$0")"

S=0+1+2
ONLY=fix05_M7_bv:$S,fix05_M6_bv:$S,fix05_bv:$S,fix05_M4_bv:$S,fix05_M3_bv:$S,fix05_M2_bv:$S,fix05_M1_bv:$S \
OUT=${OUT:-ablation_m17} STAGE=${STAGE:-gen} GPUS=${GPUS:-0,1,2,3} bash run_all.sh
