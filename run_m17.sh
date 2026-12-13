#!/usr/bin/env bash
# M = 1..7, lambda 0.5, flexible crop scale 0.5-0.9, views batched, 3 seeds: 21 runs of 100 images.
# One run per GPU at a time. On eight RTX 5090: all M once after ~7 h, all three seeds after ~13 h (four: ~24 h).
#
#   GPUS=0,1,2,3,4,5,6,7 bash run_m17.sh     # make the adversarial images (default GPUS=0,1,2,3)
#   STAGE=eval bash run_m17.sh       # then: victim descriptions, DeepSeek judge, tables (needs .env)
#
# Everything resumes: run the same command again after an interruption. Output: ablation_m17/
set -euo pipefail
cd "$(dirname "$0")"

# One seed of every M first (the whole curve), then the second, then the third; long runs first inside a round.
ONLY=$(for s in 0 1 2; do for m in M7_bv M6_bv bv M4_bv M3_bv M2_bv M1_bv; do printf 'fix05_%s:%s,' "$m" "$s"; done; done)
ONLY=${ONLY%,}
export ONLY
OUT=${OUT:-ablation_m17} STAGE=${STAGE:-gen} GPUS=${GPUS:-0,1,2,3} bash run_all.sh
