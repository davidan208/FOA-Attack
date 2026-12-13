#!/usr/bin/env bash
# Sweep with batched views and batched K-Means, 100 image pairs per run, 3 seeds: 18 configurations, 54 runs.
#   part 1  M = 1..7                      (lambda 0.5, crop scale 0.5-0.9)
#   part 2  M = 8, 9, 10; crop scale fixed at 0.5, 0.6, 0.7, 0.8, 0.9 (M = 5);
#           adaptive and uniform mixing (M = 5); M = 1 with the full image as base view
# Order: part 1 before part 2, and inside a part every configuration once before the next seed.
# Several runs share a card when their memory fits: the first call measures this on one card (bench_gpu.py,
# ~10 min) and writes gpu_profile.json; delete that file to measure again, PER_GPU=1 forces one run per card.
# Eight RTX 5090 at one run per card (estimate): part 1 after ~13 h, everything after ~35 h.
# Real speed: python timing.py --out ablation_sweep
#
#   SMOKE=1 GPUS=0,1,2,3,4,5,6,7 bash run_sweep.sh   # one image x two steps of every configuration first, then all
#   GPUS=0,1,2,3,4,5,6,7 bash run_sweep.sh           # make the adversarial images
#   STAGE=eval bash run_sweep.sh                     # victim descriptions, DeepSeek judge, tables (needs .env)
#
# Everything resumes: run the same command again after an interruption. Output: ablation_sweep/
set -euo pipefail
cd "$(dirname "$0")"

queue() {   # one seed of every name first, then the next seed
    for s in 0 1 2; do for n in "$@"; do printf '%s:%s,' "$n" "$s"; done; done
}
ONLY=$(queue fix05_M7_bv fix05_M6_bv fix05_bv fix05_M4_bv fix05_M3_bv fix05_M2_bv fix05_M1_bv)
ONLY+=$(queue fix05_M10_bv fix05_M9_bv fix05_M8_bv fix05_c05_bv fix05_c06_bv fix05_c07_bv fix05_c08_bv \
              fix05_c09_bv adaptive_bv uniform_bv fix05_M1_full_bv)
export ONLY=${ONLY%,}
export OUT=${OUT:-ablation_sweep} STAGE=${STAGE:-gen} GPUS=${GPUS:-0,1,2,3}
if [ "$STAGE" != eval ] && [ ! -f gpu_profile.json ] && [ -z "${PER_GPU:-}" ]; then
    [ -x .venv/bin/python ] || bash setup_vast.sh
    .venv/bin/python bench_gpu.py --gpu "${GPUS%%,*}"
fi
bash run_all.sh
