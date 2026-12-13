#!/usr/bin/env bash
# Priority 1: number of extra views x mixing rule, on the 100 keyword pairs, 3 seeds.
#   M = 1..10  x  { lambda 0.5, adaptive, uniform over the M + 1 views }  = 29 configurations, 87 runs
#   (at M = 1 uniform equals lambda 0.5). Crop scale 0.5-0.9, T = 300, views and K-Means batched.
#
# Order (each phase finishes all three seeds of its configurations before the next starts):
#   1  lambda 0.5, seed 0, M = 1..10   ONE run per card -> clean seconds per image for every M   (~7 h)
#   2  lambda 0.5, seeds 1 and 2       -> the M curve with three seeds                           (~10-14 h)
#   3  adaptive, seeds 0, 1, 2
#   4  uniform,  seeds 0, 1, 2
# From phase 2 on several runs share a card when memory allows (measured once by bench_gpu.py).
# Hours are estimates for eight RTX 5090; everything: about 2 to 2.5 days.
#
#   GPUS=0,1,2,3,4,5,6,7 bash run_m_mix.sh                 # images, all phases
#   PHASES="1 2" GPUS=0,1,2,3,4,5,6,7 bash run_m_mix.sh    # only the lambda 0.5 curve
#   WANDB_PROJECT=sotattack-ablation GPUS=... bash run_m_mix.sh    # live progress (WANDB_API_KEY in .env)
#   python timing.py --out ablation_m_mix                  # seconds per image: read the fix05_*_s0 rows
#   STAGE=eval bash run_m_mix.sh                           # descriptions, judge, tables (needs .env)
#
# Everything resumes: run the same command again after an interruption. Output: ablation_m_mix/
set -euo pipefail
cd "$(dirname "$0")"

export OUT=${OUT:-ablation_m_mix} GPUS=${GPUS:-0,1,2,3}
STAGE=${STAGE:-gen}
PHASES=${PHASES:-1 2 3 4}

only() {    # only <mix> <seed>...: M = 10..1 of one mixing rule (long runs first), seed by seed
    local mix=$1 list="" name
    shift
    for s in "$@"; do
        for m in 10 9 8 7 6 5 4 3 2 1; do
            [ "$mix" = uniform ] && [ "$m" = 1 ] && continue
            if [ "$m" = 5 ]; then name=${mix}_bv; else name=${mix}_M${m}_bv; fi
            list+="$name:$s,"
        done
    done
    printf '%s' "${list%,}"
}

if [ "$STAGE" = eval ]; then
    ONLY="$(only fix05 0 1 2),$(only adaptive 0 1 2),$(only uniform 0 1 2)" STAGE=eval bash run_all.sh
    exit
fi
for phase in $PHASES; do
    if [ "$phase" != 1 ] && [ ! -f gpu_profile.json ] && [ -z "${PER_GPU:-}" ]; then
        .venv/bin/python bench_gpu.py --gpu "${GPUS%%,*}"
    fi
    case $phase in
        1) ONLY=$(only fix05 0) PER_GPU=1 STAGE=gen bash run_all.sh ;;
        2) ONLY=$(only fix05 1 2) STAGE=gen bash run_all.sh ;;
        3) ONLY=$(only adaptive 0 1 2) STAGE=gen bash run_all.sh ;;
        4) ONLY=$(only uniform 0 1 2) STAGE=gen bash run_all.sh ;;
    esac
done
