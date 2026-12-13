#!/usr/bin/env bash
# Priority 1: number of extra views x mixing rule, on the 100 keyword pairs.
#   M = 1..10  x  { lambda 0.5, adaptive, uniform over the M + 1 views }  = 29 configurations
#   (at M = 1 uniform equals lambda 0.5). Crop scale 0.5-0.9, T = 300, views and K-Means batched.
#
# Round 1 (seed 0): ONE run per card, so seconds per image are clean -> the time of every M.
# Rounds 2, 3 (seeds 1, 2): several runs share a card when memory allows (measured once by bench_gpu.py).
# Eight RTX 5090 (estimate): round 1 ~20 h, rounds 2 + 3 another 30-40 h.
#
#   GPUS=0,1,2,3,4,5,6,7 bash run_m_mix.sh                 # images, all three rounds
#   ROUNDS=0 GPUS=0,1,2,3,4,5,6,7 bash run_m_mix.sh        # only round 1 (time + first curve)
#   WANDB_PROJECT=sotattack-ablation GPUS=... bash run_m_mix.sh    # live progress (WANDB_API_KEY in .env)
#   python timing.py --out ablation_m_mix                  # seconds per image; read the *_s0 rows
#   STAGE=eval bash run_m_mix.sh                           # descriptions, judge, tables (needs .env)
#
# Everything resumes: run the same command again after an interruption. Output: ablation_m_mix/
set -euo pipefail
cd "$(dirname "$0")"

export OUT=${OUT:-ablation_m_mix} GPUS=${GPUS:-0,1,2,3}
STAGE=${STAGE:-gen}
ROUNDS=${ROUNDS:-0 1 2}

names() {   # long runs first; the three mixes of one M next to each other
    for m in 10 9 8 7 6 5 4 3 2 1; do
        [ "$m" = 5 ] && printf 'fix05_bv adaptive_bv uniform_bv ' && continue
        printf 'fix05_M%s_bv adaptive_M%s_bv ' "$m" "$m"
        [ "$m" = 1 ] || printf 'uniform_M%s_bv ' "$m"
    done
}
only() {    # only <seed>...: every configuration once per seed, seed by seed
    local list=""
    for s in "$@"; do for n in $(names); do list+="$n:$s,"; done; done
    printf '%s' "${list%,}"
}

if [ "$STAGE" = eval ]; then
    ONLY=$(only $ROUNDS) STAGE=eval bash run_all.sh
    exit
fi
for s in $ROUNDS; do
    if [ "$s" = 0 ]; then
        ONLY=$(only 0) PER_GPU=1 STAGE=gen bash run_all.sh
    else
        if [ ! -f gpu_profile.json ] && [ -z "${PER_GPU:-}" ]; then
            .venv/bin/python bench_gpu.py --gpu "${GPUS%%,*}"
        fi
        ONLY=$(only "$s") STAGE=gen bash run_all.sh
    fi
done
