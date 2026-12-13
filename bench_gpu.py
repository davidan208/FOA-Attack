#!/usr/bin/env python3
"""Measure, on one card, how much memory a run needs and how many runs should share a card.

    python bench_gpu.py                 # about 10 minutes on GPU 0; writes gpu_profile.json
    python bench_gpu.py --gpu 3 --max-runs 4

1. Memory: one run at M = 1 and one at M = 10 -> peak memory = base + per_view * (M + 2).
2. Throughput: 1, 2, 3 runs of the M = 5 configuration at once -> optimisation steps per second in total.
ablation_runs.py reads gpu_profile.json and packs the runs of a sweep onto the cards accordingly.
"""
import argparse
import json
import os
import shutil
import subprocess
import time

from ablation_runs import HERE, PROFILE, build_cmd, child_env


def smi(gpu, field):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True).stdout.strip()
    return float(out) / 1024 if out else None


def run_together(variant, copies, steps, gpu, device, root):
    """Start `copies` identical runs at once. Returns (seconds per step of each run, peak GB on the card)."""
    procs, progress = [], []
    for c in range(copies):
        work = os.path.join(root, f"{variant}_x{copies}_{c}")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        progress.append(os.path.join(work, "progress"))
        env = dict(child_env(None if device == "cpu" else gpu), ABL_PROGRESS=progress[-1])
        cmd = build_cmd(variant, 0, work, device, 1, [f"optim.steps={steps}"])
        procs.append(subprocess.Popen(cmd, cwd=HERE, env=env, stdout=open(os.path.join(work, "run.log"), "wb"),
                                      stderr=subprocess.STDOUT))
    seen = [[] for _ in procs]          # per run: (time, step) at every change of the progress file
    peak = 0.0
    while any(p.poll() is None for p in procs):
        for i, path in enumerate(progress):
            try:
                step = int(open(path).read().split("/")[0])
            except (OSError, ValueError):
                continue
            if not seen[i] or seen[i][-1][1] != step:
                seen[i].append((time.time(), step))
        if device != "cpu":
            peak = max(peak, smi(gpu, "memory.used") or 0.0)
        time.sleep(0.2)
    if any(p.returncode for p in procs):
        return None, peak                # e.g. out of memory: see run.log under bench_out/
    per_step = []
    for marks in seen:
        marks = marks[1:]                # the first steps include warm-up
        if len(marks) < 2:
            return None, peak
        per_step.append((marks[-1][0] - marks[0][0]) / (marks[-1][1] - marks[0][1]))
    return per_step, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-runs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=41)
    ap.add_argument("--device", default="cuda:0", help="cpu only to test this script")
    args = ap.parse_args()
    root = os.path.join(HERE, "bench_out")
    profile = {}

    if args.device != "cpu":
        total, idle = smi(args.gpu, "memory.total"), smi(args.gpu, "memory.used")
        if total is None:
            raise SystemExit("nvidia-smi does not answer for this card")
        if idle > 1.0:
            print(f"Warning: {idle:.1f} GB already in use on GPU {args.gpu}; stop other jobs for a clean measurement.")
        mem = {}
        for m, variant in ((1, "fix05_M1_bv"), (10, "fix05_M10_bv")):
            ok, peak = run_together(variant, 1, 11, args.gpu, args.device, root)
            if ok is None:
                raise SystemExit(f"{variant} failed alone on the card: see bench_out/{variant}_x1_0/run.log")
            mem[m] = peak - idle
            print(f"M = {m:>2}: peak {mem[m]:.1f} GB")
        per_view = (mem[10] - mem[1]) / 9
        profile.update(mem_per_view=round(per_view * 1.05, 2), mem_base=round(mem[1] - 3 * per_view + 0.5, 2),
                       gpu_mem=round(total - idle - 1.0, 1))
        print(f"memory of a run ~ {profile['mem_base']} + {profile['mem_per_view']} x (M + 2) GB; "
              f"usable per card {profile['gpu_mem']} GB")

    best, rate = 1, {}
    for k in range(1, args.max_runs + 1):
        per_step, peak = run_together("fix05_bv", k, args.steps, args.gpu, args.device, root)
        if per_step is None:
            print(f"{k} run(s) at once: failed (out of memory?), stopping here")
            break
        rate[k] = sum(1 / s for s in per_step)
        print(f"{k} run(s) at once (M = 5): {sum(per_step) / k:.3f} s/step each, {rate[k]:.2f} steps/s in total"
              + (f", peak {peak:.1f} GB" if peak else ""))
        if rate[k] > rate[best] * 1.05:
            best = k
    profile.update(per_gpu=best, steps_per_s={str(k): round(v, 3) for k, v in rate.items()})
    print(f"-> {best} run(s) per card, {rate[best] / rate[1]:.2f}x the throughput of one run per card")
    if args.device != "cpu":
        with open(PROFILE, "w") as f:
            json.dump(profile, f, indent=1)
        print(f"written: {PROFILE}")
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
