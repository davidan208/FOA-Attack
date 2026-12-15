#!/usr/bin/env python3
"""Push the evaluated results of a sweep to the same Weights & Biases run that showed its progress.

    python wandb_results.py --out ablation_m_mix --project sotattack-ablation

Reads <out>/eval/per_run.csv (aggregate.py) and <out>/eval/timing.csv (timing.py). Logs:
  results_per_run   table: every run with its metrics and seconds per image
  results_mean      table: mean and std over seeds per configuration
  results/<metric>_<mix> against results/M: the curves used to choose M
"""
import argparse
import csv
import os
import statistics
from collections import defaultdict

from ablation_runs import HERE, describe_run, load_dotenv

METRICS = ["avg_kmr", "kmr_a", "kmr_b", "kmr_c", "asr03", "asr05", "asr07", "avgsim"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="ablation_m_mix")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT"))
    args = ap.parse_args()
    if not args.project:
        raise SystemExit("Give --project or set WANDB_PROJECT")
    out = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    with open(os.path.join(out, "eval", "per_run.csv")) as f:
        rows = list(csv.DictReader(f))
    seconds = {}
    timing = os.path.join(out, "eval", "timing.csv")
    if os.path.exists(timing):
        with open(timing) as f:
            for line in list(csv.reader(f))[1:]:
                seconds[line[0]] = float(line[2])

    import wandb
    load_dotenv(os.path.join(HERE, ".env"))
    name = os.path.basename(os.path.normpath(out))
    run = wandb.init(project=args.project, entity=os.environ.get("WANDB_ENTITY") or None, name=name, id=name,
                     resume="allow")
    run.define_metric("results/M")
    run.define_metric("results/*", step_metric="results/M")

    per_run = wandb.Table(columns=["run", "mix", "M", "seed", *METRICS, "sec_per_image"])
    groups = defaultdict(list)                       # (mix, M) -> rows
    for r in rows:
        run_id = f"{r['variant']}_s{r['seed']}"
        mix, m, seed = describe_run(run_id)
        values = [float(r[k]) for k in METRICS]
        per_run.add_data(run_id, mix, m, seed, *values, seconds.get(run_id))
        groups[(mix, m)].append(values)

    mean = wandb.Table(columns=["mix", "M", "seeds", *[c for k in METRICS for c in (k, k + "_std")]])
    by_m = defaultdict(dict)
    for (mix, m), runs in sorted(groups.items()):
        cells = []
        for i, k in enumerate(METRICS):
            xs = [v[i] for v in runs]
            cells += [statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0]
            by_m[m][f"results/{k}_{mix}"] = statistics.mean(xs)
        mean.add_data(mix, m, len(runs), *cells)
    for m in sorted(by_m):
        run.log({"results/M": m, **by_m[m]})
    try:
        run.log({"results_per_run": per_run, "results_mean": mean})
    except Exception as exc:                       # e.g. offline mode cannot store tables
        print(f"tables not uploaded: {type(exc).__name__}: {str(exc)[:120]}")
    run.finish()
    print(f"{len(rows)} runs, {len(groups)} configurations -> project {args.project}, run {name}")


if __name__ == "__main__":
    main()
