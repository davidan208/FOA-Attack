#!/usr/bin/env python3
"""Generate the adversarial images of the ablation study: every variant x seed, 100 pairs.

    python ablation_runs.py                 # all 14 variants x seeds 0,1,2 on GPU 0
    python ablation_runs.py --gpus 0,1,2,3  # four GPUs: each takes the next run when it is free
    python ablation_runs.py --only goc,foa_T300 --seeds 0
    python ablation_runs.py --only foa_T1050:2,fix05_M3:0+1   # a variant with its own seeds
    python ablation_runs.py --list          # show the queue and exit

The screen shows progress bars only: runs done, and for each GPU its run, the images done and the step of
the current image. Everything the attack scripts print goes to <out>/work/<run>/run.log.

Output, one flat folder per finished run:
    <out>/images/<variant>_s<seed>/<index>.png

Re-running the same command skips finished runs and resumes the interrupted one.
Next step: python evaluate.py
"""

import argparse
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))

SOT = "SOTAttack.py"
FOA = "generate_adversarial_samples_foa_attack.py"

# name -> (script, extra Hydra overrides, description). Order = priority.
VARIANTS = {
    # Group 1: adaptive lambda (b) and encoder re-weighting (c), M = 5
    "goc":           (SOT, [], "SOTAttack: adaptive lambda, adaptive w"),
    "fixlam05":      (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5"], "lambda = 0.5"),
    "fixlam03":      (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.3"], "lambda = 0.3"),
    "multionly":     (SOT, ["optim.mix=multi_only"], "lambda = 0 (extra views only)"),
    "uniw":          (SOT, ["optim.enc_weight=uniform"], "adaptive lambda, uniform w"),
    "fixlam05_uniw": (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.enc_weight=uniform"],
                      "lambda = 0.5, uniform w"),
    # Group 2: FOA-Attack at equal steps (T = 300) and equal compute (T = 1050)
    "foa_T300":      (FOA, [], "FOA-Attack, T = 300"),
    "foa_T1050":     (FOA, ["optim.steps=1050"], "FOA-Attack, T = 1050"),
    # Group 3: number of extra views (M = 5 is 'goc')
    "M1":            (SOT, ["optim.num_crops=1"], "SOTAttack, M = 1"),
    "M3":            (SOT, ["optim.num_crops=3"], "SOTAttack, M = 3"),
    "M7":            (SOT, ["optim.num_crops=7"], "SOTAttack, M = 7"),
    # Group 4: number of extra views with lambda fixed at 0.5 (M = 5 is 'fixlam05'); here the extra views
    # carry real weight, unlike under adaptive lambda where 1 - lambda is ~0.015.
    "fix05_M1":      (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=1"], "lambda = 0.5, M = 1"),
    "fix05_M3":      (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=3"], "lambda = 0.5, M = 3"),
    "fix05_M7":      (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=7"], "lambda = 0.5, M = 7"),
}
# Not in the default queue; run with --only.
EXTRA_VARIANTS = {
    "baseonly":      (SOT, ["optim.mix=base_only"], "lambda = 1 inside SOTAttack"),
    # Same total compute as FOA-Attack T = 1050 and as M = 5, T = 300 (6300 encoder-view passes per image),
    # spent on more steps instead of more views: 3 * (M + 2) * T = 6300.
    "fix05_M1_T700": (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=1", "optim.steps=700"],
                      "lambda = 0.5, M = 1, T = 700"),
    "fix05_M3_T420": (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=3", "optim.steps=420"],
                      "lambda = 0.5, M = 3, T = 420"),
    # M = 7 has no integer T with exactly 6300 passes: 27 * 233 = 6291 (0.14% fewer).
    "fix05_M7_T233": (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=7", "optim.steps=233"],
                      "lambda = 0.5, M = 7, T = 233"),
    # 'fixlam05' with the views of a step batched through the encoders: same method, measures wall-clock time.
    "fix05_bv":      (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.batch_views=true"],
                      "lambda = 0.5, views batched"),
    # M = 7 at T = 300 for the M sweep at lambda 0.5, run with batched views to fit the time left.
    "fix05_M7_bv":   (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", "optim.num_crops=7", "optim.batch_views=true"],
                      "lambda = 0.5, M = 7, views batched"),
}
# M sweep with batched views: lambda 0.5, flexible crop scale, T = 300 (M = 5 is 'fix05_bv', M = 7 'fix05_M7_bv').
for _m in (1, 2, 3, 4, 6):
    EXTRA_VARIANTS[f"fix05_M{_m}_bv"] = (SOT, ["optim.mix=fixed", "optim.fixed_lambda=0.5", f"optim.num_crops={_m}",
                                              "optim.batch_views=true"], f"lambda = 0.5, M = {_m}, views batched")
# Rest of the sweep, all batched: more views, fixed crop scales, the other two mixes, a full-image base view.
_BV = ["optim.batch_views=true"]
_HALF = ["optim.mix=fixed", "optim.fixed_lambda=0.5", *_BV]
for _m in (8, 9, 10):
    EXTRA_VARIANTS[f"fix05_M{_m}_bv"] = (SOT, [*_HALF, f"optim.num_crops={_m}"], f"lambda = 0.5, M = {_m}, views batched")
for _c in (5, 6, 7, 8, 9):   # source and target crops both take this fraction of the image area
    EXTRA_VARIANTS[f"fix05_c0{_c}_bv"] = (SOT, [*_HALF, f"model.crop_scale=[0.{_c},0.{_c}]"],
                                         f"lambda = 0.5, M = 5, crop scale fixed at 0.{_c}")
EXTRA_VARIANTS["adaptive_bv"] = (SOT, ["optim.mix=adaptive", *_BV], "adaptive lambda, M = 5, views batched")
EXTRA_VARIANTS["uniform_bv"] = (SOT, ["optim.mix=uniform", *_BV], "all M + 1 views weigh the same, M = 5, views batched")
EXTRA_VARIANTS["fix05_M1_full_bv"] = (SOT, [*_HALF, "optim.num_crops=1", "optim.full_base=true"],
                                     "lambda = 0.5, M = 1, base view = full image")
# M x mixing grid (crop scale 0.5-0.9): M = 5 is 'adaptive_bv' / 'uniform_bv' / 'fix05_bv'.
# At M = 1 uniform and lambda 0.5 are the same thing (each of the two views weighs 1/2), so only one is kept.
for _m in (1, 2, 3, 4, 6, 7, 8, 9, 10):
    EXTRA_VARIANTS[f"adaptive_M{_m}_bv"] = (SOT, ["optim.mix=adaptive", f"optim.num_crops={_m}", *_BV],
                                           f"adaptive lambda, M = {_m}, views batched")
    if _m > 1:
        EXTRA_VARIANTS[f"uniform_M{_m}_bv"] = (SOT, ["optim.mix=uniform", f"optim.num_crops={_m}", *_BV],
                                              f"all M + 1 views weigh the same, M = {_m}, views batched")
# Every batched-views variant also runs the K-Means of a step in one batch (same result, less waiting).
for _name, (_script, _over, _desc) in list(EXTRA_VARIANTS.items()):
    if _name.endswith("_bv"):
        EXTRA_VARIANTS[_name] = (_script, [*_over, "optim.batch_kmeans=true"], _desc)
ALL_VARIANTS = {**VARIANTS, **EXTRA_VARIANTS}

COMMON = [
    "--config-name=ensemble_3models",
    "attack=fgsm",
    "data.cle_data_path=resources/images/bigscale_100",
    "data.tgt_data_path=resources/images/target_images_100",
    "data.batch_size=1",
    "optim.alpha=1.0",
    "optim.epsilon=16",
    "optim.steps=300",
    "optim.num_crops=5",
]


def run_name(variant, seed):
    return f"{variant}_s{seed}"


def count_pngs(folder):
    return len(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True))


def build_cmd(variant, seed, work_dir, device, num, extra=()):
    script, overrides, _ = ALL_VARIANTS[variant]
    return [
        sys.executable, script, *COMMON, *overrides,
        f"seed={seed}", f"data.num_samples={num}", f"model.device={device}",
        f"data.output={work_dir}", f"hydra.run.dir={os.path.join(work_dir, 'hydra')}",
        *extra,
    ]


def child_env(gpu):
    env = dict(os.environ)
    env["TQDM_DISABLE"] = "1"       # per-step and k-means bars would flood the log
    env["WANDB_MODE"] = "disabled"
    env["PYTHONUNBUFFERED"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


STOP = threading.Event()
FINISHED = threading.Event()   # the queue has ended (done, failed or interrupted)


def run_attack(cmd, work_dir, env, bar=None):
    """Run one attack subprocess, logging to work_dir/run.log. Returns the exit code."""
    os.makedirs(work_dir, exist_ok=True)
    img_dir = os.path.join(work_dir, "img")
    progress = os.path.join(work_dir, "progress")
    env = dict(env, ABL_PROGRESS=progress)
    if os.path.exists(progress):
        os.remove(progress)  # left over from an interrupted run

    def show():
        if bar is None:
            return
        bar.n = min(count_pngs(img_dir), bar.total)
        try:
            with open(progress) as f:
                step = f.read().strip()
        except OSError:
            step = ""
        if step:
            bar.set_postfix_str(f"step {step}", refresh=False)
        bar.refresh()

    with open(os.path.join(work_dir, "run.log"), "ab") as log:
        log.write(f"\n===== {time.strftime('%F %T')} | {' '.join(cmd)}\n".encode())
        log.flush()
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if STOP.wait(2):
                proc.terminate()
                proc.wait()
                break
            show()
    show()
    return proc.returncode


PROFILE = os.path.join(HERE, "gpu_profile.json")   # written by bench_gpu.py on the machine that runs the sweep


def load_profile():
    """Memory model of one run (GB) and how many runs share a card. Without a measured profile: one run per card."""
    profile = {"per_gpu": 1, "gpu_mem": 30.0, "mem_base": 7.0, "mem_per_view": 1.1}
    if os.path.exists(PROFILE):
        with open(PROFILE) as f:
            profile.update(json.load(f))
    return profile


def job_mem(variant, profile):
    """Estimated peak GPU memory of a run: models + one share per view in a step (target + base + M)."""
    script, overrides, _ = ALL_VARIANTS[variant]
    views = 2
    if script == SOT:
        m = [o.split("=")[1] for o in COMMON + overrides if o.startswith("optim.num_crops=")][-1]
        views = int(m) + 2
    return profile["mem_base"] + profile["mem_per_view"] * views


def load_dotenv(path):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            key, eq, value = line.strip().partition("=")
            if eq and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def median_gap(folder):
    """Seconds per image of a run: median time between two saved images."""
    times = sorted(os.path.getmtime(f) for f in glob.glob(os.path.join(folder, "**", "*.png"), recursive=True))
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    return gaps[len(gaps) // 2] if gaps else None


def describe_run(name):
    """'adaptive_M7_bv_s1' -> ('adaptive', 7, 1); mix is the part before _M, M defaults to 5."""
    variant, _, seed = name.rpartition("_s")
    overrides = COMMON + ALL_VARIANTS[variant][1] if variant in ALL_VARIANTS else []
    get = lambda key, default: next((o.split("=")[1] for o in reversed(overrides) if o.startswith(key + "=")), default)
    mix = get("optim.mix", "adaptive")
    if mix == "fixed":
        mix = "lambda" + get("optim.fixed_lambda", "0.5")
    return mix, int(get("optim.num_crops", 5)), int(seed)


def watch_wandb(project, out, names, num, per_gpu, every=60):
    """Progress of the whole queue on Weights & Biases, from the files on disk (the attacks are not touched).

    progress/*            runs done / running / waiting, images done, percent, hours left, images per hour
    images/<run>          images saved so far
    step/<run>            optimisation step of the image a running run is on
    sec_per_image/<run>   when a run is complete (comparable between runs only at one run per card)
    timing/sec_per_image  against timing/M, for complete seed-0 runs of the one-run-per-card phase
    status                table of every run: mix, M, seed, state, images, seconds per image
    """
    import wandb
    load_dotenv(os.path.join(HERE, ".env"))
    try:
        run = wandb.init(project=project, entity=os.environ.get("WANDB_ENTITY") or None, name=os.path.basename(out),
                         resume="allow", id=os.path.basename(out),
                         config={"images_per_run": num, "runs_per_gpu": per_gpu})
    except Exception as exc:        # a bad key or project must not stop the sweep
        tqdm.write(f"wandb: cannot start ({type(exc).__name__}: {str(exc)[:200]}). The sweep runs without wandb; "
                   "see README.md, section 3, to fix the key, WANDB_ENTITY or the project name.")
        return None
    run.define_metric("timing/M")
    run.define_metric("timing/*", step_metric="timing/M")
    start, first = time.time(), None

    def images(name):
        done = count_pngs(os.path.join(out, "images", name))
        return done if done >= num else count_pngs(os.path.join(out, "work", name, "img"))

    def step_of(name):
        path = os.path.join(out, "work", name, "progress")
        try:
            if time.time() - os.path.getmtime(path) < 600:
                return int(open(path).read().split("/")[0])
        except (OSError, ValueError):
            pass
        return None

    def loop():
        nonlocal first
        seconds, last, tick, tables = {}, False, 0, True
        while True:
            try:
                total = report(seconds, last, tick, tables)
            except Exception as exc:               # never let the dashboard stop or disturb the sweep
                tqdm.write(f"wandb: report failed ({type(exc).__name__}: {str(exc)[:120]}); will try again")
                total, tables = 0, False           # tables need the server; keep the plain numbers coming
            if last or total >= num * len(names):
                break
            last = FINISHED.wait(every)            # one more report after the queue has ended
            tick += 1
        try:
            run.finish()
        except Exception:
            pass

    def report(seconds, last, tick, tables):
        nonlocal first
        if True:
            counts = {name: min(images(name), num) for name in names}
            steps = {name: step_of(name) for name in names if counts[name] < num}
            running = [n for n, s in steps.items() if s is not None]
            total = sum(counts.values())
            first = total if first is None else first
            row = {f"images/{name}": c for name, c in counts.items()}
            row.update({f"step/{name}": steps[name] for name in running})
            done = sum(c >= num for c in counts.values())
            row.update({"progress/runs_done": done, "progress/runs_running": len(running),
                        "progress/runs_waiting": len(names) - done - len(running),
                        "progress/images_done": total, "progress/percent": 100 * total / (num * len(names))})
            elapsed = time.time() - start
            if total > first and elapsed > 0:
                row["progress/images_per_hour"] = (total - first) / elapsed * 3600
                row["progress/hours_left"] = (num * len(names) - total) * elapsed / (total - first) / 3600
            for name, c in counts.items():
                if c >= num and name not in seconds:
                    seconds[name] = median_gap(os.path.join(out, "images", name))
                    if seconds[name]:
                        row[f"sec_per_image/{name}"] = seconds[name]
                        mix, m, seed = describe_run(name)
                        if seed == 0 and per_gpu == 1:
                            run.log({"timing/M": m, "timing/sec_per_image": seconds[name],
                                     f"timing/sec_per_image_{mix}": seconds[name]})
            if tables and (tick % 10 == 0 or last or total >= num * len(names)):
                table = wandb.Table(columns=["run", "mix", "M", "seed", "state", "images", "sec_per_image"])
                for name in names:
                    state = "done" if counts[name] >= num else "running" if name in running else "waiting"
                    table.add_data(name, *describe_run(name), state, counts[name], seconds.get(name))
                row["status"] = table
            run.log(row)
            return total

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def run_pool(jobs, slots, device, main_bar, image_bars, per_gpu=1, profile=None):
    """Every card runs up to per_gpu jobs at once, as long as their estimated memory fits (job["mem"]).

    Jobs start in queue order. A job too big for the room left on a card waits for a card to empty: the
    first card that meets it stops taking new jobs until it has room, so big jobs are not starved.
    jobs: dicts with name, variant, seed, work, num, extra, final. Returns the failed jobs
    as (name, exit code, images produced, log path).
    """
    profile = profile or load_profile()
    pending = list(jobs)
    for job in pending:
        job.setdefault("mem", job_mem(job["variant"], profile))
    cards = list(dict.fromkeys(slots))
    used = {g: 0.0 for g in cards}
    running = {g: 0 for g in cards}
    reserved = {}                      # card -> the job it is emptying itself for
    failures, lock = [], threading.Condition()

    def fits(job, gpu):
        return running[gpu] == 0 or (running[gpu] < per_gpu and used[gpu] + job["mem"] <= profile["gpu_mem"])

    def take(gpu):
        """Next job for this card, or None when nothing is left for it. Call with the lock held."""
        while pending and not STOP.is_set():
            if gpu in reserved:
                job = reserved[gpu]
                if fits(job, gpu):
                    del reserved[gpu]
                    pending.remove(job)
                    return job
            else:
                held = list(reserved.values())
                for job in pending:
                    if job in held:
                        continue
                    if fits(job, gpu):
                        pending.remove(job)
                        return job
                    if job is pending[0] or all(j in held for j in pending[:pending.index(job)]):
                        reserved[gpu] = job      # the head of the queue does not fit: keep this card for it
                        break
            lock.wait(1)
        return None

    def worker(slot, gpu):
        env = child_env(gpu)
        tag = "cpu" if gpu is None else f"gpu{gpu}"
        bar = tqdm(total=1, unit="img", position=slot + 1, leave=False) if image_bars else None
        while not STOP.is_set():
            with lock:
                job = take(gpu)
                if job is None:
                    break
                used[gpu] += job["mem"]
                running[gpu] += 1
            if bar is not None:
                bar.reset(total=job["num"])
                bar.set_postfix_str("loading models", refresh=False)
                bar.set_description_str(f"{tag} {job['name']:<18}")
            cmd = build_cmd(job["variant"], job["seed"], job["work"], device, job["num"], job["extra"])
            code = run_attack(cmd, job["work"], env, bar)
            with lock:
                used[gpu] -= job["mem"]
                running[gpu] -= 1
                lock.notify_all()
            if STOP.is_set():
                break
            produced = count_pngs(os.path.join(job["work"], "img"))
            if code == 0 and produced == job["num"]:
                if job["final"]:
                    publish(job["work"], job["final"])
            else:
                with lock:
                    failures.append((job["name"], code, produced, os.path.join(job["work"], "run.log")))
                tqdm.write(f"FAILED {job['name']}: exit {code}, {produced}/{job['num']} images, "
                           f"log {os.path.join(job['work'], 'run.log')}")
            with lock:
                main_bar.update(1)
        if bar is not None:
            bar.close()

    threads = [threading.Thread(target=worker, args=(i, gpu), daemon=True)
               for i, gpu in enumerate(g for g in cards for _ in range(per_gpu))]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)  # keeps the main thread interruptible
    except KeyboardInterrupt:
        STOP.set()
        for t in threads:
            t.join()
        raise
    return failures


def publish(work_dir, final_dir):
    """Copy the run's PNGs to a flat folder; appear atomically so a partial copy never counts."""
    tmp = final_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for path in glob.glob(os.path.join(work_dir, "img", "**", "*.png"), recursive=True):
        shutil.copy2(path, os.path.join(tmp, os.path.basename(path)))
    shutil.rmtree(final_dir, ignore_errors=True)
    os.rename(tmp, final_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="ablation_out", help="output root")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--only", default=None,
                    help="comma-separated variants, each optionally with its own seeds: name or name:0+1 "
                         "(default: all variants x --seeds)")
    ap.add_argument("--num", type=int, default=100, help="image pairs per run")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices; runs are shared out dynamically")
    ap.add_argument("--per-gpu", type=int, default=None,
                    help="runs sharing one card when their memory fits (default: gpu_profile.json, else 1)")
    ap.add_argument("--wandb", default=os.environ.get("WANDB_PROJECT"),
                    help="Weights & Biases project for live progress (needs WANDB_API_KEY in .env or the environment)")
    ap.add_argument("--device", default=None, help="torch device override, e.g. cpu (default: the --gpus cards)")
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th run (only for several machines)")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the queue and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    ap.add_argument("overrides", nargs="*", help="extra Hydra overrides for every run (testing), e.g. optim.steps=2")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    wanted = {}   # variant -> its seeds
    given = []    # (variant, seed) in the order written in --only; a name may appear more than once
    for item in ([x.strip() for x in args.only.split(",")] if args.only else list(VARIANTS)):
        name, _, own = item.partition(":")
        for s in ([int(s) for s in own.split("+")] if own else seeds):
            if s not in wanted.setdefault(name, []):
                wanted[name].append(s)
                given.append((name, s))
    names = list(wanted)
    unknown = [v for v in names if v not in ALL_VARIANTS]
    if unknown:
        ap.error(f"unknown variant(s) {unknown}; choose from {list(ALL_VARIANTS)}")
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard_i < shard_n:
        ap.error("--shard i/n needs 0 <= i < n")

    # Default: seed outermost, so every variant gets its first seed before any gets its second.
    # With --only the order is the one given (list the longest run first so it starts at once).
    if args.only:
        queue = given
    else:
        queue = [(v, s) for s in seeds for v in names]
    queue = queue[shard_i::shard_n]
    out = os.path.abspath(os.path.join(HERE, args.out)) if not os.path.isabs(args.out) else args.out
    images_root, work_root = os.path.join(out, "images"), os.path.join(out, "work")
    device = args.device or "cuda:0"   # each child sees only its own card, as cuda:0
    slots = [None] if args.device else [int(g) for g in args.gpus.split(",")]
    profile = load_profile()
    per_gpu = args.per_gpu or int(profile["per_gpu"])

    def is_done(v, s):
        return count_pngs(os.path.join(images_root, run_name(v, s))) >= args.num

    if args.list or args.dry_run:
        for v, s in queue:
            state = "done" if is_done(v, s) else "todo"
            print(f"[{state}] {run_name(v, s):<22} ~{job_mem(v, profile):4.1f} GB  {ALL_VARIANTS[v][2]}")
            if args.dry_run:
                print("   " + " ".join(build_cmd(v, s, os.path.join(work_root, run_name(v, s)), device, args.num, args.overrides)))
        print(f"{len(queue)} runs, {sum(is_done(v, s) for v, s in queue)} done -> {images_root}")
        print(f"Up to {per_gpu} run(s) per card within {profile['gpu_mem']:.0f} GB"
              + ("" if os.path.exists(PROFILE) else " (no gpu_profile.json: run bench_gpu.py to measure)"))
        return 0

    if not args.device:
        probe = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                               capture_output=True, text=True)
        count = int(probe.stdout.strip() or 0) if probe.returncode == 0 else 0
        if count == 0 or max(slots) >= count:
            print(f"--gpus {args.gpus} asked for, but torch sees {count} CUDA device(s). "
                  f"Fix the driver/torch build, adjust --gpus, or pass --device cpu.")
            return 1

    todo = [(v, s) for v, s in queue if not is_done(v, s)]

    # Smoke test: one image, two steps, once per variant still to run.
    if not args.skip_smoke and todo:
        smoke_root = os.path.join(work_root, "_smoke")
        shutil.rmtree(smoke_root, ignore_errors=True)
        jobs = [dict(name=v, variant=v, seed=0, work=os.path.join(smoke_root, v), num=1, final=None,
                     extra=[*args.overrides, "data.num_samples=1", "optim.steps=2"])
                for v in dict.fromkeys(v for v, _ in todo)]
        with tqdm(total=len(jobs), desc="smoke", unit="variant", position=0) as bar:
            failed = run_pool(jobs, slots, device, bar, True, per_gpu, profile)
        if failed:
            print("Smoke test failed, nothing was started: " + ", ".join(f[0] for f in failed))
            return 1
        shutil.rmtree(smoke_root, ignore_errors=True)

    jobs = [dict(name=run_name(v, s), variant=v, seed=s, work=os.path.join(work_root, run_name(v, s)),
                 num=args.num, final=os.path.join(images_root, run_name(v, s)), extra=args.overrides)
            for v, s in todo]
    watcher = watch_wandb(args.wandb, out, [run_name(v, s) for v, s in queue], args.num, per_gpu) if args.wandb else None
    with tqdm(total=len(queue), initial=len(queue) - len(todo), desc="runs", unit="run", position=0) as runs_bar:
        try:
            failures = [f[0] for f in run_pool(jobs, slots, device, runs_bar, True, per_gpu, profile)]
        finally:
            FINISHED.set()
            if watcher:
                watcher.join(120)

    done = sum(is_done(v, s) for v, s in queue)
    print(f"{done}/{len(queue)} runs complete in {images_root}"
          + (f"; failed: {', '.join(failures)} (re-run the same command to retry)" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume.")
        sys.exit(130)
