"""The whole GPU session of the plan as fast as the machine allows: every GPU busy until the end.

    python experiments/run_parallel.py --dry-run          # the plan: GPUs, jobs, shards
    nohup python experiments/run_parallel.py > par.log 2>&1 &
    tail -f par.log                                       # one line per job start / end + a status line a minute

Work: the E1-T1 control questions (behavioral.py --set ctrl) on 7 models and the steering (steer.py dev -> choose ->
test) on 2. Each model's questions are cut into shards by sentence (common.in_shard), one shard = one process on
its own GPU(s), so the large models are spread over all GPUs instead of one queue waiting for them. A model that
does not fit one GPU (qwen3-32b on 48 GB cards) gets as many GPUs as it needs. Steering dev shards go first (test
waits for the choice on dev), then the biggest jobs first.
Downloads run alongside (3 at a time, checked against hf_manifest.json); a model's jobs start once it is verified.
At the end the shard files are merged into the usual files (e1_ctrl.jsonl, steer_dev.jsonl, steer_test.jsonl) and
stats.py runs, so the outputs are the same as from run_ctrl.sh.

Restart-safe: run the same command again; every shard resumes from its file (and the merged one). A failed job is
retried once; after that its dependants are skipped and the failure is listed at the end (grep '!!!').
Needs data/processed/substitutions_v1.parquet and data/results/gpu/<model>/steer/directions.npz for the steering
models (copy them; see README_VAST.md). Disk: all 7 models stay in the HF cache (~170 GB) -> rent >= 250 GB.
Logs: data/results/gpu/logs/par_<job>.log.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from common import RESULTS, merge_shards  # noqa: E402  (no torch here)

PY = os.environ.get("PY", sys.executable)
LOGS = RESULTS / "logs"
# weights in bf16, GB (common.MODELS comments / HF); the cost of a job ~ weights x questions
WEIGHTS = {"qwen3-0.6b": 1.5, "qwen3-4b": 8.1, "gemma3-4b": 8.6, "mamaylm-4b": 8.6, "gemma3-12b": 24.4, "mamaylm-12b": 24.4,
           "qwen3-14b": 29.5, "qwen3-32b": 65.5}
CTRL_MODELS = ["qwen3-4b", "gemma3-4b", "mamaylm-4b", "qwen3-14b", "gemma3-12b", "mamaylm-12b", "qwen3-32b"]
STEER_MODELS = ["gemma3-4b", "qwen3-4b"]
FETCH_ORDER = ["gemma3-4b", "qwen3-4b", "qwen3-32b", "qwen3-14b", "gemma3-12b", "mamaylm-12b", "mamaylm-4b"]
N_QUESTIONS = {"ctrl": 41076, "dev": 275 * 51, "test": 3280 * 14}      # per model (questions x settings for steer)
HEADROOM_GB = 6                     # activations + logits of a batch on top of the weights
MAX_FETCH = 3
STARVE_S = 300                      # a multi-GPU job waiting longer than this: stop starting 1-GPU jobs


def gpus() -> list[tuple[int, float]]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [(int(i), float(m) / 1024) for i, m in (line.split(",") for line in out.strip().splitlines())]


class Job:
    def __init__(self, name, cmd, n_gpu=0, deps=(), cost=0.0, rank=9, before=None):
        self.name, self.cmd, self.n_gpu, self.deps, self.cost, self.rank = name, cmd, n_gpu, list(deps), cost, rank
        self.before = before            # callable run in this process just before the start (e.g. a merge)
        self.state, self.tries, self.proc, self.gpus, self.t0, self.ready_since = "wait", 0, None, [], 0.0, None


def plan(gpu_mem: list[float], batch: int, fetch: bool, extra: list[str]) -> list[Job]:
    mem = min(gpu_mem)
    need = {m: max(1, math.ceil((w + HEADROOM_GB) / mem)) for m, w in WEIGHTS.items()}
    for m in set(CTRL_MODELS) | set(STEER_MODELS):
        if need[m] > len(gpu_mem):
            sys.exit(f"!!! {m} needs {need[m]} GPUs of {mem:.0f} GB, the machine has {len(gpu_mem)}")
    total = sum(WEIGHTS[m] * N_QUESTIONS["ctrl"] * need[m] for m in CTRL_MODELS) + \
        sum(WEIGHTS[m] * (N_QUESTIONS["dev"] + N_QUESTIONS["test"]) for m in STEER_MODELS)
    target = total / (len(gpu_mem) * 4)                 # ~4 jobs per GPU: an even finish vs model-loading overhead

    def n_shards(m, kind, cap, least=1):
        return max(least, min(cap, round(WEIGHTS[m] * N_QUESTIONS[kind] * need[m] / target)))

    jobs = []
    fetch = fetch and os.path.exists(ROOT / "experiments" / "hf_manifest.json")
    order = [m for m in FETCH_ORDER if m in CTRL_MODELS + STEER_MODELS] + \
        [m for m in dict.fromkeys(STEER_MODELS + CTRL_MODELS) if m not in FETCH_ORDER]
    for m in order:
        if fetch:
            jobs.append(Job(f"fetch:{m}", [PY, "experiments/hf_manifest.py", "fetch", m], rank=0))
    dep = (lambda m: [f"fetch:{m}"]) if fetch else (lambda m: [])

    def bs(m):
        return max(4, batch // 2) if WEIGHTS[m] > 40 else batch
    for m in STEER_MODELS:
        nd = min(8, max(1, len(gpu_mem) // (need[m] * len(STEER_MODELS))))   # dev is on the critical path
        dev = [Job(f"dev:{m}:{i}/{nd}", [PY, "experiments/steer.py", "--models", m, "--phase", "dev", "--batch",
                                         str(bs(m)), "--shard", f"{i}/{nd}", *extra], need[m], dep(m),
                   WEIGHTS[m] * N_QUESTIONS["dev"] / nd, 1) for i in range(nd)]
        choose = Job(f"choose:{m}", [PY, "experiments/steer.py", "--models", m, "--phase", "choose"], 0,
                     [j.name for j in dev], rank=1,
                     before=lambda m=m: merge_shards(RESULTS / m / "steer_dev.jsonl", steer_key))
        nt = n_shards(m, "test", 32, least=max(1, len(gpu_mem) // (need[m] * len(STEER_MODELS))))  # last in the chain
        test = [Job(f"test:{m}:{i}/{nt}", [PY, "experiments/steer.py", "--models", m, "--phase", "test", "--batch",
                                           str(bs(m)), "--shard", f"{i}/{nt}", *extra], need[m], [choose.name],
                    WEIGHTS[m] * N_QUESTIONS["test"] / nt, 2) for i in range(nt)]
        jobs += dev + [choose] + test
    for m in CTRL_MODELS:
        nc = n_shards(m, "ctrl", 32)
        jobs += [Job(f"ctrl:{m}:{i}/{nc}", [PY, "experiments/behavioral.py", "--models", m, "--set", "ctrl",
                                            "--batch", str(bs(m)), "--shard", f"{i}/{nc}", *extra], need[m], dep(m),
                     WEIGHTS[m] * N_QUESTIONS["ctrl"] / nc, 3) for i in range(nc)]
    return jobs


def estimate(jobs: list[Job], n_gpu: int, tflops: float) -> None:
    """Rough wall time: greedy simulation of the GPU jobs (no downloads). One question = 1 sequence of ~225
    tokens = 2 x params x 225 FLOPs; params ~ weights_GB / 2; + loading the model (~2 GB/s) per job."""
    def secs(j):
        w = j.cost / N_QUESTIONS[j.name.split(":")[0]] * int(j.name.split("/")[-1])   # weights of the model
        return (j.cost * 2.25e11 / (tflops * 1e12)) + w / 2 + 15
    done_at, free_at = {}, [0.0] * n_gpu
    by = {j.name: j for j in jobs}

    def ready_time(j):
        if j.name.startswith("fetch:"):
            return 0.0
        return max((ready_time(by[d]) if by[d].n_gpu == 0 else done_at.get(d, float("inf")) for d in j.deps),
                   default=0.0)
    pending = sorted((j for j in jobs if j.n_gpu > 0), key=lambda j: (j.rank, -j.cost))
    while pending:
        free_at.sort()
        j = min(pending, key=lambda j: (max(ready_time(j), free_at[j.n_gpu - 1]), j.rank, -j.cost))
        t = max(ready_time(j), free_at[j.n_gpu - 1])
        if t == float("inf"):
            break
        end = t + secs(j)
        for k in range(j.n_gpu):
            free_at[k] = end
        done_at[j.name] = end
        pending.remove(j)
        for c in (c for c in jobs if c.n_gpu == 0 and j.name in c.deps):     # choose: ~1 min after its last dev
            if all(d in done_at for d in c.deps):
                done_at[c.name] = max(done_at[d] for d in c.deps) + 60
    gpu_h = sum(secs(j) * j.n_gpu for j in jobs if j.n_gpu) / 3600
    print(f"estimate at ~{tflops:g} effective TFLOPS per GPU: {gpu_h:.1f} GPU-hours, wall ~{max(free_at) / 3600:.1f} h "
          f"after the first models are downloaded (+ download time; all models ~170 GB)")


def steer_key(r):
    return r["qid"], r["layer"], r["alpha"], r["direction"], r["positions"]


def finish_all() -> bool:
    for m in CTRL_MODELS:
        if (RESULTS / m).exists():
            n = merge_shards(RESULTS / m / "e1_ctrl.jsonl", lambda r: r["qid"])
            print(f"merged {m}/e1_ctrl.jsonl: {n} rows (expected 41076)", flush=True)
    for m in STEER_MODELS:
        for phase in ["dev", "test"]:
            n = merge_shards(RESULTS / m / f"steer_{phase}.jsonl", steer_key)
            print(f"merged {m}/steer_{phase}.jsonl: {n} rows", flush=True)
    (RESULTS / "summary" / "stats").mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "summary" / "stats" / "stats_run.log", "w") as f:
        rc = subprocess.run([PY, "experiments/stats.py"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    print("stats.py done" if rc == 0 else "!!! stats.py failed (summary/stats/stats_run.log)", flush=True)
    return rc == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", help="comma-separated GPU indices (default: all)")
    ap.add_argument("--batch", type=int, default=int(os.environ.get("E1_BATCH", 32)),
                    help="questions per forward pass (one sequence each; halved for > 40 GB models, halved on OOM)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and a rough time estimate, run nothing")
    ap.add_argument("--tflops", type=float, default=100,
                    help="effective bf16 TFLOPS per GPU for the estimate (rough: A6000 ~45, L40S ~90, A100 ~100, "
                         "H100 ~200)")
    ap.add_argument("--models", nargs="+", help=f"control-question models (default: {' '.join(CTRL_MODELS)})")
    ap.add_argument("--steer-models", nargs="*", help=f"steering models (default: {' '.join(STEER_MODELS)})")
    ap.add_argument("--no-fetch", action="store_true", help="models are already in the HF cache: no download/check")
    ap.add_argument("--limit-items", type=int, help="quick test: passed to every script (use with IDIOM_RESULTS)")
    a = ap.parse_args()
    if a.models is not None:
        CTRL_MODELS[:] = a.models
    if a.steer_models is not None:
        STEER_MODELS[:] = a.steer_models
    try:
        found = gpus()
    except (OSError, subprocess.CalledProcessError):
        found = []                                      # no nvidia-smi: only with --gpus (memory from GPU_MEM_GB)
    if a.gpus:
        idx = [int(x) for x in a.gpus.split(",")]
        mem = dict(found) if found else {i: float(os.environ.get("GPU_MEM_GB", 80)) for i in idx}
        found = [(i, mem[i]) for i in idx]
    if not found:
        sys.exit("!!! no GPUs found (nvidia-smi); give --gpus 0,1 and GPU_MEM_GB to plan anyway")
    extra = ["--limit-items", str(a.limit_items)] if a.limit_items else []
    jobs = plan([m for _, m in found], a.batch, not a.no_fetch, extra)
    by = {j.name: j for j in jobs}
    print(f"GPUs: {', '.join(f'{i} ({m:.0f} GB)' for i, m in found)}")
    for kind in ["fetch", "dev", "choose", "test", "ctrl"]:
        js = [j for j in jobs if j.name.startswith(kind + ":")]
        if js:
            models = sorted({j.name.split(":")[1] for j in js})
            print(f"  {kind:6}: {len(js)} jobs; " + ", ".join(
                f"{m} x{sum(j.name.split(':')[1] == m for j in js)}"
                + (f" ({js[[j.name.split(':')[1] for j in js].index(m)].n_gpu} GPU)"
                   if kind not in ("fetch", "choose") else "") for m in models))
    if a.dry_run:
        estimate(jobs, len(found), a.tflops)
        return
    missing = [m for m in STEER_MODELS if not (RESULTS / m / "steer" / "directions.npz").exists()]
    if missing or not (ROOT / "data" / "processed" / "substitutions_v1.parquet").exists():
        sys.exit(f"!!! missing: substitutions_v1.parquet or directions.npz for {missing} (see README_VAST.md 4a)")

    LOGS.mkdir(parents=True, exist_ok=True)
    env0 = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    env0.setdefault("USE_HUB_KERNELS", "NO")       # images with `kernels` installed would fetch GPU kernels (offline)
    if os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
        env0.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
    free_gpus = [i for i, _ in found]
    t_start, last_status = time.time(), 0.0

    def start(j: Job, use: list[int]):
        if j.before:
            j.before()
        env = dict(env0, CUDA_VISIBLE_DEVICES=",".join(map(str, use)))
        if not j.name.startswith("fetch:"):
            env["HF_HUB_OFFLINE"] = "1"         # only verified weights from here on
        log = open(LOGS / f"par_{j.name.replace(':', '_').replace('/', 'of')}.log", "a")
        j.proc = subprocess.Popen(j.cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        j.state, j.gpus, j.t0, j.tries = "run", use, time.time(), j.tries + 1
        for g in use:
            free_gpus.remove(g)
        print(f"[{elapsed()}] start {j.name}" + (f" on GPU {','.join(map(str, use))}" if use else ""), flush=True)

    def elapsed():
        s = int(time.time() - t_start)
        return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"

    while True:
        for j in jobs:                                    # finished processes
            if j.state == "run" and j.proc.poll() is not None:
                free_gpus.extend(j.gpus)
                took = f"{(time.time() - j.t0) / 60:.1f} min"
                if j.proc.returncode == 0:
                    j.state = "done"
                    print(f"[{elapsed()}] done  {j.name} ({took})", flush=True)
                elif j.tries < 2:
                    j.state = "wait"
                    print(f"[{elapsed()}] retry {j.name} (exit {j.proc.returncode}, {took})", flush=True)
                else:
                    j.state = "failed"
                    print(f"[{elapsed()}] !!! {j.name} failed twice, see its par_*.log", flush=True)
        changed = True
        while changed:                                    # dependants of failed jobs
            changed = False
            for j in jobs:
                if j.state == "wait" and any(by[d].state in ("failed", "skipped") for d in j.deps):
                    j.state, changed = "skipped", True
                    print(f"[{elapsed()}] !!! {j.name} skipped (a dependency failed)", flush=True)
        ready = [j for j in jobs if j.state == "wait" and all(by[d].state == "done" for d in j.deps)]
        for j in ready:
            j.ready_since = j.ready_since or time.time()
        n_fetch = sum(j.state == "run" and j.name.startswith("fetch:") for j in jobs)
        for j in sorted((j for j in ready if j.n_gpu == 0), key=lambda j: j.rank):
            if j.name.startswith("fetch:"):
                if n_fetch >= MAX_FETCH:
                    continue
                n_fetch += 1
            start(j, [])
        gpu_jobs = sorted((j for j in ready if j.n_gpu > 0), key=lambda j: (j.rank, -j.cost))
        starving = any(j.n_gpu > 1 and time.time() - j.ready_since > STARVE_S for j in gpu_jobs)
        for j in gpu_jobs:
            if j.n_gpu <= len(free_gpus) and not (starving and j.n_gpu == 1):
                start(j, sorted(free_gpus)[:j.n_gpu])
        if all(j.state in ("done", "failed", "skipped") for j in jobs):
            break
        if time.time() - last_status > 60:
            last_status = time.time()
            st = {s: sum(j.state == s for j in jobs) for s in ("done", "run", "wait", "failed")}
            print(f"[{elapsed()}] status: {st['done']}/{len(jobs)} done, {st['run']} running, {st['wait']} waiting, "
                  f"{st['failed']} failed; free GPUs: {free_gpus or '-'}", flush=True)
        time.sleep(5)

    bad = [j.name for j in jobs if j.state != "done"] + ([] if finish_all() else ["stats.py"])
    print(f"[{elapsed()}] ALL DONE" + (f"; !!! not done: {', '.join(bad)}" if bad else "; no failures"), flush=True)


if __name__ == "__main__":
    main()
