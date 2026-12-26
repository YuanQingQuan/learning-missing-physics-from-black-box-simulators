"""Scheme-level parallel finisher for exp20.

The first exp20 driver parallelized only to (system, seed).  That left the
double-pendulum cells serializing all eight schemes inside one process, which
was the critical-path bottleneck.  This driver fans out every
(system, seed, scheme) as an independent single-threaded cell.  Reference data
are rebuilt per cell; that redundant minute-level work is intentionally traded
for removing the much larger serialization bottleneck.

The seeding convention is identical to ``exp20_parallel.py``:
seed 0 reproduces the legacy single-seed run, while seeds 1/2 vary data,
initialisation and minibatch order in a controlled way.

Typical finisher run:
    python exps/exp20_scheme_parallel.py --exps exp4 --seeds 0,1,2 --workers 24
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))
RES = os.path.join(ROOT, "results")
CELLS = os.path.join(RES, "exp20schemecells")
PY = sys.executable


def run_scheme(exp, seed, scheme_name, quick=False, gpu=False):
    if gpu:
        from dmech.device import enable_gpu
        enable_gpu(verbose=True)
    else:
        torch.set_num_threads(1)
    from dmech.alternating import PriorFamily, train_one_step
    from dmech.core import set_seed
    from exps.exp20_alternating import (SCHEMES, build, cost_of, eval_stride,
                                        make_model, one_step_score)

    row = next(s for s in SCHEMES if s[0] == scheme_name)
    name, order, mode, nsub = row
    steps = 1000 if quick else 3000
    batch = 256
    dt = {"exp1": 0.05, "exp2": 0.01, "exp3": 0.05, "exp4": 0.02}[exp]
    sim0, mk, scale, Xtr, Xte, fine = build(exp, dt, seed=seed)
    del sim0  # rollout comparison does not need the frozen-only reference here
    scale_t = torch.tensor(scale)
    prior = PriorFamily(mk, taus=sorted({dt / i for i in range(1, 13)}))
    dim = len(scale)

    t0 = time.time()
    model_seed = 1000 + order * 10 + (1 if mode == "field" else 0) + nsub + 100003 * seed
    set_seed(model_seed)
    model = make_model(order, mode, dim, scale_t)
    h = dt / nsub
    stride_f = fine // nsub
    train_one_step(model, prior, Xtr, h, steps=steps, lr=2e-3,
                   batch=batch, seed=7 + 1009 * seed, stride=stride_f)
    os_ = one_step_score(model, prior, Xte, h, stride_f)
    r1 = eval_stride(model, prior, Xte, h, stride_f)
    pc, nc = cost_of(order, nsub, mode)
    return dict(exp=exp, seed=seed, scheme=name, order=order, nsub=nsub,
                h=h, stride_fine=stride_f, prior_calls=pc, net_calls=nc,
                total_calls=pc + nc, one_step=os_, rollout=r1,
                seconds=time.time() - t0, gpu=bool(gpu))


def worker(exp, seed, scheme, quick, gpu, out):
    row = run_scheme(exp, seed, scheme, quick=quick, gpu=gpu)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([row], f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    print("[exp20-scheme] " + json.dumps(row, ensure_ascii=False), flush=True)


def cell_path(exp, seed, scheme):
    return os.path.join(CELLS, f"{exp}_s{seed}_{scheme}.json")


def launch(exp, seed, scheme, quick, gpu, timeout=7200):
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"
    out = cell_path(exp, seed, scheme)
    if os.path.exists(out):
        return dict(name=os.path.basename(out), rc=0, secs=0.0, skipped=True)
    log = out.replace(".json", ".log")
    os.makedirs(CELLS, exist_ok=True)
    cmd = [PY, os.path.abspath(__file__), "--worker", exp, str(seed), scheme,
           "--out", out]
    if quick:
        cmd.append("--quick")
    if gpu:
        cmd.append("--gpu")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             env=env, cwd=ROOT, timeout=timeout)
    return dict(name=os.path.basename(out), rc=rc, secs=round(time.time() - t0, 1), skipped=False)


def merged_rows(seeds, exps):
    """Merge completed system-level cells (exp1-3) and scheme-level cells."""
    rows = []
    # Existing system-level cells are authoritative where present.
    for exp in exps:
        for seed in seeds:
            sys_p = os.path.join(RES, "exp20cells", f"{exp}_s{seed}.json")
            if os.path.exists(sys_p):
                with open(sys_p, encoding="utf-8") as f:
                    rows.extend(json.load(f))
                continue
            for scheme in scheme_names():
                p = cell_path(exp, seed, scheme)
                if not os.path.exists(p):
                    raise RuntimeError(f"missing exp20 cell: {p}")
                with open(p, encoding="utf-8") as f:
                    rows.extend(json.load(f))
    # Recompute budget-matched ratios globally; scheme-level cells cannot know
    # the additive control that ran in a different process.
    for r in rows:
        r["order"] = 0 if r["scheme"].startswith("additive") else r.get("order", 0)
        if r["scheme"].startswith("Psi2"):
            r["order"] = 2
        elif r["scheme"].startswith("Psi4"):
            r["order"] = 4
        elif r["scheme"].startswith("Psi6"):
            r["order"] = 6
    for r in rows:
        if r["order"] == 0:
            continue
        base = next((x for x in rows if x["exp"] == r["exp"] and int(x["seed"]) == int(r["seed"])
                     and x["order"] == 0 and int(x["prior_calls"]) == int(r["prior_calls"])), None)
        r["ratio_vs_budget_matched_additive"] = (
            None if base is None else r["rollout"] / base["rollout"])
    return rows


def scheme_names():
    from exps.exp20_alternating import SCHEMES
    return [s[0] for s in SCHEMES]


def collect(seeds, exps):
    rows = merged_rows(seeds, exps)
    out = os.path.join(RES, "exp20_alternating_3seeds.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[exp20] collected {len(rows)} rows -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3, metavar=("EXP", "SEED", "SCHEME"))
    ap.add_argument("--out", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--exps", default="exp4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    if args.worker:
        if not args.out:
            raise ValueError("--worker requires --out")
        worker(args.worker[0], int(args.worker[1]), args.worker[2],
               args.quick, args.gpu, args.out)
        return

    exps = args.exps.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [(e, s, sc) for e in exps for s in seeds for sc in scheme_names()]
    print(f"[exp20-scheme] {len(jobs)} cells, {args.workers} workers", flush=True)
    t0 = time.time()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(launch, e, s, sc, args.quick, args.gpu): (e, s, sc)
                for e, s, sc in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r["rc"] != 0:
                failures.append(r)
            print(f"  [{i:>2}/{len(jobs)}] {r['name']} rc={r['rc']} "
                  f"{r['secs']:>5.0f}s" + (" (cached)" if r["skipped"] else ""), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} exp20 scheme cells failed: {failures}")
    print(f"[exp20-scheme] all cells done in {(time.time() - t0) / 60:.1f} min", flush=True)
    # The complete paper matrix is exp1-4; exp1-3 already exist as system-level cells.
    collect(seeds, ["exp1", "exp2", "exp3", "exp4"])


if __name__ == "__main__":
    main()
