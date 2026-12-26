"""Seed-parallel driver for exp20's budget-matched alternating-family matrix.

The canonical ``exp20_alternating.py`` was written as a single-seed serial
matrix.  This driver keeps that script's system construction and training
objective intact, but makes the seed explicit in all three places where noise
enters the experiment:

    1. reference train/test initial conditions (``build(..., seed=seed)``)
    2. network initialisation (``1000 + ... + 100003*seed``; unchanged at seed 0)
    3. minibatch order (``7 + 1009*seed``; unchanged at seed 0)

Driver mode launches one single-threaded subprocess per (system, seed), so the
reference trajectory and prior family are reused across all eight schemes in
that cell without copying the large matrix into 96 tiny jobs.  Completed cell
JSONs are reused, making interrupted runs resumable.

Run:
    python exps/exp20_parallel.py --seeds 0,1,2 --workers 12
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
CELLS = os.path.join(RES, "exp20cells")
PY = sys.executable
EXPS = ["exp1", "exp2", "exp3", "exp4"]


def run_system(exp, seed, quick=False):
    """Run all eight composition arms for one (system, seed) cell."""
    torch.set_num_threads(1)
    from dmech.alternating import PriorFamily, train_one_step
    from dmech.core import rel_l2, set_seed
    from exps.exp20_alternating import (SCHEMES, build, coarse_idx, cost_of,
                                        eval_stride, make_model, one_step_score)

    steps = 1000 if quick else 3000
    batch = 256
    dt = {"exp1": 0.05, "exp2": 0.01, "exp3": 0.05, "exp4": 0.02}[exp]
    sim0, mk, scale, Xtr, Xte, fine = build(exp, dt, seed=seed)
    scale_t = torch.tensor(scale)
    prior = PriorFamily(mk, taus=sorted({dt / i for i in range(1, 13)}))
    dim = len(scale)
    print(f"[exp20-worker] {exp} seed{seed} data={tuple(Xtr.shape)}", flush=True)

    recs = []
    for name, order, mode, nsub in SCHEMES:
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
        rec = dict(exp=exp, seed=seed, scheme=name, order=order, nsub=nsub,
                   h=h, stride_fine=stride_f, prior_calls=pc, net_calls=nc,
                   total_calls=pc + nc, one_step=os_, rollout=r1,
                   seconds=time.time() - t0)
        recs.append(rec)
        print(f"[exp20-worker] {exp} s{seed} {name}: rollout={r1:.4e} "
              f"({rec['seconds']:.1f}s)", flush=True)

    add_by_cost = {r["prior_calls"]: r["rollout"] for r in recs if r["order"] == 0}
    for r in recs:
        base = add_by_cost.get(r["prior_calls"])
        ratio = None if base is None or r["order"] == 0 else r["rollout"] / base
        r["ratio_vs_prior_call_matched_additive"] = ratio
        r["ratio_vs_budget_matched_additive"] = ratio

    # Frozen-prior rollout at its native dt; the old H*fine loop integrated
    # 12x past the reference horizon before subsampling.
    p = sim0.rollout(Xte[:, 0], 201)
    ref = Xte[:, ::fine]
    fp = float(rel_l2(p[:, 1:], ref[:, 1:]))
    for r in recs:
        r["frozen_prior_rollout"] = fp
    return recs


def worker(exp, seed, quick, out, gpu=False):
    if gpu:
        from dmech.device import enable_gpu
        enable_gpu(verbose=True)
    rows = run_system(exp, seed, quick)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    print(f"[exp20-worker] wrote {out}", flush=True)


def launch(exp, seed, quick, gpu=False, timeout=7200):
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"
    out = os.path.join(CELLS, f"{exp}_s{seed}.json")
    if os.path.exists(out):
        return dict(exp=exp, seed=seed, rc=0, secs=0.0, skipped=True)
    log = out.replace(".json", ".log")
    os.makedirs(CELLS, exist_ok=True)
    cmd = [PY, os.path.abspath(__file__), "--worker", exp, str(seed), "--out", out]
    if quick:
        cmd.append("--quick")
    if gpu:
        cmd.append("--gpu")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             env=env, cwd=ROOT, timeout=timeout)
    return dict(exp=exp, seed=seed, rc=rc, secs=round(time.time() - t0, 1),
                skipped=False)


def collect(seeds):
    rows = []
    missing = []
    for seed in seeds:
        for exp in EXPS:
            p = os.path.join(CELLS, f"{exp}_s{seed}.json")
            if not os.path.exists(p):
                missing.append(p)
                continue
            with open(p, encoding="utf-8") as f:
                rows.extend(json.load(f))
    if missing:
        raise RuntimeError("missing exp20 cells: " + ", ".join(missing))
    out = os.path.join(RES, "exp20_alternating_3seeds.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[exp20] collected {len(rows)} rows -> {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("EXP", "SEED"))
    ap.add_argument("--out", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.worker:
        exp, seed = args.worker[0], int(args.worker[1])
        if not args.out:
            raise ValueError("--worker requires --out")
        worker(exp, seed, args.quick, args.out, gpu=args.gpu)
        return

    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [(e, s) for s in seeds for e in EXPS]
    print(f"[exp20] {len(jobs)} system-seed cells, {args.workers} workers", flush=True)
    t0 = time.time()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(launch, e, s, args.quick, args.gpu): (e, s) for e, s in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r["rc"] != 0:
                failures.append(r)
            print(f"  [{i:>2}/{len(jobs)}] {r['exp']} s{r['seed']} rc={r['rc']} "
                  f"{r['secs']:>5.0f}s" + (" (cached)" if r["skipped"] else ""), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} exp20 cells failed: {failures}")
    print(f"[exp20] all cells done in {(time.time() - t0) / 60:.1f} min", flush=True)
    collect(seeds)


if __name__ == "__main__":
    main()
