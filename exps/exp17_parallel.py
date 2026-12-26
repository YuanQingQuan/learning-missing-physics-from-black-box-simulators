"""Resume-safe parallel driver for the complete exp17 partial-observation matrix.

``exp17_partial_obs.py`` is canonically serial: 2 systems x 3 seeds x
(3 observation windows + full-state upper bound + no-algebraic-warm-start
ablation) = 30 independently trainable variants.  This driver keeps the model
and loss exactly as defined there and parallelizes only at the variant level.
Each subprocess is restricted to one BLAS thread; completed cell JSONs are
reused after interruption.

Run:
    python exps/exp17_parallel.py --seeds 0,1,2 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CELLS = os.path.join(RES, "exp17cells")
PY = sys.executable
SYSTEMS = ["ls", "pend"]
WS = [2, 4, 8]


def cell_name(system, seed, W, full_obs, use_alg):
    if full_obs:
        kind = "full"
    elif not use_alg:
        kind = "noalg_w4"
    else:
        kind = f"w{W}"
    return f"{system}_s{seed}_{kind}"


def jobs_for(seeds, core_only=False):
    """Variant matrix, with paper-critical cells first.

    Core cells are W=4 partial observation, the full-state upper bound, and the
    no-algebraic-warm-start ablation.  W=2/8 are a robustness sweep and can be
    deferred without blocking the main-table claim.
    """
    jobs = []
    for system in SYSTEMS:
        for seed in seeds:
            jobs.append(dict(system=system, seed=seed, W=4,
                             full_obs=False, use_alg=True))
            jobs.append(dict(system=system, seed=seed, W=1,
                             full_obs=True, use_alg=True))
            jobs.append(dict(system=system, seed=seed, W=4,
                             full_obs=False, use_alg=False))
            if not core_only:
                for W in (2, 8):
                    jobs.append(dict(system=system, seed=seed, W=W,
                                     full_obs=False, use_alg=True))
    return jobs


def worker(system, seed, W, full_obs, use_alg, out):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "exps"))
    from exps.exp17_partial_obs import run_variant

    row = run_variant(system, W, seed, full_obs=full_obs, use_alg=use_alg,
                      bb_cache=None)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([row], f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    print("[exp17-worker] " + json.dumps(row, ensure_ascii=False), flush=True)


def launch(job, timeout=5400):
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"
    name = cell_name(job["system"], job["seed"], job["W"],
                     job["full_obs"], job["use_alg"])
    out = os.path.join(CELLS, name + ".json")
    if os.path.exists(out):
        return dict(name=name, rc=0, secs=0.0, skipped=True)
    log = out.replace(".json", ".log")
    os.makedirs(CELLS, exist_ok=True)
    cmd = [PY, os.path.abspath(__file__), "--worker", job["system"], str(job["seed"]),
           str(job["W"]), "--out", out]
    if job["full_obs"]:
        cmd.append("--full-obs")
    if not job["use_alg"]:
        cmd.append("--no-alg")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             env=env, cwd=ROOT, timeout=timeout)
    return dict(name=name, rc=rc, secs=round(time.time() - t0, 1), skipped=False)


def collect(seeds, core_only=False):
    rows = []
    missing = []
    for job in jobs_for(seeds, core_only=core_only):
        name = cell_name(job["system"], job["seed"], job["W"],
                         job["full_obs"], job["use_alg"])
        p = os.path.join(CELLS, name + ".json")
        if not os.path.exists(p):
            missing.append(name)
            continue
        with open(p, encoding="utf-8") as f:
            rows.extend(json.load(f))
    if missing:
        raise RuntimeError("missing exp17 cells: " + ", ".join(missing))
    out = os.path.join(RES, "exp17_core.json" if core_only else "exp17.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[exp17] collected {len(rows)} rows -> {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3, metavar=("SYSTEM", "SEED", "W"))
    ap.add_argument("--full-obs", action="store_true")
    ap.add_argument("--no-alg", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--core-only", action="store_true")
    args = ap.parse_args()

    if args.worker:
        system, seed, W = args.worker[0], int(args.worker[1]), int(args.worker[2])
        if not args.out:
            raise ValueError("--worker requires --out")
        worker(system, seed, W, args.full_obs, not args.no_alg, args.out)
        return

    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = jobs_for(seeds, core_only=args.core_only)
    print(f"[exp17] {len(jobs)} variant cells, {args.workers} workers", flush=True)
    t0 = time.time()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(launch, job): job for job in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r["rc"] != 0:
                failures.append(r)
            print(f"  [{i:>2}/{len(jobs)}] {r['name']} rc={r['rc']} "
                  f"{r['secs']:>5.0f}s" + (" (cached)" if r["skipped"] else ""), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} exp17 cells failed: {failures}")
    print(f"[exp17] all cells done in {(time.time() - t0) / 60:.1f} min", flush=True)
    collect(seeds, core_only=args.core_only)


if __name__ == "__main__":
    main()
