"""Parallel re-run driver for the ODE arm of the benchmark.

Why parallel rather than GPU
---------------------------
``bench_device.py`` measured this machine and found GPU is *not* a win for the
small-kernel workloads: 64^2 NS single step 0.41x, 1-D Euler TVD 0.91x (kernel
launch overhead dominates in float64).  Re-measured for the ODE arm of this
project: a 20x(48, 200) MLP rollout takes 0.28 s on CPU with 24 threads and
0.52 s on the RTX 4060 in float32.  What *is* abundant here is cores: 32 logical
CPUs, and every (experiment, seed, arm) cell is an independent training run.

So the driver runs one OS process per cell with ``OMP_NUM_THREADS=1`` and
``torch.set_num_threads(1)`` -- single-threaded is the right granularity for
these tiny batched MLPs (48x2 states), where threading only adds sync overhead.

Protocol guarantees (the reason this exists)
-------------------------------------------
Each subprocess gets ONLY its own cell, so:
  * every arm's weights are constructed after ``set_seed(arm_seed)``, with no
    dependence on how many random draws another arm made;
  * ``train_corrector`` and ``train_blackbox`` both use the shared
    ``_select_snapshot`` selector;
  * per-seed records are written, never pooled, so one diverged seed cannot
    hide inside a mean (exp3's blackbox mean was 4.4e7 from a single 1.3e8
    outlier).

Usage
-----
    python exps/rerun_matrix.py --list
    python exps/rerun_matrix.py --cells exp1:0,exp1:1 --workers 8
    python exps/rerun_matrix.py --all --workers 12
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
CELL = os.path.join(ROOT, "exps", "cell_runner.py")
PY = sys.executable


def run_cell(exp, seed, timeout=3600):
    """Run one (experiment, seed) cell in its own single-threaded process."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    out = os.path.join(RES, "matrix", f"{exp}_s{seed}.json")
    log = os.path.join(RES, "matrix", f"{exp}_s{seed}.log")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    # NOTE: no ``-I`` here.  This environment installs numpy/torch into the
    # *user* site-packages, and ``-I`` drops user site-packages, so the cell
    # would fail on ``import numpy``.  The isolation we actually need is thread
    # count + a separate output path, both set above.
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call([PY, CELL, exp, str(seed), out],
                             stdout=fh, stderr=subprocess.STDOUT, env=env,
                             cwd=ROOT, timeout=timeout)
    dt = time.time() - t0
    ok = rc == 0 and os.path.exists(out)
    return dict(exp=exp, seed=seed, ok=ok, rc=rc, secs=round(dt, 1), out=out, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    exps = ["exp1", "exp2", "exp3", "exp4", "exp5"]
    seeds = [0, 1, 2]
    cells = [(e, s) for e in exps for s in seeds]
    if args.list:
        for e, s in cells:
            print(f"{e}:{s}")
        return
    if args.cells:
        cells = []
        for tok in args.cells.split(","):
            e, s = tok.split(":")
            cells.append((e, int(s)))

    print(f"[matrix] {len(cells)} cells, {args.workers} workers", flush=True)
    t0 = time.time()
    done = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_cell, e, s): (e, s) for e, s in cells}
        for f in as_completed(futs):
            r = f.result()
            done.append(r)
            status = "ok " if r["ok"] else f"FAIL(rc={r['rc']})"
            print(f"  [{len(done):>3}/{len(cells)}] {r['exp']}:s{r['seed']} "
                  f"{status} {r['secs']:>6.0f}s", flush=True)
    total = time.time() - t0
    n_ok = sum(r["ok"] for r in done)
    print(f"[matrix] {n_ok}/{len(cells)} ok in {total/60:.1f} min", flush=True)
    with open(os.path.join(RES, "matrix", "run_summary.json"), "w") as f:
        json.dump(dict(cells=len(cells), ok=n_ok, minutes=round(total / 60, 1),
                       records=done), f, indent=1)


if __name__ == "__main__":
    main()
