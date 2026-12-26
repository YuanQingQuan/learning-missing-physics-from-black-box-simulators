"""Fan out exp8's 2x2 factorial into one process per (seed, grid, arm) cell.

The alternating-long arm costs ~4x the additive arm (two prior evaluations per
step and a 200-step curriculum, 547 s vs 58 s for one cell), so the serial
driver needs ~2 h for 14 grids x 4 arms.  Every cell is independent, so the
whole factorial is launched as 56 single-threaded subprocesses instead.

Run this AFTER the KAN cache exists (``data/fhn_kan_s0_f.pt``); the first cell
that finds no cache trains it once (~94 s) and the rest reuse it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SCRIPT = os.path.join(ROOT, "exps", "exp8_factorial.py")
PY = sys.executable
ARMS = ["add_short", "add_long", "alt_short", "alt_long"]
NGRID = 14


def run(seed, gi, arm, timeout=3600):
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"
    tag = f"s{seed}_g{gi}_{arm}"
    out_json = os.path.join(RES, "exp8cells", tag + ".json")
    if os.path.exists(out_json):
        return dict(seed=seed, grid=gi, arm=arm, rc=0, secs=0.0, skipped=True)
    log = os.path.join(RES, "exp8cells", tag + ".log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call([PY, SCRIPT, "--seeds", str(seed), "--cell", f"{gi}:{arm}",
                              "--tag", tag], stdout=fh, stderr=subprocess.STDOUT,
                             env=env, cwd=ROOT, timeout=timeout)
    return dict(seed=seed, grid=gi, arm=arm, rc=rc, secs=round(time.time() - t0, 1))


def collect():
    """Merge the per-cell JSONs into one factorial record set."""
    d = os.path.join(RES, "exp8cells")
    recs = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".json"):
            continue
        with open(os.path.join(d, f), encoding="utf-8") as fh:
            recs.extend(json.load(fh))
    if not recs:
        print("[exp8] no cells collected")
        return
    sys.path.insert(0, ROOT)
    from dmech.protocol import dump
    out = os.path.join(RES, "exp8_factorial.json")
    dump(out, recs, summary_keys=("rel_l2",), group="arm")
    print(f"[exp8] {len(recs)} arm-records -> {out}")
    for arm in ARMS:
        v = [r["rel_l2"] for r in recs if r["arm"] == arm]
        if v:
            v.sort()
            print(f"   {arm:10s} n={len(v):2d} median={v[len(v)//2]:.4f} "
                  f"min={v[0]:.4f} max={v[-1]:.4f}")


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    cells = [(s, gi, a) for s in seeds for gi in range(NGRID) for a in ARMS]
    # Long-pole-first scheduling: alternating-long cells dominate the tail, so
    # they must enter the work queue before the cheap short-horizon cells.
    priority = {"alt_long": 0, "add_long": 1, "alt_short": 2, "add_short": 3}
    cells.sort(key=lambda x: (priority[x[2]], x[0], x[1]))
    print(f"[exp8] {len(cells)} cells, {workers} workers", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run, s, gi, a): (s, gi, a) for s, gi, a in cells}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            print(f"  [{i:>2}/{len(cells)}] s{r['seed']} g{r['grid']} {r['arm']:10s} "
                  f"rc={r['rc']} {r['secs']:>5.0f}s", flush=True)
    print(f"[exp8] done in {(time.time()-t0)/60:.1f} min", flush=True)
    collect()


if __name__ == "__main__":
    main()
