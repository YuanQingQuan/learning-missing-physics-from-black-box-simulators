"""Merge and print the exp23 (real Cub flight data) table."""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def main():
    d = json.load(open(os.path.join(RES, "exp23_cub_real.json")))
    seeds = len(d)
    cases = list(d[0]["cases"].keys())
    print(f"seeds {seeds}  dt {d[0]['dt']} s  train records {len(d[0]['train'])}")
    print(f"{'case':34s} {'n':>4s} {'dur':>5s} {'al_max':>6s} "
          f"{'base':>6s} {'ours':>6s} {'gain':>5s}")
    summary = {}
    for c in cases:
        b = np.median([r["cases"][c]["base_both"] for r in d])
        o = np.median([r["cases"][c]["ours_both"] for r in d])
        summary[c] = dict(base=b, ours=o, gain=b / max(o, 1e-9))
        v = d[0]["cases"][c]
        print(f"{c[:34]:34s} {v['n']:4d} {v['dur']:5.1f} {v.get('al_max', 0):6.1f} "
              f"{b:6.3f} {o:6.3f} {b / max(o, 1e-9):5.1f}")
    print("\nby horizon (median over seeds, median over held-out records)")
    hor = sorted({h for c in cases if not c.startswith("train_")
                  for h in d[0]["cases"][c]["horizons"]}, key=int)
    for h in hor:
        bs, os_ = [], []
        for c in cases:
            if c.startswith("train_") or h not in d[0]["cases"][c]["horizons"]:
                continue
            bs += [r["cases"][c]["horizons"][h]["base"] for r in d]
            os_ += [r["cases"][c]["horizons"][h]["ours"] for r in d]
        if bs:
            print(f"  h={int(h) * d[0]['dt']:4.1f}s  base {np.median(bs):.3f} "
                  f"ours {np.median(os_):.3f}  gain {np.median(bs) / np.median(os_):.1f}x")
    with open(os.path.join(RES, "exp23_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
