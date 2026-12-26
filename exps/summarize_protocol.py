"""Aggregate the per-cell matrix results into the corrected benchmark table.

Reads ``results/matrix/exp*_s*.json`` (one file per experiment x seed, written by
``exps/cell_runner.py``) and emits:

  * ``results/summary_protocol.csv``   -- the headline table
  * ``results/summary_protocol.json``  -- same numbers plus dispersion

Every arm inside a cell was trained with the same selector
(``dmech.core._select_snapshot``) and its own construction seed
(``dmech.protocol.arm_seed``), so the columns are comparable in a way the v2
tables were not.  Per-seed values are kept; the summariser reports median and
IQR in addition to the mean because a single diverged seed used to dominate
(exp3's v2 blackbox mean of 4.4e7 came entirely from one 1.3e8 outlier).
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
KEYS = ["rel_l2_base", "rel_l2_blackbox", "rel_l2_ours"]


def load_cells():
    cells = {}
    for p in sorted(glob.glob(os.path.join(RES, "matrix", "exp*_s*.json"))):
        base = os.path.basename(p)
        if base.startswith("run_summary"):
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        cells.setdefault(r["exp"], []).append(r)
    for e in cells:
        cells[e].sort(key=lambda r: r["seed"])
    return cells


def stats(vals):
    v = [x for x in vals if isinstance(x, (int, float)) and x == x and abs(x) != float("inf")]
    if not v:
        return dict(n=0)
    return dict(n=len(v), mean=round(st.mean(v), 4),
                median=round(st.median(v), 4),
                min=round(min(v), 4), max=round(max(v), 4),
                sd=round(st.stdev(v), 4) if len(v) > 1 else 0.0,
                n_missing=len(vals) - len(v))


def main():
    cells = load_cells()
    rows, payload = [], {}
    for exp in sorted(cells):
        rs = cells[exp]
        per = {k: [r.get(k) for r in rs] for k in KEYS}
        s = {k: stats(v) for k, v in per.items()}
        payload[exp] = dict(seeds=[r["seed"] for r in rs], per_seed=per, stats=s)
        row = dict(exp=exp, n_seeds=len(rs))
        for k in KEYS:
            row[k + "_median"] = s[k].get("median", "")
            row[k + "_mean"] = s[k].get("mean", "")
            row[k + "_range"] = (f"{s[k].get('min')}~{s[k].get('max')}"
                                 if s[k].get("n") else "")
        rows.append(row)
        print(f"{exp}: seeds {[r['seed'] for r in rs]}")
        for k in KEYS:
            if s[k].get("n"):
                print(f"   {k:20s} median={s[k]['median']:<9} "
                      f"mean={s[k]['mean']:<9} range={s[k]['min']}~{s[k]['max']}")

    # exp8 factorial: per-cell JSONs first (parallel driver), then any combined file
    cell_dir = os.path.join(RES, "exp8cells")
    if os.path.isdir(cell_dir):
        recs = []
        for f in sorted(os.listdir(cell_dir)):
            if f.endswith(".json"):
                with open(os.path.join(cell_dir, f), encoding="utf-8") as fh:
                    recs.extend(json.load(fh))
        if recs:
            by_arm = {}
            for r in recs:
                by_arm.setdefault(r["arm"], []).append(r["rel_l2"])
            payload.setdefault("exp8_factorial", {})["cells"] = {
                a: stats(v) for a, v in sorted(by_arm.items())}
            print(f"\nexp8 factorial (parallel cells, {len(recs)} arm-records):")
            for a, v in sorted(by_arm.items()):
                print(f"   {a:10s} n={len(v):2d} median={st.median(v):.4f} "
                      f"mean={st.mean(v):.4f} min={min(v):.4f}")

    for p in sorted(glob.glob(os.path.join(RES, "exp8_factorial*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        recs = d["records"] if isinstance(d, dict) and "records" in d else d
        by_arm = {}
        for r in recs:
            by_arm.setdefault(r["arm"], []).append(r["rel_l2"])
        payload.setdefault("exp8_factorial", {})[os.path.basename(p)] = {
            a: stats(v) for a, v in sorted(by_arm.items())}
        print(f"\n{os.path.basename(p)} (2x2 factorial, median over grid x seeds):")
        for a, v in sorted(by_arm.items()):
            print(f"   {a:10s} median={st.median(v):.4f}  mean={st.mean(v):.4f}  n={len(v)}")

    with open(os.path.join(RES, "summary_protocol.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    hdr = ["exp", "n_seeds"] + [f"{k}_{s}" for k in KEYS for s in ("median", "mean", "range")]
    with open(os.path.join(RES, "summary_protocol.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(hdr) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(h, "")) for h in hdr) + "\n")
    print("\n[done] results/summary_protocol.{json,csv}")


if __name__ == "__main__":
    main()
