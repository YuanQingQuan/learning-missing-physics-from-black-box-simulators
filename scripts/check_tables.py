"""Cross-check the paper's Table 2 against the artifacts.

The checker prefers the curated paper artifacts in ``paper_data/results/``,
then a fresh clean run in ``results/``, then the reference archive in
``reference/results/``.  It reports median [min,max] and a PASS/FAIL per arm;
the tolerance is 1% relative or 0.002 absolute.

Run: python scripts/check_tables.py
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
REF = os.path.join(ROOT, "reference", "results")
PAPER_DATA = os.path.join(ROOT, "paper_data", "results")
PAPER = os.path.join(ROOT, "reference", "paper_tables.json")


def _first(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def load(name):
    p = _first([os.path.join(PAPER_DATA, name), os.path.join(RES, name),
                os.path.join(REF, name)])
    if p is None:
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def matrix(exp):
    for base in (PAPER_DATA, RES, REF):
        paths = sorted(glob.glob(os.path.join(base, "matrix", f"{exp}_s*.json")))
        if paths:
            return [json.load(open(p, encoding="utf-8")) for p in paths]
    return None


def med(rows, key):
    v = [r[key] for r in rows
         if isinstance(r.get(key), (int, float)) and r[key] == r[key]]
    return (st.median(v), min(v), max(v), len(v)) if v else None


def ok(actual, paper):
    return actual is not None and abs(actual - paper) <= max(0.01 * abs(paper), 0.002)


def fmt(s):
    return "--" if s is None else f"{s[0]:.4g} [{s[1]:.3g},{s[2]:.3g}] n={s[3]}"


def main():
    paper = json.load(open(PAPER, encoding="utf-8"))["table2"]
    rows = []

    for exp in ("exp1", "exp2", "exp3", "exp4", "exp5"):
        recs = matrix(exp)
        if recs is None:
            rows.append((exp, "matrix", None, None, "MISSING"))
            continue
        for arm, key in (("base", "rel_l2_base"), ("bb", "rel_l2_blackbox"),
                         ("ours", "rel_l2_ours")):
            rows.append((exp, arm, med(recs, key), paper.get(exp, {}).get(arm), None))

    # exp9/exp10: the paper's pure-BB arm lives in the rebuttal artifact.
    reb = load("rebuttal_r6_pde_bb_baselines.json")
    for exp, bbkey in (("exp9", "ns2d_pure_bb"), ("exp10", "kolmogorov_pure_bb")):
        recs = load(f"{exp}.json")
        if recs is None:
            rows.append((exp, "ours", None, None, "MISSING"))
            continue
        for arm, key in (("base", "rel_l2_base"), ("ours", "rel_l2_ours")):
            rows.append((exp, arm, med(recs, key), paper.get(exp, {}).get(arm), None))
        bb = None
        if reb and bbkey in reb:
            vals = reb[bbkey]["rel_l2_all"]
            bb = (st.median(vals), min(vals), max(vals), len(vals))
        rows.append((exp, "bb", bb, paper.get(exp, {}).get("bb"), None))

    for exp in ("exp13", "exp15"):
        recs = load(f"{exp}.json")
        if recs is None:
            rows.append((exp, "ours", None, None, "MISSING"))
            continue
        for arm, key in (("base", "rel_l2_base"), ("bb", "rel_l2_bb"),
                         ("ours", "rel_l2_ours")):
            rows.append((exp, arm, med(recs, key), paper.get(exp, {}).get(arm), None))

    print(f"{'exp':6s} {'arm':5s} {'artifact':>28s} {'paper':>20s}  status")
    n_ok = n_fail = 0
    for exp, arm, actual, target, missing in rows:
        if missing:
            print(f"{exp:6s} {arm:5s} {'MISSING':>28s} {'':>20s}  {missing}")
            continue
        if target is None:
            print(f"{exp:6s} {arm:5s} {fmt(actual):>28s} {'not in Table 2':>20s}  SKIP")
            continue
        target_med = target[0] if isinstance(target, (list, tuple)) else target
        status = "OK" if ok(actual[0] if actual else None, target_med) else "FAIL"
        n_ok += status == "OK"
        n_fail += status == "FAIL"
        print(f"{exp:6s} {arm:5s} {fmt(actual):>28s} {target_med!s:>20s}  {status}")
    print(f"\n{n_ok} OK, {n_fail} FAIL")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
