"""Merge per-seed exp22 outputs and print the paper-ready table."""
from __future__ import annotations
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
folds = ("error", "recovered", "reinjection")


def med(xs):
    return float(np.median(xs))


def main():
    rows = []
    for s in range(10):
        p = os.path.join(RES, f"exp22_s{s}.json")
        if os.path.exists(p):
            rows.extend(json.load(open(p)))
    if not rows:
        raise SystemExit("no per-seed files")
    out = dict(n_seeds=len(rows), rows=rows)

    summary = {}
    for split in ("rel_l2_test", "rel_l2_heldout"):
        summary[split] = {k: [r[split][k] for r in rows] for k in rows[0][split]}
        for k, v in list(summary[split].items()):
            summary[split][k + "_median"] = med(v)
    rec = {}
    for tag in ("A", "B"):
        for name in ("k", "Cmq"):
            v = [r["recovered"][tag][name] for r in rows]
            rec[f"{tag}_{name}"] = v
            rec[f"{tag}_{name}_median"] = med(v)
    summary["recovered"] = rec
    summary["reinj"] = {tag: med([r["reinjection"][tag]["rel_l2"] for r in rows])
                        for tag in ("A", "B")}
    summary["zeta"] = {k: [r["certificate"][k].get("zeta") for r in rows]
                       for k in ("ref", "base", "reinjA")}
    out["summary"] = summary
    with open(os.path.join(RES, "exp22_aircraft.json"), "w") as f:
        json.dump(out, f, indent=2)

    t, h = summary["rel_l2_test"], summary["rel_l2_heldout"]
    print(f"seeds: {len(rows)}   H=300 (30 s)   held-out H=150 (15 s)")
    print(f"test      base {t['base']} | bb {t['blackbox']} | ours {t['ours']}")
    print(f"          medians base {t['base_median']:.4f} bb {t['blackbox_median']:.4f} "
          f"ours {t['ours_median']:.4f}")
    print(f"held-out  base {h['base']} | bb {h['blackbox']} | ours {h['ours']}")
    print(f"          medians base {h['base_median']:.4f} bb {h['blackbox_median']:.4f} "
          f"ours {h['ours_median']:.4f}")
    print(f"k  true {0.055}: A {rec['A_k']} B {rec['B_k']}")
    print(f"Cmq true -11.0: A {rec['A_Cmq']} B {rec['B_Cmq']}")
    print(f"reinj median A {summary['reinj']['A']:.4f} B {summary['reinj']['B']:.4f}")
    print(f"zeta ref {summary['zeta']['ref']} base {summary['zeta']['base']} "
          f"reinjA {summary['zeta']['reinjA']}")


if __name__ == "__main__":
    main()
