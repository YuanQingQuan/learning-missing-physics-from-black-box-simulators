"""Exp 47: all FABEST calibration cases -- global evolution laws.

Case 1: strain-controlled R=-1, cyclic softening sigma_A(N).
Case 2: strain-controlled mean 0.5%, mean-stress relaxation sigma_M(N) -> negative.
Case 3: stress-controlled R=-0.5, ratcheting epsilon_M(N) grows.

Each case gets a global law across experiments + leave-one-experiment-out (LOO)
prediction, compared with a constant (no-evolution) baseline.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data", "plasticity", "04_Calibration_Set_Cases_1_2_3")


def load_case(case):
    out = []
    for f in sorted(glob.glob(os.path.join(BASE, case, "*", "amp_mean_values.csv"))):
        d = pd.read_csv(f)
        d = d[d.Cycles >= 0]
        if len(d) < 10:
            continue
        out.append(dict(name=os.path.basename(os.path.dirname(f)),
                        N=d.Cycles.values.astype(float),
                        epsA=float(d.epsilon_A.median()),
                        epsM=float(d.epsilon_M.median()),
                        sA=d.sigma_A.values.astype(float),
                        sM=d.sigma_M.values.astype(float),
                        eM=d.epsilon_M.values.astype(float)))
    return out


def fit_global(rows, case):
    if case == "Case_1_Strain_R-1":
        def fn(p, r):
            s0 = p[0] + p[1] * r["epsA"]; sinf = p[2] + p[3] * r["epsA"]
            return sinf + (s0 - sinf) * np.exp(-r["N"] / p[4])
        p0 = [1100, 0, 600, 0, 300]; lb = [0, -1e5, 0, -1e5, 1]; ub = [3000, 1e5, 3000, 1e5, 1e6]
        y = "sA"
    elif case == "Case_2_Strain_Mean_0.5pct":
        def fn(p, r):
            m = p[0] + p[1] * r["epsA"]
            return -m * (1.0 - np.exp(-r["N"] / p[2]))
        p0 = [100, 0, 300]; lb = [0, -1e5, 1]; ub = [1000, 1e5, 1e6]
        y = "sM"
    else:
        def fn(p, r):
            rate = p[1] + p[2] * r["sA"][0]
            return p[0] + rate * r["N"] ** p[3]
        p0 = [0.005, 1e-5, 0, 1.0]; lb = [0, -1e-2, -1e-4, 0.2]; ub = [0.05, 1e-2, 1e-4, 1.5]
        y = "eM"

    def res(p):
        out = []
        for r in rows:
            out.append((fn(p, r) - r[y]) / max(np.std(r[y]), 1e-9))
        return np.concatenate(out)
    fit = least_squares(res, p0, bounds=(lb, ub), max_nfev=600)
    return fn, fit.x, y


def run(case):
    rows = load_case(case)
    fn, p, y = fit_global(rows, case)
    loo = []
    for i, r in enumerate(rows):
        train = [x for j, x in enumerate(rows) if j != i]
        fn2, p2, _ = fit_global(train, case)
        pred = fn2(p2, r)
        obs = r[y]
        rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
        rel = float(np.sqrt(np.mean(((pred - obs) / np.maximum(np.abs(obs), 1e-6)) ** 2)))
        const = np.full_like(obs, obs[0])
        const_rmse = float(np.sqrt(np.mean((const - obs) ** 2)))
        loo.append(dict(name=r["name"], rmse=rmse, rel=rel, const_rmse=const_rmse))
    print(case, "n", len(rows), "params", np.round(p, 6).tolist())
    for x in loo:
        print(" ", x["name"], "rmse", round(x["rmse"], 5), "rel", round(x["rel"], 4), "const", round(x["const_rmse"], 4))
    return dict(case=case, params=[float(v) for v in p], rows=loo,
                mean_rmse=float(np.mean([x["rmse"] for x in loo])),
                mean_rel=float(np.mean([x["rel"] for x in loo])),
                mean_const=float(np.mean([x["const_rmse"] for x in loo])))


if __name__ == "__main__":
    out = []
    for case in ("Case_1_Strain_R-1", "Case_2_Strain_Mean_0.5pct", "Case_3_Stress_R-0.5"):
        out.append(run(case))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp47_fabest_cases.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote results/exp47_fabest_cases.json")
