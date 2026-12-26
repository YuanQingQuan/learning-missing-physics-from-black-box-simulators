"""Exp 45: real FABEST LCF cyclic softening -- global evolution law.

Data: FABEST LCF update (Zenodo 21420213), Case 1 R=-1, 7 strain-controlled
experiments with different strain amplitudes.  Each CSV gives per-cycle
sigma_A, sigma_M, epsilon_A, epsilon_M, plastic work.

Model (cyclic softening saturation):
    sigma_A(N) = s_inf + (s0 - s_inf) * exp(-N / tau)
Global law: s_inf = a0 + a1*eps_A, s0 = b0 + b1*eps_A, tau shared.
Baselines: constant sigma_A(0) (no softening), per-experiment fit (oracle).
Leave-one-experiment-out prediction is reported.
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
BASE = os.path.join(ROOT, "data", "plasticity", "DataFABEST_LCF_ZENODO_update_17072026")


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(BASE, "**", "amp_mean_values.csv"), recursive=True)):
        d = pd.read_csv(f)
        d = d[d.Cycles >= 0].copy()
        eps = float(d.epsilon_A.median())
        rows.append(dict(name=os.path.basename(os.path.dirname(f)), eps=eps,
                         N=d.Cycles.values.astype(float),
                         sA=d.sigma_A.values.astype(float),
                         sM=d.sigma_M.values.astype(float),
                         Wp=d.plastic_work.values.astype(float)))
    return rows


def curve(p, N):
    s0, sinf, tau = p
    return sinf + (s0 - sinf) * np.exp(-N / tau)


def fit_one(r):
    def res(p):
        return (curve(p, r["N"]) - r["sA"]) / r["sA"][0]
    p0 = [r["sA"][0], r["sA"][-1], max(10.0, r["N"][-1] / 3)]
    out = least_squares(res, p0, bounds=([0, 0, 1], [3000, 3000, 1e6]), max_nfev=300)
    pred = curve(out.x, r["N"])
    return out.x, float(np.sqrt(np.mean((pred - r["sA"]) ** 2)))


def global_fit(train, holdout):
    # parameters: a0,a1 (s_inf), b0,b1 (s0), tau
    def unpack(p, eps):
        a0, a1, b0, b1, tau = p
        return b0 + b1 * eps, a0 + a1 * eps, tau
    def res(p):
        out = []
        for r in train:
            s0, sinf, tau = unpack(p, r["eps"])
            out.append((curve([s0, sinf, tau], r["N"]) - r["sA"]) / r["sA"][0])
        return np.concatenate(out)
    p0 = [560, 0.0, 1100, 0.0, 300.0]
    lb = [300, -1e5, 500, -1e5, 5]
    ub = [900, 1e5, 2000, 1e5, 1e5]
    out = least_squares(res, p0, bounds=(lb, ub), max_nfev=500)
    s0, sinf, tau = unpack(out.x, holdout["eps"])
    pred = curve([s0, sinf, tau], holdout["N"])
    rmse = float(np.sqrt(np.mean((pred - holdout["sA"]) ** 2)))
    rel = float(np.sqrt(np.mean(((pred - holdout["sA"]) / holdout["sA"]) ** 2)))
    return out.x, rmse, rel, pred


if __name__ == "__main__":
    rows = load()
    print("experiments:", [(r["name"], round(r["eps"], 5), len(r["N"]), round(r["sA"][0], 1), round(r["sA"][-1], 1)) for r in rows])
    per = []
    for r in rows:
        p, rmse = fit_one(r)
        per.append(dict(name=r["name"], eps=r["eps"], s0=float(p[0]), sinf=float(p[1]),
                        tau=float(p[2]), rmse=rmse))
    # leave-one-out global fits
    loo = []
    for i, r in enumerate(rows):
        train = [x for j, x in enumerate(rows) if j != i]
        p, rmse, rel, pred = global_fit(train, r)
        const = np.full_like(r["sA"], r["sA"][0])
        const_rmse = float(np.sqrt(np.mean((const - r["sA"]) ** 2)))
        loo.append(dict(name=r["name"], eps=r["eps"], global_rmse=rmse, global_rel=rel,
                        const_rmse=const_rmse, per_rmse=per[i]["rmse"],
                        pred_end=float(pred[-1]), obs_end=float(r["sA"][-1])))
        print(json.dumps(loo[-1], ensure_ascii=False))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp45_fabest_softening.json"), "w") as f:
        json.dump(dict(per_experiment=per, leave_one_out=loo), f, indent=2)
    print("wrote results/exp45_fabest_softening.json")
