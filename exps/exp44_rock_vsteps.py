"""Exp 44: real rock-friction velocity-step tests -- aging vs slip state law.

Zenodo 5596453, data-vsteps.  Each file is a single velocity step v1 -> v2.
Columns: sigma_n(MPa), time(s), x_servo(um), tau(MPa), slip(um), junk.
Model:
    mu = mu0 + a ln(v/v0) + b ln(theta v0/Dc)
    dtau/dt = k (v_load - v),   k = 0.065 MPa/um
    aging: dtheta/dt = 1 - v theta/Dc
    slip : dtheta/dt = -(v theta/Dc) ln(v theta/Dc)
Fit (a,b,Dc) on the post-step relaxation; compare RMSE on held-out steps.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 0.065


def load_step(name):
    d = pd.read_csv(os.path.join(ROOT, "data", "rock_friction", "data", name + ".txt"),
                    sep=r"\s+", skiprows=1, header=None)
    d.columns = ["sig_n", "t", "x", "tau", "slip", "junk"]
    c = open(os.path.join(ROOT, "data", "rock_friction", "data", name + ".cpts")).read().split()
    start, v1, v2 = int(c[4]), float(c[5]), float(c[6])
    return d, start, v1, v2


def simulate(p, d, start, v1, v2, law, npost=40000, every=20):
    a, b, Dc = p
    s = d.iloc[start:start + npost:every].copy()
    sig = float(d.sig_n.iloc[start])
    tau = np.empty(len(s)); th = np.empty(len(s))
    tau[0] = float(d.tau.iloc[start])
    th[0] = Dc / v1
    mu0 = tau[0] / sig
    t = s.t.values
    for i in range(1, len(t)):
        nsub = max(1, int(round((t[i] - t[i - 1]) / 0.05)))
        h = (t[i] - t[i - 1]) / nsub
        for _ in range(nsub):
            mu = tau[i - 1] / sig
            arg = (mu - mu0 - b * np.log(max(th[i - 1] * v1 / Dc, 1e-12))) / a
            v = v1 * np.exp(np.clip(arg, -20, 20))
            v = np.clip(v, 1e-6, 100.0)
            if law == "aging":
                dth = 1.0 - v * th[i - 1] / Dc
            else:
                z = max(v * th[i - 1] / Dc, 1e-12)
                dth = -(v * th[i - 1] / Dc) * np.log(z)
            tau[i - 1] = tau[i - 1] + K * (v2 - v) * h
            th[i - 1] = max(th[i - 1] + dth * h, 1e-12)
        tau[i] = tau[i - 1]; th[i] = th[i - 1]
    return s.tau.values, tau


def fit_step(d, start, v1, v2, law):
    def resid(p):
        obs, pred = simulate(p, d, start, v1, v2, law)
        return (pred - obs) / 2.0
    p0 = np.array([0.012, 0.016, 2.0])
    lb = np.array([1e-4, 1e-4, 0.05])
    ub = np.array([0.2, 0.2, 50.0])
    r = least_squares(resid, p0, bounds=(lb, ub), max_nfev=300)
    obs, pred = simulate(r.x, d, start, v1, v2, law)
    return dict(law=law, params=[float(x) for x in r.x],
                rmse=float(np.sqrt(np.mean((pred - obs) ** 2))),
                obs0=float(obs[0]), obs_end=float(obs[-1]),
                pred_end=float(pred[-1]))


if __name__ == "__main__":
    rows = []
    for name in ("fr334_vsteps1", "fr334_vsteps2", "fr334_vsteps9", "fr334_vsteps10"):
        d, start, v1, v2 = load_step(name)
        for law in ("aging", "slip"):
            r = fit_step(d, start, v1, v2, law)
            r.update(step=name, v1=v1, v2=v2)
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp44_rock_vsteps.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("wrote results/exp44_rock_vsteps.json")
