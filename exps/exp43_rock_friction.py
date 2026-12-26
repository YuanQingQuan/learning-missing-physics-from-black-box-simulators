"""Exp 43: real rock-friction hold tests -- which state evolution law?

Data: Zenodo 5596453 (Hold_series2), triaxial hold-slide experiments.
Columns: sigma_n (MPa), time (s), x_servo (um), tau (MPa), slip (um), junk.
Three holds at load-point velocity ~0, durations 100 / 316 / 1000 s.

Prior: rate-and-state friction
    mu = mu0 + a ln(v/v0) + b ln(theta v0 / Dc)
    tau = sigma_n * mu,  dtau/dt = -k v  (load point fixed during hold)
State law A (aging):  dtheta/dt = 1 - v theta / Dc
State law B (slip):   dtheta/dt = -(v theta / Dc) ln(v theta / Dc)
We fit (a,b,Dc,k,mu0) to holds 1-2 and test on hold 3, then swap.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V0 = 0.3162  # um/s, background load-point velocity


def load_holds():
    d = pd.read_csv(os.path.join(ROOT, "data", "rock_friction", "data2", "holds_full.txt"),
                    sep=r"\s+", header=None)
    d.columns = ["sig_n", "t", "x", "tau", "slip", "junk"]
    segs = [(17237, 21752), (50223, 64470), (92937, 137969)]
    holds = []
    for a, b in segs:
        s = d.iloc[a:b].copy()
        s = s.iloc[::20]  # ~0.44 s
        holds.append(s.reset_index(drop=True))
    return holds


def simulate(p, hold, law, dt=0.1):
    a, b, Dc, delta = p
    k = 0.065
    mu0 = 0.784
    sig = hold.sig_n.values
    t = hold.t.values
    tau = np.empty(len(t)); th = np.empty(len(t))
    tau[0] = hold.tau.values[0]
    th[0] = (Dc / V0) * np.exp(delta)
    for i in range(1, len(t)):
        nsub = max(1, int(round((t[i] - t[i - 1]) / dt)))
        h = (t[i] - t[i - 1]) / nsub
        for _ in range(nsub):
            mu = tau[i - 1] / sig[i - 1]
            arg = (mu - mu0 - b * np.log(max(th[i - 1] * V0 / Dc, 1e-12))) / a
            v = V0 * np.exp(np.clip(arg, -20, 20))
            v = np.clip(v, 1e-6, 50.0)
            if law == "aging":
                dth = 1.0 - v * th[i - 1] / Dc
            else:
                z = max(v * th[i - 1] / Dc, 1e-12)
                dth = -(v * th[i - 1] / Dc) * np.log(z)
            tau[i - 1] = tau[i - 1] - k * v * h
            th[i - 1] = max(th[i - 1] + dth * h, 1e-12)
        tau[i] = tau[i - 1]; th[i] = th[i - 1]
    return tau


def fit(holds, law, train_idx=(0, 1), test_idx=2):
    def resid(p):
        out = []
        for i in train_idx:
            h = holds[i]
            pred = simulate(p, h, law)
            out.append((pred - h.tau.values) / 2.0)
        return np.concatenate(out)
    p0 = np.array([0.01, 0.015, 4.0, 0.0])
    lb = np.array([1e-4, 1e-4, 0.5, -3.0])
    ub = np.array([0.1, 0.1, 30.0, 3.0])
    r = least_squares(resid, p0, bounds=(lb, ub), max_nfev=400, verbose=0)
    p = r.x
    tr = float(np.sqrt(np.mean(resid(p) ** 2)))
    h = holds[test_idx]
    pred = simulate(p, h, law)
    te = float(np.sqrt(np.mean((pred - h.tau.values) ** 2)))
    return dict(law=law, params=[float(x) for x in p], train_rmse=tr, test_rmse=te,
                test_tau0=float(h.tau.values[0]), test_tau_end=float(h.tau.values[-1]),
                test_pred_end=float(pred[-1]))


if __name__ == "__main__":
    holds = load_holds()
    print("holds:", [(len(h), float(h.t.iloc[-1] - h.t.iloc[0])) for h in holds])
    rows = []
    for law in ("aging", "slip"):
        rows.append(fit(holds, law))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp43_rock_friction.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("wrote results/exp43_rock_friction.json")
