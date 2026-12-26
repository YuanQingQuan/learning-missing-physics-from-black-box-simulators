"""Exp 46: real FABEST LCF cyclic plasticity -- recover isotropic softening R(p).

Data: FABEST full package, Case 1, Exp_1_1H, 393 strain-controlled cycles
(For_FEM.csv: Strain, Stress, Cycle).  Material 42CrMo4+QT.

Prior: 1D J2 plasticity with Armstrong-Frederick kinematic hardening
    sigma = E (eps - eps_p)
    Xdot = C eps_p_dot - gamma X |eps_p_dot|
    yield: |sigma - X| = sy0            (NO isotropic softening)
Correction: isotropic softening variable R(p) with p = accumulated plastic strain
    yield: |sigma - X| = sy0 + R(p),   R(p) = -Q (1 - exp(-b p))
Q,b are identified from the measured stress-amplitude decay; the prior is Q=0.
Evaluation: stress-strain loop RMSE and stress amplitude at cycles 1/50/100/200/392.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "data", "plasticity", "04_Calibration_Set_Cases_1_2_3",
                    "Case_1_Strain_R-1", "Exp_1_1H")
E = 210000.0


def load_loop(every=10):
    d = pd.read_csv(os.path.join(CASE, "For_FEM.csv"))
    d = d.iloc[::every].reset_index(drop=True)
    return d["Strain (-)"].values.astype(float), d["Stress (MPa)"].values.astype(float), d["Cycle"].values.astype(int)


def simulate(eps, sy0, C, gam, Q=0.0, b=1.0, return_state=False):
    ep = 0.0; X = 0.0; p = 0.0
    sig = np.empty(len(eps))
    for i, e in enumerate(eps):
        st = E * (e - ep)
        R = -Q * (1.0 - np.exp(-b * p)) if Q else 0.0
        f = abs(st - X) - (sy0 + R)
        if f <= 0:
            sig[i] = st
            continue
        s = 1.0 if (st - X) >= 0 else -1.0
        lo, hi = 0.0, abs(st - X) / E + 1e-5
        # bracket the plastic increment (residual is decreasing in dgamma)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            Xn = (X + s * C * mid) / (1.0 + gam * mid)
            Rn = -Q * (1.0 - np.exp(-b * (p + mid))) if Q else 0.0
            res = s * (E * (e - ep - s * mid) - Xn) - (sy0 + Rn)
            if res > 0:
                lo = mid
            else:
                hi = mid
        dg = 0.5 * (lo + hi)
        ep += s * dg
        X = (X + s * C * dg) / (1.0 + gam * dg)
        p += dg
        sig[i] = E * (e - ep)
    if return_state:
        return sig, ep, X, p
    return sig


def fit_cycle1(eps, sig, cyc):
    m = cyc == 1

    def res(p):
        pred = simulate(eps[m], p[0], p[1], p[2])
        return (pred - sig[m]) / 300.0
    p0 = [600.0, 20000.0, 100.0]
    lb = [100.0, 500.0, 0.0]
    ub = [1000.0, 200000.0, 10000.0]
    out = least_squares(res, p0, bounds=(lb, ub), max_nfev=200)
    return out.x


def fit_softening(max_cycle=None):
    """Fit Q,b on the amplitude-decay curve.

    ``max_cycle`` is the last cycle allowed into the fit.  Pass 200 for the
    held-out protocol; pass None for the historical in-sample fit.  The
    plastic-strain grid p is built only from the included cycles, so a held-out
    cycle's measured stress amplitude never enters Q or b.
    """
    d = pd.read_csv(os.path.join(CASE, "amp_mean_values.csv"))
    if max_cycle is not None:
        d = d[d["Cycles"] <= int(max_cycle)].reset_index(drop=True)
    epsA = d.epsilon_A.values.astype(float)
    sA = d.sigma_A.values.astype(float)
    eps_p = np.maximum(epsA - sA / E, 1e-8)
    p = 2.0 * np.cumsum(eps_p)
    def fn(p, s0, Q, b):
        return s0 - Q * (1.0 - np.exp(-b * p))
    out = least_squares(lambda q: (fn(p, *q) - sA) / 100.0,
                        [sA[0], 300.0, 1.0], bounds=([0, 0, 1e-4], [2000, 2000, 100]))
    return out.x, p, sA


def eval_cycles(pred_prior, pred_learn, cyc, sig, cycles):
    rows = []
    for c in cycles:
        m = cyc == c
        if not m.any():
            continue
        prior = pred_prior[m]
        learn = pred_learn[m]
        obs = sig[m]
        rows.append(dict(cycle=int(c),
                         obs_amp=float(obs.max() - obs.min()),
                         prior_amp=float(prior.max() - prior.min()),
                         learn_amp=float(learn.max() - learn.min()),
                         prior_rmse=float(np.sqrt(np.mean((prior - obs) ** 2))),
                         learn_rmse=float(np.sqrt(np.mean((learn - obs) ** 2)))))
    return rows


if __name__ == "__main__":
    eps, sig, cyc = load_loop(every=10)
    sy0, C, gam = fit_cycle1(eps, sig, cyc)

    # Held-out protocol: Q,b see cycles 1--200 only; cycle 392 is scored once.
    (s0_h, Q_h, b_h), _, _ = fit_softening(max_cycle=200)
    # Historical in-sample protocol, kept for comparison and transparency.
    (s0_a, Q_a, b_a), _, _ = fit_softening(max_cycle=None)

    pred_prior = simulate(eps, sy0, C, gam, 0.0, 1.0)
    pred_held = simulate(eps, sy0, C, gam, Q_h, b_h)
    pred_all = simulate(eps, sy0, C, gam, Q_a, b_a)

    rows_held = eval_cycles(pred_prior, pred_held, cyc, sig, (1, 50, 100, 200, 392))
    rows_all = eval_cycles(pred_prior, pred_all, cyc, sig, (1, 50, 100, 200, 392))
    print("held-out fit (cycles 1-200):", dict(sy0=sy0, C=C, gamma=gam,
                                               s0=s0_h, Q=Q_h, b=b_h))
    for r in rows_held:
        print(json.dumps(r, ensure_ascii=False))
    print("in-sample fit (all cycles):", dict(s0=s0_a, Q=Q_a, b=b_a))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp46_fabest_plasticity.json"), "w") as f:
        json.dump(dict(
            protocol=("held_out: Q,b fitted on cycles 1-200, cycle 392 scored once; "
                      "in_sample: Q,b fitted on all cycles (historical, labelled)"),
            params_prior=dict(sy0=float(sy0), C=float(C), gamma=float(gam)),
            params_heldout=dict(s0=float(s0_h), Q=float(Q_h), b=float(b_h)),
            params_insample=dict(s0=float(s0_a), Q=float(Q_a), b=float(b_a)),
            cycles_heldout=rows_held,
            cycles_insample=rows_all), f, indent=2)
    print("wrote results/exp46_fabest_plasticity.json")
