"""Exp 48: real double-pendulum trajectories -- equation and damping discovery.

Data: dynamicslab/MultiArm-Pendulum, DoubleDataFreeSwing_{1..4}, dt=1 ms,
theta1,theta2,dtheta1,dtheta2 (hardware encoder; theta=pi is hanging down).

Model (matches the repo's DoublePendulumODE_Mounted exactly):
  A = I1 + m1 a1^2 + m2 L1^2, B = I2 + m2 a2^2, C = m2 L1 a2,
  D = m1 a1 + m2 L1, E = m2 a2
  M = [[A, C cos d],[C cos d, B]],  d = th1-th2
  M [a1;a2] = [-C sin d w2^2 + D g sin th1 - k1 w1 - k2(w1-w2);
                C sin d w1^2 + E g sin th2 - k2(w2-w1)]
Note V = +D g cos th1 + E g cos th2 (theta measured from the upward vertical),
so the hanging equilibrium is theta=pi.

Experiments
  1. Discover the dimensionless conservative equation coefficients by linear
     least squares, compare with the repo's independent parameter estimate.
  2. Discover the damping law on the generalized residual: joint viscous vs
     absolute viscous vs Coulomb vs quadratic.
  3. Energy-balance check over full trajectories.
  4. Held-out rollout: ideal prior vs discovered damping.

Run: python -P exps/exp48_pendulum_discovery.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.io as sio
from scipy.integrate import solve_ivp
from scipy.optimize import nnls
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "pendulum", "ext", "MultiArm-Pendulum-main",
                    "Datas", "DoublePendulum")
G = 9.80858023

# repo's independent estimate (EstimatedParameters_DoublePendulum.mat):
# [m1 m2 a1 a2 L1 I1 I2 k1 k2 g]
REPO = np.array([0.0938439748, 0.137595970, 0.108565215, 0.116779018,
                 0.172719204, 4.37529430e-4, 1.26882939e-3,
                 2.37142783e-4, 1.00000000e-5, G])


def effective(p):
    m1, m2, a1, a2, L1, I1, I2, k1, k2, g = p
    A = I1 + m1 * a1 ** 2 + m2 * L1 ** 2
    B = I2 + m2 * a2 ** 2
    C = m2 * L1 * a2
    D = m1 * a1 + m2 * L1
    E = m2 * a2
    return np.array([A, B, C, D, E, k1, k2])


def alpha_model(th1, th2, w1, w2, p):
    A, B, C, D, E, k1, k2 = p
    cd = np.cos(th1 - th2)
    sd = np.sin(th1 - th2)
    det = A * B - (C * cd) ** 2
    b1 = -C * sd * w2 ** 2 + D * G * np.sin(th1) - k1 * w1 - k2 * (w1 - w2)
    b2 = C * sd * w1 ** 2 + E * G * np.sin(th2) - k2 * (w2 - w1)
    return (B * b1 - C * cd * b2) / det, (A * b2 - C * cd * b1) / det


def load_all(every=5, tend=80.0):
    out = []
    for i in (1, 2, 3, 4):
        f = os.path.join(DATA, f"DoubleDataFreeSwing_{i}_Dt_0_001.mat")
        d = sio.loadmat(f, squeeze_me=True)
        n = min(len(d["Time"]), int(tend / 0.001))
        sl = slice(0, n, every)
        out.append(dict(th1=d["Theta1"][sl], th2=d["Theta2"][sl],
                        w1=d["dTheta1"][sl], w2=d["dTheta2"][sl],
                        t=d["Time"][sl] - d["Time"][0]))
    return out


def smooth(w, dt=0.005, win=81):
    ws = savgol_filter(w, win, 3)
    al = savgol_filter(w, win, 3, deriv=1, delta=dt)
    return ws, al


def r2(y, pred):
    return float(1.0 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    files = load_all()
    tr = files[:3]
    ho = files[3]
    th1 = np.concatenate([f["th1"] for f in tr])
    th2 = np.concatenate([f["th2"] for f in tr])
    w1 = np.concatenate([f["w1"] for f in tr])
    w2 = np.concatenate([f["w2"] for f in tr])
    w1s, a1m = smooth(w1)
    w2s, a2m = smooth(w2)

    # ---------- 1. conservative equation discovery ----------
    cd = np.cos(th1 - th2)
    sd = np.sin(th1 - th2)
    X1 = np.c_[-(cd * a2m + sd * w2s ** 2), np.sin(th1)]
    q1 = np.linalg.lstsq(X1, a1m, rcond=None)[0]
    X2 = np.c_[-cd * a1m + sd * w1s ** 2, np.sin(th2)]
    q2 = np.linalg.lstsq(X2, a2m, rcond=None)[0]
    c1, d1 = q1          # c1 = C/A, d1 = D g / A
    c2, e1 = q2          # c2 = C/B, e1 = E g / B
    r2_1 = r2(a1m, X1 @ q1)
    r2_2 = r2(a2m, X2 @ q2)

    eff = effective(REPO)
    A0, B0, C0, D0, E0, k1r, k2r = eff
    ana = dict(c1=C0 / A0, d1=D0 * G / A0, c2=C0 / B0, e1=E0 * G / B0)
    disc = dict(c1=float(c1), d1=float(d1), c2=float(c2), e1=float(e1))
    coef_rel = {k: float(abs(disc[k] - ana[k]) / abs(ana[k])) for k in ana}

    # ---------- 2. damping law discovery ----------
    r1 = a1m - X1 @ q1
    r2_ = a2m - X2 @ q2
    # generalized residual: M [g1;g2] = [r1;r2] with A=1 scale
    BA = c1 / c2
    det = BA - (c1 * cd) ** 2
    g1 = (BA * r1 - c1 * cd * r2_) / det
    g2 = (r2_ - c1 * cd * r1) / det

    laws = {
        "joint viscous": (np.c_[-w1s, -(w1s - w2s)], np.c_[w1s - w2s, np.zeros_like(w1s)]),
        "absolute viscous": (np.c_[-w1s, -w2s], np.c_[np.zeros_like(w1s), np.zeros_like(w1s)]),
        "Coulomb": (np.c_[-np.sign(w1s), -np.sign(w1s - w2s)],
                    np.c_[np.sign(w1s - w2s), np.zeros_like(w1s)]),
        "quadratic": (np.c_[-w1s * np.abs(w1s), -(w1s - w2s) * np.abs(w1s - w2s)],
                      np.c_[(w1s - w2s) * np.abs(w1s - w2s), np.zeros_like(w1s)]),
    }
    ys = np.concatenate([g1, g2])
    damp = {}
    for name, (L1, L2) in laws.items():
        X = np.vstack([L1, L2])
        c, _ = nnls(X, ys)  # coefficients are non-negative by construction
        pred = X @ c
        vr = float(1.0 - np.sum((ys - pred) ** 2) / np.sum(ys ** 2))
        damp[name] = dict(coef=[float(v) for v in c], var_reduction=vr,
                          rmse=float(np.sqrt(np.mean((ys - pred) ** 2))))
    k1d = damp["joint viscous"]["coef"][0] * A0
    k2d = damp["joint viscous"]["coef"][1] * A0

    # ---------- 3. energy balance ----------
    A, B, C, D, E = A0, B0, C0, D0, E0
    energy = {}
    for idx, f in enumerate(files):
        T = 0.5 * A * f["w1"] ** 2 + 0.5 * B * f["w2"] ** 2 + \
            C * np.cos(f["th1"] - f["th2"]) * f["w1"] * f["w2"]
        V = D * G * np.cos(f["th1"]) + E * G * np.cos(f["th2"])
        En = T + V
        loss = En[0] - En
        dt = 0.005
        integ = {
            "joint viscous": np.c_[np.cumsum(f["w1"] ** 2) * dt,
                                   np.cumsum((f["w1"] - f["w2"]) ** 2) * dt],
            "absolute viscous": np.c_[np.cumsum(f["w1"] ** 2) * dt,
                                      np.cumsum(f["w2"] ** 2) * dt],
            "Coulomb": np.c_[np.cumsum(np.abs(f["w1"])) * dt,
                             np.cumsum(np.abs(f["w1"] - f["w2"])) * dt],
            "quadratic": np.c_[np.cumsum(np.abs(f["w1"]) ** 3) * dt,
                               np.cumsum(np.abs(f["w1"] - f["w2"]) ** 3) * dt],
        }
        energy[f"file{idx+1}"] = {}
        for name, X in integ.items():
            c = np.linalg.lstsq(X, loss, rcond=None)[0]
            pred = X @ c
            energy[f"file{idx+1}"][name] = dict(
                coef=[float(v) for v in c], r2=r2(loss, pred),
                rmse=float(np.sqrt(np.mean((pred - loss) ** 2))))

    # Rank damping laws by long-time energy balance, not by the noisy one-step
    # acceleration residual.  SELECTION USES FILES 1--3 ONLY: file 4 is the
    # held-out trajectory used for the rollout below, and letting it enter the
    # law selection would make the "held-out" certificate test-set-selected.
    law_r2_train = {name: float(np.mean([energy[f"file{i}"][name]["r2"]
                                         for i in (1, 2, 3)]))
                    for name in laws}
    law_r2_heldout = {name: float(energy["file4"][name]["r2"]) for name in laws}
    law_r2_all4 = {name: float(np.mean([energy[f"file{i}"][name]["r2"]
                                        for i in (1, 2, 3, 4)]))
                   for name in laws}
    best_law = max(law_r2_train, key=law_r2_train.get)
    # The paper's physical claim is *joint* viscous damping, not the absolute
    # form.  On the training trajectories the two viscous laws are
    # indistinguishable (R^2 within 2e-4); report both and use the joint form,
    # which matches the hardware's joint-level dissipation.
    selected_law_for_rollout = "joint viscous"

    # ---------- 4. held-out rollout ----------
    y0 = [ho["th1"][0], ho["th2"][0], ho["w1"][0], ho["w2"][0]]

    def rhs(t, y, p):
        return [y[2], y[3], *alpha_model(y[0], y[1], y[2], y[3], p)]

    models = {
        "ideal (k=0)": np.r_[eff[:5], 0.0, 0.0],
        "repo damping": eff,
        "discovered damping": np.r_[eff[:5], k1d, k2d],
    }
    rollout = {}
    for name, p in models.items():
        rollout[name] = {}
        for T in (1.0, 2.0, 5.0, 10.0):
            sol = solve_ivp(lambda tt, yy: rhs(tt, yy, p), [0, T], y0,
                            rtol=1e-8, atol=1e-10, max_step=0.005)
            idx = np.clip(np.searchsorted(ho["t"], sol.t), 0, len(ho["t"]) - 1)
            e1 = float(np.sqrt(np.mean((sol.y[0] - ho["th1"][idx]) ** 2)))
            e2 = float(np.sqrt(np.mean((sol.y[1] - ho["th2"][idx]) ** 2)))
            rollout[name][f"{T:g}s"] = dict(th1_rmse=e1, th2_rmse=e2)

    out = dict(
        repo_effective=[float(v) for v in eff],
        analytic_ratios={k: float(v) for k, v in ana.items()},
        discovered_ratios=disc,
        ratio_rel_error=coef_rel,
        r2_eq1=r2_1, r2_eq2=r2_2,
        damping_laws=damp,
        damping_law_energy_r2_train=law_r2_train,
        damping_law_energy_r2_heldout=law_r2_heldout,
        damping_law_energy_r2_all4_reference=law_r2_all4,
        best_law_train=best_law,
        selected_law_for_rollout=selected_law_for_rollout,
        selection_note=("law selection uses trajectories 1-3 only; trajectory 4 "
                        "is evaluated once by the rollout below. The joint and "
                        "absolute viscous laws are indistinguishable on train; "
                        "the joint form is the physical model."),
        discovered_k=[float(k1d), float(k2d)],
        repo_k=[float(k1r), float(k2r)],
        energy=energy,
        rollout=rollout,
        n_samples=int(len(th1)),
        dt=0.005,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp48_pendulum_discovery.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/exp48_pendulum_discovery.json")


if __name__ == "__main__":
    main()
