"""Exp 38: discovery of a missing mechanism OUTSIDE a fixed polynomial library.

True system: damped pendulum with a non-polynomial damping term
    dtheta/dt = omega
    domega/dt = -g sin(theta) - c * phi(omega),   phi in {sin, tanh}
Prior: undamped pendulum.  The model defect is identified on held-out states.
We compare:
  (a) fixed degree-2 polynomial library (cannot represent phi exactly),
  (b) oracle library = polynomial + true primitive,
  (c) greedy residual-triggered library expansion from a generic primitive pool.
The greedy step never sees the true label; it only minimizes validation defect error.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import FrozenSim, eval_rollout, rel_l2, set_seed
from dmech.defect import separate_defect
from dmech.systems import G, make_pendulum, rk4_step, reference_trajectory
from dmech.symbolic import distill_data, poly_library

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 0.05


def true_f(kind, c):
    def f(y):
        phi = math.sin if kind == "sin" else math.tanh
        return np.array([y[1], -G * math.sin(y[0]) - c * phi(y[1])])
    return f


POOL = {
    "sin(om)": (lambda X: np.sin(X[:, 1]), lambda th, om: torch.sin(om)),
    "tanh(om)": (lambda X: np.tanh(X[:, 1]), lambda th, om: torch.tanh(om)),
    "cos(om)": (lambda X: np.cos(X[:, 1]), lambda th, om: torch.cos(om)),
    "exp(-om^2)": (lambda X: np.exp(-X[:, 1] ** 2), lambda th, om: torch.exp(-om ** 2)),
    "1/(1+om^2)": (lambda X: 1.0 / (1.0 + X[:, 1] ** 2), lambda th, om: 1.0 / (1.0 + om ** 2)),
    "abs(om)": (lambda X: np.abs(X[:, 1]), lambda th, om: om.abs()),
    "om^3": (lambda X: X[:, 1] ** 3, lambda th, om: om ** 3),
    "sin(th)": (lambda X: np.sin(X[:, 0]), lambda th, om: torch.sin(th)),
}


def fit_extra(trainX, trainD, valX, valD, extra, names=("th", "om"), degree=2):
    syms = distill_data(trainX, trainD, degree=degree, names=list(names), extra=extra,
                        tol=0.02, lam=0.02, max_terms=7)
    Theta, labels = poly_library(valX, degree, names=list(names), extra=extra)
    pred = np.zeros_like(valD)
    for j in range(valD.shape[1]):
        co = syms[j]["coeffs"]
        w = np.array([co.get(l, 0.0) for l in labels])
        pred[:, j] = Theta @ w
    rel = np.linalg.norm(pred - valD, axis=0) / np.maximum(
        np.linalg.norm(valD, axis=0), 1e-12)
    return float(rel[1]), float(rel[0]), syms, labels


def make_torch_defect(syms, labels):
    co = [syms[j]["coeffs"] for j in range(2)]
    def g(s):
        th, om = s[..., 0], s[..., 1]
        out = []
        for j in range(2):
            acc = torch.zeros_like(th)
            for lab in labels:
                c = co[j].get(lab, 0.0)
                if abs(c) < 1e-6:
                    continue
                if lab == "1":
                    v = torch.ones_like(th)
                elif lab in POOL:
                    v = POOL[lab][1](th, om)
                else:
                    v = torch.ones_like(th)
                    for fac in lab.split("*"):
                        if fac == "th":
                            v = v * th
                        elif fac == "om":
                            v = v * om
                        else:
                            raise KeyError(lab)
                acc = acc + c * v
            out.append(acc)
        return torch.stack(out, -1)
    return g


def run_seed(kind, seed, quick=False):
    set_seed(seed)
    c_true = 0.45
    f_np = true_f(kind, c_true)
    rst = np.random.default_rng(seed)
    x0 = rst.uniform([-2.5, -3.0], [2.5, 3.0], size=(32, 2))
    X = reference_trajectory(f_np, x0, DT, 500 if quick else 700)
    Xtr, Xva, Xte = X[:20], X[20:28], X[28:]
    sim = make_pendulum(DT)[1]
    sim_half = make_pendulum(DT / 2.0)[1]
    g_phys, D1, D2 = separate_defect(sim, sim_half, torch.tensor(Xtr), DT)
    _, _, g_va = separate_defect(sim, sim_half, torch.tensor(Xva), DT)
    trX = Xtr[:, :-1].reshape(-1, 2).numpy()
    trD = g_phys.reshape(-1, 2).numpy()
    vaX = Xva[:, :-1].reshape(-1, 2).numpy()
    vaD = g_va.reshape(-1, 2).numpy()

    true_label = f"{kind}(om)"
    # fixed polynomial
    rel_fix, rel_fix_th, sym_fix, lab_fix = fit_extra(trX, trD, vaX, vaD, {})
    # oracle
    rel_or, rel_or_th, sym_or, lab_or = fit_extra(
        trX, trD, vaX, vaD, {true_label: POOL[true_label][0]})
    # greedy expansion
    selected = {}
    trace = []
    best_rel = rel_fix
    for _ in range(3):
        cand = None
        for name in POOL:
            if name in selected:
                continue
            extra = dict(selected); extra[name] = POOL[name][0]
            r, _, _, _ = fit_extra(trX, trD, vaX, vaD, extra)
            if cand is None or r < cand[1]:
                cand = (name, r)
        if cand is None or cand[1] > best_rel * 0.95:
            break
        selected[cand[0]] = POOL[cand[0]][0]
        trace.append({"added": cand[0], "val_rel_omega": cand[1]})
        best_rel = cand[1]
    rel_gr, rel_gr_th, sym_gr, lab_gr = fit_extra(trX, trD, vaX, vaD, selected)

    def coef(syms, lab):
        return syms[1]["coeffs"].get(lab, 0.0)

    def rollout(syms, labels):
        g = make_torch_defect(syms, labels)
        def f_hat(s):
            th, om = s[..., 0], s[..., 1]
            return torch.stack([om, -G * torch.sin(th)], -1) + g(s)
        sim_hat = FrozenSim(lambda v: rk4_step(f_hat, v, DT), "distilled")
        x0te = torch.tensor(Xte[:, 0])
        ref = torch.tensor(Xte)
        p = eval_rollout(sim_hat.step, lambda x: torch.zeros_like(x), x0te, Xte.shape[1] - 1, DT)
        return float(rel_l2(p[:, 1:], ref[:, 1:]))

    base_roll = rollout(sym_fix, lab_fix)  # polynomial-only re-injection
    oracle_roll = rollout(sym_or, lab_or)
    greedy_roll = rollout(sym_gr, lab_gr)
    true_roll = float(rel_l2(
        eval_rollout(sim.step, lambda x: torch.zeros_like(x), torch.tensor(Xte[:, 0]),
                     Xte.shape[1] - 1, DT)[:, 1:], torch.tensor(Xte)[:, 1:]))

    out = {
        "mechanism": kind, "seed": seed, "c_true": -c_true,
        "fixed": {"val_rel_omega": rel_fix, "coef": coef(sym_fix, true_label),
                  "rollout_rel_l2": base_roll},
        "oracle": {"val_rel_omega": rel_or, "coef": coef(sym_or, true_label),
                   "rollout_rel_l2": oracle_roll},
        "greedy": {"selected": list(selected), "trace": trace,
                   "val_rel_omega": rel_gr, "coef": coef(sym_gr, true_label),
                   "rollout_rel_l2": greedy_roll},
        "base_rollout_rel_l2": true_roll,
        "coef_error_fixed_pct": abs(coef(sym_fix, true_label) + c_true) / c_true * 100,
        "coef_error_oracle_pct": abs(coef(sym_or, true_label) + c_true) / c_true * 100,
        "coef_error_greedy_pct": abs(coef(sym_gr, true_label) + c_true) / c_true * 100,
    }
    print(json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    rows = []
    for kind in ("sin", "tanh"):
        for seed in (0, 1, 2):
            rows.append(run_seed(kind, seed, quick))
    with open(os.path.join(ROOT, "results", "exp38_library_growth.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("wrote results/exp38_library_growth.json")
