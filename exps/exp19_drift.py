"""Exp 19: TIME-VARYING missing mechanism (non-autonomous drift).

ANI's parameter-shift study (FHN) re-evaluates a frozen prior at *static*
parameter values; its corrector is conditioned on the step size h only.  The
battery-aging drift is a real-data by-product with no ground truth.  Here we
build the controlled simulation counterpart with a KNOWN time-varying truth:

  pendulum : missing damping gamma(t) = 0.3 * (1 + t/30)      (linear drift)
  Sel'kov  : missing x^2 y coefficient A(t) = 1 + 0.5 sin(2 pi t / 15)

The frozen prior is the same incomplete model as exp1/exp3 (undamped pendulum /
affine SINDy fit).  The corrector is conditioned on normalized time tau = t/30
carried as an extra state channel (the prior advances it deterministically; the
corrector's tau output is masked to zero).  Ablation: identical corrector with
tau masked from the INPUT (static correction) - isolates what time-conditioning
buys.

Evaluation: (a) rollout from t=0 (tau in [0, 1/3], inside training range);
(b) LATE rollout from t=30 (tau in [1, 4/3], extrapolation beyond training).
Mechanism readout: coefficient of the missing term distilled from the
corrector at frozen tau values, compared with the true gamma(t)/A(t) curve.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import (MLP, FrozenSim, TrainConfig, set_seed, rel_l2,
                        curriculum, train_corrector, eval_rollout)
from dmech.systems import G, SELKOV, rk4_step, pend_base, reference_trajectory
from dmech.symbolic import distill_data

RES = os.path.join(ROOT, "results")
SEEDS = [0, 1, 2]
TSPAN = 30.0
NTR, NTE, TTR, H = 24, 12, 600, 200


def gamma_pend(t):
    return 0.3 * (1.0 + t / TSPAN)


def amp_selkov(t):
    return 1.0 + 0.5 * math.sin(2 * math.pi * t / 15.0)


def ref_np(name):
    if name == "pend":
        return lambda t, y: np.array([y[1], -gamma_pend(t) * y[1] - G * math.sin(y[0])])
    p = SELKOV
    return lambda t, y: np.array(
        [-y[0] + p["a"] * y[1] + amp_selkov(t) * y[0] ** 2 * y[1],
         p["b"] - p["a"] * y[1] - amp_selkov(t) * y[0] ** 2 * y[1]])


def gen_ref(name, x0s, dt, nsteps, t0=0.0):
    f = ref_np(name)
    t_eval = t0 + np.arange(nsteps + 1) * dt
    out = []
    for x0 in np.atleast_2d(x0s):
        sol = solve_ivp(f, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval,
                        method="DOP853", rtol=1e-11, atol=1e-12)
        if not sol.success:
            raise RuntimeError(sol.message)
        out.append(sol.y.T)
    X = torch.tensor(np.stack(out))
    tau = torch.tensor(t_eval / TSPAN).expand(X.shape[0], -1).unsqueeze(-1)
    return torch.cat([X, tau], -1)


def make_prior(name, dt, Xtr=None):
    if name == "pend":
        base_f = pend_base
    else:
        Xs = Xtr[..., :2]
        dX = (Xs[:, 2:] - Xs[:, :-2]) / (2 * dt)
        Xc = Xs[:, 1:-1]
        A = np.concatenate([Xc.reshape(-1, 2), np.ones((Xc.shape[0] * Xc.shape[1], 1))], 1)
        W = np.linalg.lstsq(A, dX.reshape(-1, 2), rcond=None)[0]
        At, ct = torch.tensor(W[:2].T.copy()), torch.tensor(W[2].copy())
        base_f = lambda s: s @ At.T + ct

    def step(u):
        s, tau = u[..., :-1], u[..., -1:]
        s2 = rk4_step(base_f, s, dt)
        return torch.cat([s2, tau + dt / TSPAN], -1)

    return FrozenSim(step, f"{name}-prior+tau"), base_f


class TauCorrector(nn.Module):
    """g(s, tau) with optional tau input masking; tau output always zero."""
    def __init__(self, inner, use_tau):
        super().__init__()
        self.inner = inner
        self.use_tau = use_tau

    def forward(self, u):
        z = u if self.use_tau else torch.cat([u[..., :-1], torch.zeros_like(u[..., -1:])], -1)
        g = self.inner(z)
        out = torch.zeros_like(u)
        out[..., :-1] = g[..., :-1]
        return out


def readout_curve(name, corr, Xs, taus):
    """Distill the missing-term coefficient from g at frozen tau values."""
    curve = []
    Xn = Xs.reshape(-1, Xs.shape[-1]).numpy()
    sel = np.random.default_rng(0).choice(len(Xn), min(3000, len(Xn)), replace=False)
    for tv in taus:
        u = torch.cat([Xs.reshape(-1, Xs.shape[-1]),
                       torch.full((Xs.shape[0] * Xs.shape[1], 1), float(tv))], -1)
        with torch.no_grad():
            g = corr(u).numpy()[..., :-1]
        if name == "pend":
            sym = distill_data(Xn[sel], g[sel], degree=1, names=["th", "om"],
                               tol=0.01, max_terms=3, lam=0.02,
                               extra={"sin(th)": lambda X: np.sin(X[:, 0])})
            chat = -sym[1]["coeffs"].get("om", 0.0)
            truth = gamma_pend(tv * TSPAN)
        else:
            sym = distill_data(Xn[sel], g[sel], degree=3, names=["x", "y"],
                               tol=0.01, max_terms=8, lam=0.02)
            chat = sym[0]["coeffs"].get("x*x*y", 0.0)
            truth = amp_selkov(tv * TSPAN)
        curve.append(dict(tau=float(tv), t=float(tv * TSPAN), recovered=float(chat),
                          truth=float(truth), rel_err=float(abs(chat - truth) / abs(truth))))
    return curve


def run(name, use_tau, seed):
    dt = 0.05
    lo, hi = ([-2.5, -3.0], [2.5, 3.0]) if name == "pend" else ([0.2, 0.3], [2.0, 2.5])
    d = 2
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(lo, hi, size=(NTR, d))
    Utr = gen_ref(name, x0, dt, TTR)
    x0te = rng.uniform(lo, hi, size=(NTE, d))
    Ute = gen_ref(name, x0te, dt, H)
    Ulate = gen_ref(name, x0te, dt, H, t0=TSPAN)  # tau in [1, 4/3]: extrapolation

    sim, _ = make_prior(name, dt, Utr)
    # twin audit: torch prior vs numpy RK4 of the same base field on s channels
    _, base_f = make_prior(name, dt, Utr)
    s = Utr[:, :50, :d].reshape(-1, d)
    with torch.no_grad():
        a = sim.step(torch.cat([s, torch.zeros(len(s), 1)], -1))[..., :d]
    k = s.numpy()
    def f_np(y):
        return base_f(torch.tensor(y)).numpy()
    k1 = f_np(k); k2 = f_np(k + 0.5 * dt * k1); k3 = f_np(k + 0.5 * dt * k2); k4 = f_np(k + dt * k3)
    b = k + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    twin = float(np.abs(a.numpy() - b).max())

    in_scale = Utr.reshape(-1, d + 1).std(0).clamp_min(1e-6)
    inner = MLP(d + 1, d + 1, width=64, depth=2, in_scale=in_scale)
    corr = TauCorrector(inner, use_tau)
    cfg = TrainConfig(horizons=curriculum(H), epochs_per_stage=60, lr=3e-3,
                      batch=64, mode="flow")
    t0 = time.time()
    train_corrector(sim, corr, Utr, dt, cfg, seed)

    with torch.no_grad():
        p0 = eval_rollout(sim.step, corr, Ute[:, 0], H, dt, "flow")
        pl = eval_rollout(sim.step, corr, Ulate[:, 0], H, dt, "flow")
        b0 = sim.rollout(Ute[:, 0], H + 1)
        bl = sim.rollout(Ulate[:, 0], H + 1)
    r = dict(system=name, use_tau=use_tau, seed=seed, twin_maxerr=twin,
             rel_early=float(rel_l2(p0[:, 1:, :d], Ute[:, 1:, :d])),
             rel_late=float(rel_l2(pl[:, 1:, :d], Ulate[:, 1:, :d])),
             rel_base_early=float(rel_l2(b0[:, 1:, :d], Ute[:, 1:, :d])),
             rel_base_late=float(rel_l2(bl[:, 1:, :d], Ulate[:, 1:, :d])),
             secs=round(time.time() - t0, 1))
    if use_tau:
        r["mechanism_curve"] = readout_curve(name, corr, Utr[:, ::10, :d],
                                             [0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS if not args.quick else [0]
    rows = []
    for name in ["pend", "selkov"]:
        for seed in seeds:
            for use_tau in ([True, False] if not args.quick else [True]):
                r = run(name, use_tau, seed)
                rows.append(r)
                print("[exp19]", json.dumps({k: v for k, v in r.items()
                                             if k != "mechanism_curve"}), flush=True)
    out = os.path.join(RES, "exp19.json" if not args.quick else "exp19_quick.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
