"""Exp 16: defect-identifiability phase diagram (noise x sampling x amplitude x length).

Question the ANI paper (Nat Commun 17:7877) never asks: under *finite, degraded
observations*, when is the missing mechanism still recoverable?  All their
supervision pairs are full-state, noiseless, densely sampled.  Here we scan

    sigma : observation noise, relative to per-channel std of the clean train set
    m     : sampling interval multiplier (Delta t = m * dt)
    A     : amplitude of the missing term (0.5x / 1x / 2x of the nominal truth)
    T     : train trajectory length (300 / 600 steps)

on three systems with known ground truth (damped pendulum, Sel'kov glycolysis,
damped double pendulum).  Route: NO network training.  Teacher-forced defect
D = (x_{k+m} - S^m(x_k)) / (m dt) on the *observed* (noisy, subsampled) data,
then STRidge symbolic distillation, then re-injection rollout against the clean
reference.  This is the path proven decoupled from network training in v2.

Recoverable cell := recovered-coefficient relative error < 0.10 (mean over seeds).
Everything is cached per (system, A, seed): the reference trajectory does not
depend on sigma / m / T, so only noise+defect+fit are per-cell work.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import FrozenSim, rel_l2
from dmech.systems import (G, rk4_step, reference_trajectory, make_sim,
                           pend_base, selkov_ref, SELKOV,
                           double_pend_base, double_pend_ref)
from dmech.symbolic import distill_data, make_poly_fn

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")

SIGMAS = [0.0, 1e-3, 1e-2, 5e-2]
MS = [1, 2, 4, 8]
AS = [0.5, 1.0, 2.0]
TS = [300, 600]
SEEDS = [0, 1, 2]
NTR, NTE, HEVAL = 16, 8, 200


# ---------------------------------------------------------------- references
def ref_np(sys_name, A):
    if sys_name == "pend":
        d = 0.3 * A
        return lambda y: np.array([y[1], -d * y[1] - G * math.sin(y[0])])
    if sys_name == "selkov":
        p = SELKOV
        return lambda y: np.array([-y[0] + p["a"] * y[1] + A * y[0] ** 2 * y[1],
                                   p["b"] - p["a"] * y[1] - A * y[0] ** 2 * y[1]])
    if sys_name == "dpend":
        d = 0.15 * A
        def f(y):
            return double_pend_ref(torch.tensor(y), d).numpy()
        return f
    raise ValueError(sys_name)


def ic_ranges(sys_name):
    return dict(pend=([-2.5, -3.0], [2.5, 3.0]),
                selkov=([0.2, 0.3], [2.0, 2.5]),
                dpend=([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5]))[sys_name]


def base_dt(sys_name):
    return dict(pend=0.05, selkov=0.05, dpend=0.02)[sys_name]


def make_base_sim(sys_name, dt, Xobs=None, m=1):
    if sys_name == "pend":
        return make_sim(pend_base, dt, "undamped-pendulum"), None
    if sys_name == "dpend":
        return make_sim(double_pend_base, dt, "undamped-double-pendulum"), None
    # selkov: affine SINDy prior fitted on the *observed* subsampled data
    Xs = Xobs[:, ::m]
    dtc = m * dt
    dX = (Xs[:, 2:] - Xs[:, :-2]) / (2 * dtc)
    Xc = Xs[:, 1:-1]
    Amat = np.concatenate([Xc.reshape(-1, 2), np.ones((Xc.shape[0] * Xc.shape[1], 1))], 1)
    W = np.linalg.lstsq(Amat, dX.reshape(-1, 2), rcond=None)[0]
    At, ct = torch.tensor(W[:2].T), torch.tensor(W[2])
    base_f = lambda s: s @ At.T + ct
    return make_sim(base_f, dt, "sindy-affine"), base_f


def defect_m(sim, Xobs, m, dt):
    """D = (x_{k+m} - S^m(x_k)) / (m dt) on observed states."""
    Xs = Xobs[:, :-m]
    Xm = Xobs[:, m:]
    v = Xs.reshape(-1, Xs.shape[-1])
    with torch.no_grad():
        for _ in range(m):
            v = sim.step(v)
    D = (Xm.reshape(-1, Xm.shape[-1]) - v) / (m * dt)
    return Xs.reshape(-1, Xs.shape[-1]), D


# ---------------------------------------------------------------- per system
def run_cell(sys_name, A, sigma, m, T, seed, cache):
    dt = base_dt(sys_name)
    Xtr, Xte = cache[(sys_name, A, seed)]
    Xclean = Xtr[:, : T + 1]
    std = Xclean.reshape(-1, Xclean.shape[-1]).std(0).clamp_min(1e-9)
    rng = np.random.default_rng(100000 * seed + int(1e6 * sigma) + 100 * m + T)
    Xobs = Xclean + torch.tensor(rng.standard_normal(Xclean.shape)) * (sigma * std)

    sim, base_f = make_base_sim(sys_name, dt, Xobs, m)
    Xd, D = defect_m(sim, Xobs, m, dt)
    sel = np.random.default_rng(seed).choice(len(Xd), min(4000, len(Xd)), replace=False)
    Xn, Dn = Xd[sel].numpy(), D[sel].numpy()

    if sys_name == "pend":
        sym = distill_data(Xn, Dn, degree=2, names=["th", "om"], tol=0.01,
                           max_terms=3, lam=0.02,
                           extra={"sin(th)": lambda X: np.sin(X[:, 0])})
        chat = sym[1]["coeffs"].get("om", 0.0)
        truth = -0.3 * A
        coef_err = abs(chat - truth) / abs(truth)

        def f_re(s):
            th, om = s[..., 0], s[..., 1]
            return torch.stack([om, -G * torch.sin(th) + chat * om], -1)

    elif sys_name == "selkov":
        sym = distill_data(Xn, Dn, degree=3, names=["x", "y"], tol=0.01,
                           max_terms=8, lam=0.02)
        chat = sym[0]["coeffs"].get("x*x*y", 0.0)
        coef_err = abs(chat - A) / A
        poly = make_poly_fn(sym, degree=3, names=["x", "y"])
        flat = Xobs[:, :-1].reshape(-1, 2)
        lo, hi = flat.min(0).values, flat.max(0).values
        span = (hi - lo).clamp_min(1e-6)
        lo, hi = lo - 0.25 * span, hi + 0.25 * span
        gmax = D.abs().reshape(-1, 2).max(0).values.clamp_min(1e-6) * 1.5

        def f_re(s):
            d = (torch.maximum(lo - s, s - hi) / span).clamp_min(0.0)
            gate = torch.exp(-4.0 * (d ** 2).sum(-1, keepdim=True))
            return base_f(s) + torch.clamp(gate * poly(s), -gmax, gmax)

    else:  # dpend
        names = ["th1", "th2", "w1", "w2"]
        sym = distill_data(Xn, Dn, degree=1, names=names, tol=0.01,
                           max_terms=3, lam=0.02)
        c1 = sym[2]["coeffs"].get("w1", 0.0)
        c2 = sym[3]["coeffs"].get("w2", 0.0)
        truth = -0.15 * A
        coef_err = 0.5 * (abs(c1 - truth) + abs(c2 - truth)) / abs(truth)
        poly = make_poly_fn(sym, degree=1, names=names)

        def f_re(s):
            return double_pend_base(s) + poly(s)

    p_re = FrozenSim(lambda x: rk4_step(f_re, x, dt), "reinj").rollout(Xte[:, 0], HEVAL + 1)
    rel_re = float(rel_l2(p_re[:, 1:], Xte[:, 1:]))
    rel_fit = float(np.mean([s["rel_fit"] for s in sym]))
    return dict(system=sys_name, A=A, sigma=sigma, m=m, T=T, seed=seed,
                coef_rel_err=float(coef_err), rel_l2_reinjected=rel_re,
                rel_fit_mean=rel_fit, recovered=float(chat) if sys_name != "dpend" else [c1, c2],
                success=bool(coef_err < 0.10))


def build_cache(systems, quick):
    cache = {}
    ts = TS if not quick else [600]
    tmax = max(ts)
    for sys_name, A, seed in itertools.product(systems, AS, SEEDS):
        dt = base_dt(sys_name)
        lo, hi = ic_ranges(sys_name)
        rng = np.random.default_rng(seed)
        x0 = rng.uniform(lo, hi, size=(NTR, len(lo)))
        Xtr = reference_trajectory(ref_np(sys_name, A), x0, dt, tmax)
        x0te = rng.uniform(lo, hi, size=(NTE, len(lo)))
        Xte = reference_trajectory(ref_np(sys_name, A), x0te, dt, HEVAL)
        cache[(sys_name, A, seed)] = (Xtr, Xte)
        print(f"[cache] {sys_name} A={A} seed={seed} ok", flush=True)
    return cache


def make_fig(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    systems = ["pend", "selkov", "dpend"]
    titles = ["damped pendulum (true -0.3A)", "Sel'kov x^2y (true A)",
              "double pendulum (true -0.15A)"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for i, sys_name in enumerate(systems):
        for j, A in enumerate(AS):
            ax = axes[i][j]
            Z = np.full((len(SIGMAS), len(MS)), np.nan)
            for a_, sig in enumerate(SIGMAS):
                for b_, m in enumerate(MS):
                    vals = [r["coef_rel_err"] for r in rows
                            if r["system"] == sys_name and r["A"] == A
                            and r["sigma"] == sig and r["m"] == m and r["T"] == 600]
                    if vals:
                        Z[a_, b_] = np.mean(vals)
            Zp = np.clip(Z, 1e-3, 10)
            im = ax.imshow(np.log10(Zp), origin="lower", aspect="auto",
                           vmin=-3, vmax=1, cmap="RdYlGn_r")
            ok = (Z < 0.10).astype(float)
            if 0 < ok.sum() < ok.size:
                ax.contour(ok, levels=[0.5], colors="k", linewidths=1.5,
                           extent=(-0.5, len(MS) - 0.5, -0.5, len(SIGMAS) - 0.5))
            ax.set_xticks(range(len(MS)), [f"{m}dt" for m in MS])
            ax.set_yticks(range(len(SIGMAS)), ["0", "1e-3", "1e-2", "5e-2"])
            ax.set_title(f"{titles[i]}  A={A}", fontsize=9)
            if i == 2:
                ax.set_xlabel("sampling interval")
            if j == 0:
                ax.set_ylabel("relative noise sigma")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7,
                 label="log10 coefficient rel. error (black line = 10% recoverability boundary)")
    fig.suptitle("Exp16: defect identifiability under finite observations (T=600, mean of 3 seeds)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    systems = ["pend", "selkov", "dpend"]
    sigmas = SIGMAS if not args.quick else [0.0, 1e-2]
    ms = MS if not args.quick else [1, 4]
    ts = TS if not args.quick else [600]
    cache = build_cache(systems, args.quick)
    rows = []
    t0 = time.time()
    cells = list(itertools.product(systems, AS, sigmas, ms, ts, SEEDS))
    for k, (sys_name, A, sigma, m, T, seed) in enumerate(cells):
        try:
            r = run_cell(sys_name, A, sigma, m, T, seed, cache)
        except Exception as e:  # a failed cell is data too (numerical blow-up)
            r = dict(system=sys_name, A=A, sigma=sigma, m=m, T=T, seed=seed,
                     coef_rel_err=float("inf"), rel_l2_reinjected=float("inf"),
                     rel_fit_mean=float("inf"), recovered=None, success=False,
                     error=str(e)[:200])
        rows.append(r)
        if k % 40 == 0:
            print(f"[{k+1}/{len(cells)}] {sys_name} A={A} sig={sigma} m={m} T={T} "
                  f"s{seed} err={r['coef_rel_err']:.4f} rel={r['rel_l2_reinjected']:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out = os.path.join(RES, "exp16_phase.json" if not args.quick else "exp16_phase_quick.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    # aggregate summary per (system, A, T): recoverable fraction of the sigma x m grid
    agg = {}
    for sys_name, A, T in itertools.product(systems, AS, ts):
        sub = [r for r in rows if r["system"] == sys_name and r["A"] == A and r["T"] == T]
        cells_ok = 0
        ncell = 0
        for sig, m in itertools.product(sigmas, ms):
            v = [r["coef_rel_err"] for r in sub if r["sigma"] == sig and r["m"] == m]
            if v:
                ncell += 1
                cells_ok += int(np.mean(v) < 0.10)
        agg[f"{sys_name}_A{A}_T{T}"] = dict(recoverable_cells=cells_ok, total_cells=ncell)
    with open(os.path.join(RES, "exp16_phase_agg.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=1)
    if not args.quick:
        make_fig(rows, os.path.join(FIG, "exp16_phase.png"))
    print("[done]", json.dumps(agg), flush=True)


if __name__ == "__main__":
    main()
