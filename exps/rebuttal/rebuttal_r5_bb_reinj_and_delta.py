"""Rebuttal Exp R5: Strictly Black-Box Closed-Loop Reinjection, Delta/Precision Sensitivity & 5% Noise.

Answers Round-2 Major Concern 2 & Major Concern 4:
  1. Strictly black-box closed-loop reinjection using ONLY S_h(x) + h * f_sym(x)
     (zero analytical RHS, zero micro-step needed for rollout) and RK4(f_hat_BB + f_sym).
  2. Micro-step delta sensitivity across delta in {1e-2, 1e-3, 1e-4, 1e-5} in both
     float64 and float32, exposing the exact O(delta) truncation vs O(eps_mach/delta)
     cancellation boundary.
  3. High-noise stress test at 5% observation noise with fixed Savitzky-Golay parameters.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(4)

from dmech.systems import rk4_step, reference_trajectory, G, LS, make_lorenz_stenflo
from dmech.symbolic import distill_data
from dmech.core import rel_l2

OUT = os.path.join(ROOT, "results", "rebuttal_r5_bb_reinj_and_delta.json")


def pend_true_np(x):
    return np.array([x[1], -G * np.sin(x[0]) - 0.3 * x[1]])


def pend_prior_step(x, dt):
    def f(s):
        return torch.stack([s[..., 1], -G * torch.sin(s[..., 0])], -1)
    return rk4_step(f, x, dt)


def ls_prior_step(x, dt):
    a, b, c = LS["a"], LS["b"], LS["c"]
    def f(s):
        X, Y, Z, W = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        return torch.stack([a * (Y - X), c * X - Y - X * Z, X * Y - b * Z, torch.zeros_like(W)], -1)
    return rk4_step(f, x, dt)


def centered_4th(X, dt):
    return (-X[:, 4:] + 8.0 * X[:, 3:-1] - 8.0 * X[:, 1:-3] + X[:, :-4]) / (12.0 * dt)


def savgol_deriv(X_np, dt, window=25, polyorder=3):
    dX = np.empty_like(X_np)
    X_sm = np.empty_like(X_np)
    for n in range(X_np.shape[0]):
        for j in range(X_np.shape[2]):
            X_sm[n, :, j] = savgol_filter(X_np[n, :, j], window, polyorder, deriv=0)
            dX[n, :, j] = savgol_filter(X_np[n, :, j], window, polyorder, deriv=1, delta=dt)
    trim = window // 2
    return X_sm[:, trim:-trim], dX[:, trim:-trim]


def eval_ls_once(seed, delta, dtype, noise=0.0):
    dt = 0.01
    _, _, ls_f_np = make_lorenz_stenflo(dt)
    rng = np.random.default_rng(seed)
    x0_raw = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
    warm = reference_trajectory(ls_f_np, x0_raw, dt, 400)[:, -1]
    Xtr_clean = reference_trajectory(ls_f_np, warm.numpy(), dt, 600)
    x0te = reference_trajectory(ls_f_np, rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(6, 4)),
                                dt, 400)[:, -1].numpy()
    Xte = reference_trajectory(ls_f_np, x0te, dt, 200).to(torch.float64)

    Xtr_np = Xtr_clean.numpy().copy()
    if noise > 0:
        std = Xtr_np.std(axis=(0, 1), keepdims=True)
        Xtr_np = Xtr_np + rng.normal(0.0, noise * std, size=Xtr_np.shape)
        X_eval_np, dX_np = savgol_deriv(Xtr_np, dt, window=25, polyorder=3)
        X_eval = torch.tensor(X_eval_np, dtype=dtype)
        dX = torch.tensor(dX_np, dtype=dtype)
    else:
        X_t = torch.tensor(Xtr_np, dtype=dtype)
        dX = centered_4th(X_t, dt)
        X_eval = X_t[:, 2:-2]

    with torch.no_grad():
        f_bb = (ls_prior_step(X_eval, delta) - X_eval) / delta

    Y_tgt = (dX - f_bb).reshape(-1, 4).double().numpy()
    X_feat = X_eval.reshape(-1, 4).double().numpy()
    sym = distill_data(X_feat, Y_tgt, degree=2, names=["x", "y", "z", "w"], max_terms=4)
    s_hat = float(sym[0]["coeffs"].get("w", 0.0))
    k_hat = float(sym[3]["coeffs"].get("x", 0.0))
    r_hat = float(sym[3]["coeffs"].get("w", 0.0))

    def sym_inc(s_t):
        X_, Y_, Z_, W_ = s_t[..., 0], s_t[..., 1], s_t[..., 2], s_t[..., 3]
        return torch.stack([s_hat * W_, torch.zeros_like(Y_), torch.zeros_like(Z_),
                            k_hat * X_ + r_hat * W_], -1)

    # (a) Strictly black-box outer composite rollout: x_{k+1} = S_h(x_k) + h * f_sym(x_k)
    x = Xte[:, 0].clone()
    preds_outer = [x]
    with torch.no_grad():
        for _ in range(200):
            x = ls_prior_step(x, dt) + dt * sym_inc(x)
            preds_outer.append(x)
    reinj_outer = float(rel_l2(torch.stack(preds_outer, 1)[:, 1:], Xte[:, 1:]))

    # (b) Strictly black-box outer midpoint/Heun composite using ONLY S_h(x) (2 calls, zero RHS)
    # Wait: even simpler, compare outer 1-call S_h(x)+h*f_sym(x) vs micro-step RK4
    def bb_total_f(s_t):
        with torch.no_grad():
            return (ls_prior_step(s_t, 1e-4) - s_t) / 1e-4 + sym_inc(s_t)
    x = Xte[:, 0].clone()
    preds_rk4 = [x]
    with torch.no_grad():
        for _ in range(200):
            x = rk4_step(bb_total_f, x, dt)
            preds_rk4.append(x)
    reinj_rk4 = float(rel_l2(torch.stack(preds_rk4, 1)[:, 1:], Xte[:, 1:]))

    # Prior-only error for reference
    x = Xte[:, 0].clone()
    preds_base = [x]
    with torch.no_grad():
        for _ in range(200):
            x = ls_prior_step(x, dt)
            preds_base.append(x)
    base_err = float(rel_l2(torch.stack(preds_base, 1)[:, 1:], Xte[:, 1:]))

    return dict(
        s_err=abs(s_hat - 1.5) / 1.5 * 100.0,
        k_err=abs(abs(k_hat) - 1.0) / 1.0 * 100.0,
        r_err=abs(abs(r_hat) - 1.0) / 1.0 * 100.0,
        reinj_outer_1call=reinj_outer,
        reinj_bb_rk4=reinj_rk4,
        base_err=base_err,
    )


def eval_pend_5pct_and_reinj():
    dt = 0.05
    res = {}
    for nl in (0.0, 0.05):
        c_errs, outer_errs, base_errs = [], [], []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            x0 = rng.uniform([-2.0, -2.0], [2.0, 2.0], size=(16, 2))
            Xtr_clean = reference_trajectory(pend_true_np, x0, dt, 600)
            x0te = rng.uniform([-2.0, -2.0], [2.0, 2.0], size=(8, 2))
            Xte = reference_trajectory(pend_true_np, x0te, dt, 200).double()

            Xtr_np = Xtr_clean.numpy().copy()
            if nl > 0:
                std = Xtr_np.std(axis=(0, 1), keepdims=True)
                Xtr_np = Xtr_np + rng.normal(0.0, nl * std, size=Xtr_np.shape)
                X_eval_np, dX_np = savgol_deriv(Xtr_np, dt, window=15, polyorder=3)
                X_eval = torch.tensor(X_eval_np, dtype=torch.float64)
                dX = torch.tensor(dX_np, dtype=torch.float64)
            else:
                X_t = torch.tensor(Xtr_np, dtype=torch.float64)
                dX = centered_4th(X_t, dt)
                X_eval = X_t[:, 2:-2]

            with torch.no_grad():
                f_bb = (pend_prior_step(X_eval, 1e-4) - X_eval) / 1e-4
            sym = distill_data(X_eval.reshape(-1, 2).numpy(), (dX - f_bb).reshape(-1, 2).numpy(),
                               degree=2, names=["th", "w"], max_terms=4,
                               extra={"sin(th)": lambda Z: np.sin(Z[:, 0])})
            c_hat = float(sym[1]["coeffs"].get("w", 0.0))
            c_errs.append(abs(c_hat - (-0.3)) / 0.3 * 100.0)

            # Strictly black-box outer 1-call reinjection: S_h(x) + h * [0, c_hat * w]
            x = Xte[:, 0].clone()
            preds = [x]
            xb = Xte[:, 0].clone()
            pb = [xb]
            with torch.no_grad():
                for _ in range(200):
                    inc = torch.stack([torch.zeros_like(x[..., 0]), c_hat * x[..., 1]], -1)
                    x = pend_prior_step(x, dt) + dt * inc
                    preds.append(x)
                    xb = pend_prior_step(xb, dt)
                    pb.append(xb)
            outer_errs.append(float(rel_l2(torch.stack(preds, 1)[:, 1:], Xte[:, 1:])))
            base_errs.append(float(rel_l2(torch.stack(pb, 1)[:, 1:], Xte[:, 1:])))
        res[f"noise_{nl:.3f}"] = dict(
            c_err_med=float(np.median(c_errs)),
            reinj_outer_1call_med=float(np.median(outer_errs)),
            base_err_med=float(np.median(base_errs)),
        )
    return res


def main():
    out = {"delta_sweep": {}, "ls_noise_5pct": {}, "pendulum": eval_pend_5pct_and_reinj()}
    for dtype_name, dt_type in [("float64", torch.float64), ("float32", torch.float32)]:
        out["delta_sweep"][dtype_name] = {}
        for delta in (1e-2, 1e-3, 1e-4, 1e-5):
            runs = [eval_ls_once(s, delta, dt_type, noise=0.0) for s in (0, 1, 2)]
            out["delta_sweep"][dtype_name][f"{delta:.0e}"] = dict(
                s_err_med=float(np.median([r["s_err"] for r in runs])),
                k_err_med=float(np.median([r["k_err"] for r in runs])),
                r_err_med=float(np.median([r["r_err"] for r in runs])),
                reinj_outer_1call_med=float(np.median([r["reinj_outer_1call"] for r in runs])),
                reinj_bb_rk4_med=float(np.median([r["reinj_bb_rk4"] for r in runs])),
                base_err_med=float(np.median([r["base_err"] for r in runs])),
            )
    runs_5pct = [eval_ls_once(s, 1e-4, torch.float64, noise=0.05) for s in (0, 1, 2)]
    out["ls_noise_5pct"] = dict(
        s_err_med=float(np.median([r["s_err"] for r in runs_5pct])),
        k_err_med=float(np.median([r["k_err"] for r in runs_5pct])),
        r_err_med=float(np.median([r["r_err"] for r in runs_5pct])),
        reinj_outer_1call_med=float(np.median([r["reinj_outer_1call"] for r in runs_5pct])),
        reinj_bb_rk4_med=float(np.median([r["reinj_bb_rk4"] for r in runs_5pct])),
    )
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
