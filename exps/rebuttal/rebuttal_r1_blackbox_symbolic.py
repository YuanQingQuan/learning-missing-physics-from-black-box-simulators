"""Rebuttal Exp R1: Strictly Black-Box Symbolic Discovery (Zero RHS Access) + Noise Robustness.

Answers Reviewer 1's attack that Y_k^(4) accessed white-box f_base(x_k) and
Sharp Question 3 on 1%-2% observation noise.

Black-box derivative of the legacy prior is obtained strictly via callable
step-map query:
    f_hat_base(x) = (S_delta(x) - x) / delta
with zero access to analytical equations or Jacobians. Under observation noise,
time derivatives are estimated via Savitzky-Golay polynomial filtering.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(4)

from dmech.systems import (rk4_step, reference_trajectory, G, LS,
                           make_lorenz_stenflo, make_pendulum)
from dmech.symbolic import distill_data
from dmech.core import rel_l2

OUT = os.path.join(ROOT, "results", "rebuttal_r1_blackbox_symbolic.json")

# True & prior ODEs (prior accessed ONLY as a black-box step map S_delta(x))
def pend_true_np(x):
    return np.array([x[1], -G * np.sin(x[0]) - 0.3 * x[1]])

def pend_prior_step(x, dt):
    def f(s):
        return torch.stack([s[..., 1], -G * torch.sin(s[..., 0])], -1)
    return rk4_step(f, x, dt)

def ls_true_np(x):
    a, b, c, r, s, k = LS["a"], LS["b"], LS["c"], LS["r"], LS["s"], LS["k"]
    X, Y, Z, W = x
    return np.array([a*(Y - X) + s*W, c*X - Y - X*Z, X*Y - b*Z, -X - r*W])

def ls_prior_step(x, dt):
    a, b, c = LS["a"], LS["b"], LS["c"]
    def f(s):
        X, Y, Z, W = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        return torch.stack([a*(Y - X), c*X - Y - X*Z, X*Y - b*Z, torch.zeros_like(W)], -1)
    return rk4_step(f, x, dt)

def bb_prior_tendency(step_fn, X, delta=1e-4):
    """Strictly black-box prior tendency via single micro-step query S_delta(x)."""
    with torch.no_grad():
        return (step_fn(X, delta) - X) / delta

def centered_4th_deriv(X, dt):
    # X: [N, T, d] -> returns [N, T-4, d] aligned with X[:, 2:-2]
    return (-X[:, 4:] + 8.0 * X[:, 3:-1] - 8.0 * X[:, 1:-3] + X[:, :-4]) / (12.0 * dt)

def savgol_deriv(X_np, dt, window=21, polyorder=3):
    # X_np: [N, T, d]
    dX = np.empty_like(X_np)
    X_sm = np.empty_like(X_np)
    for n in range(X_np.shape[0]):
        for j in range(X_np.shape[2]):
            X_sm[n, :, j] = savgol_filter(X_np[n, :, j], window, polyorder, deriv=0)
            dX[n, :, j] = savgol_filter(X_np[n, :, j], window, polyorder, deriv=1, delta=dt)
    trim = window // 2
    return X_sm[:, trim:-trim], dX[:, trim:-trim]

def run_ls(noise_levels=(0.0, 0.005, 0.01, 0.02), seeds=(0, 1, 2)):
    dt = 0.01
    _, _, ls_f_np = make_lorenz_stenflo(dt)
    _, sim_micro, _ = make_lorenz_stenflo(1e-4)
    _, sim_h, _ = make_lorenz_stenflo(dt)
    out = {}
    for nl in noise_levels:
        errs_s, errs_k, errs_r, reinj_list = [], [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            x0_raw = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
            warm = reference_trajectory(ls_f_np, x0_raw, dt, 400)[:, -1]
            Xtr_clean = reference_trajectory(ls_f_np, warm.numpy(), dt, 600)
            x0te = reference_trajectory(ls_f_np, rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(6, 4)),
                                        dt, 400)[:, -1].numpy()
            Xte = reference_trajectory(ls_f_np, x0te, dt, 200)

            Xtr_np = Xtr_clean.numpy().copy()
            if nl > 0:
                std = Xtr_np.std(axis=(0, 1), keepdims=True)
                Xtr_np = Xtr_np + rng.normal(0.0, nl * std, size=Xtr_np.shape)
                X_eval_np, dX_np = savgol_deriv(Xtr_np, dt, window=25, polyorder=3)
                X_eval = torch.tensor(X_eval_np, dtype=torch.float32)
                dX = torch.tensor(dX_np, dtype=torch.float32)
            else:
                X_t = torch.tensor(Xtr_np, dtype=torch.float32)
                dX = centered_4th_deriv(X_t, dt)
                X_eval = X_t[:, 2:-2]

            # Strictly black-box prior tendency via S_delta(x) (ZERO access to f_base)
            with torch.no_grad():
                f_bb = (sim_micro.step(X_eval) - X_eval) / 1e-4
            Y_tgt = (dX - f_bb).reshape(-1, 4).numpy()
            X_feat = X_eval.reshape(-1, 4).numpy()

            sym = distill_data(X_feat, Y_tgt, degree=2, names=["x", "y", "z", "w"], max_terms=4)
            dx_dict = sym[0]["coeffs"]
            dw_dict = sym[3]["coeffs"]
            s_hat = float(dx_dict.get("w", 0.0))
            k_hat = float(dw_dict.get("x", 0.0))
            r_hat = float(dw_dict.get("w", 0.0))
            errs_s.append(abs(s_hat - 1.5) / 1.5 * 100.0)
            errs_k.append(abs(abs(k_hat) - 1.0) / 1.0 * 100.0)
            errs_r.append(abs(abs(r_hat) - 1.0) / 1.0 * 100.0)

            # Closed-loop RK4 reinjection using ONLY black-box S_delta query + discovered symbolic terms
            def sym_inc(s_t):
                X_, Y_, Z_, W_ = s_t[..., 0], s_t[..., 1], s_t[..., 2], s_t[..., 3]
                return torch.stack([s_hat * W_, torch.zeros_like(Y_), torch.zeros_like(Z_),
                                    k_hat * X_ + r_hat * W_], -1)
            def bb_total_f(s_t):
                with torch.no_grad():
                    return (sim_micro.step(s_t) - s_t) / 1e-4 + sym_inc(s_t)
            x = Xte[:, 0].clone()
            preds = [x]
            for _ in range(200):
                x = rk4_step(bb_total_f, x, dt)
                preds.append(x)
            P = torch.stack(preds, 1)
            reinj_list.append(float(rel_l2(P[:, 1:], Xte[:, 1:])))
        out[f"noise_{nl:.3f}"] = dict(
            s_err_pct_med=float(np.median(errs_s)),
            k_err_pct_med=float(np.median(errs_k)),
            r_err_pct_med=float(np.median(errs_r)),
            reinj_rel_l2_med=float(np.median(reinj_list)),
            s_errs=errs_s, k_errs=errs_k, r_errs=errs_r, reinj=reinj_list,
        )
    return out

def run_pend(noise_levels=(0.0, 0.005, 0.01, 0.02), seeds=(0, 1, 2)):
    dt = 0.05
    out = {}
    for nl in noise_levels:
        errs_c = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            x0 = rng.uniform([-2.0, -2.0], [2.0, 2.0], size=(16, 2))
            Xtr_clean = reference_trajectory(pend_true_np, x0, dt, 600)
            Xtr_np = Xtr_clean.numpy().copy()
            if nl > 0:
                std = Xtr_np.std(axis=(0, 1), keepdims=True)
                Xtr_np = Xtr_np + rng.normal(0.0, nl * std, size=Xtr_np.shape)
                X_eval_np, dX_np = savgol_deriv(Xtr_np, dt, window=15, polyorder=3)
                X_eval = torch.tensor(X_eval_np, dtype=torch.float32)
                dX = torch.tensor(dX_np, dtype=torch.float32)
            else:
                X_t = torch.tensor(Xtr_np, dtype=torch.float32)
                dX = centered_4th_deriv(X_t, dt)
                X_eval = X_t[:, 2:-2]

            f_bb = bb_prior_tendency(pend_prior_step, X_eval, delta=1e-4)
            Y_tgt = (dX - f_bb).reshape(-1, 2).numpy()
            X_feat = X_eval.reshape(-1, 2).numpy()
            sym = distill_data(X_feat, Y_tgt, degree=2, names=["th", "w"], max_terms=4,
                               extra={"sin(th)": lambda Z: np.sin(Z[:, 0])})
            dw_dict = sym[1]["coeffs"]
            c_hat = float(dw_dict.get("w", 0.0))
            errs_c.append(abs(c_hat - (-0.3)) / 0.3 * 100.0)
        out[f"noise_{nl:.3f}"] = dict(c_err_pct_med=float(np.median(errs_c)), c_errs=errs_c)
    return out

if __name__ == "__main__":
    res = {"lorenz_stenflo": run_ls(), "pendulum": run_pend()}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
