"""Rebuttal Exp R2: Online Causal Residual-Gated Deployment on F-16 GVT (Do No Harm).

Answers Reviewer 3's attack that deploying DeltaMech on mixed linear/nonlinear
operating regimes degrades Level-2 linear performance (0.57x / 0.47x).

Uses ONLY strictly causal past observations prior to each 50-step free-run
window to compute the prior's observed one-step residual RMS r_past(t),
compared against a threshold tau calibrated strictly on linear Level-1 data:
    alpha(t) = sigmoid(gamma * (r_past(t) / tau - 1))
During free-run rollout, the corrector output is scaled by alpha(t).
"""
from __future__ import annotations
import json, os, sys
import os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'exps'))

from exp34_f16 import Field, free_run, windows, arx_fit, pick_nlag, rel_l2, load, OUT

def free_run_gated(w, net, up, uh, yh, T, alpha):
    """alpha: [B, 1] smooth gate in [0, 1] computed strictly from causal past."""
    B = up.shape[0]
    nlag = uh.shape[1]
    out = torch.empty(B, T, device=up.device)
    for k in range(T):
        uh = torch.cat([up[:, k:k + 1], uh[:, :-1]], 1)
        x = torch.cat([uh, yh], 1)
        p = x @ w
        if net is not None:
            p = p + alpha[:, 0] * net(x).squeeze(-1)
        out[:, k] = p
        yh = torch.cat([p.unsqueeze(1), yh[:, :-1]], 1)
    return out

def causal_past_resid_rms(U, Y, w_np, nlag, starts, hist_len=256):
    """Compute strictly causal one-step prior residual RMS over [s-hist_len, s)."""
    T1 = Y.size - nlag
    r = np.arange(nlag, nlag + T1)
    X1 = np.empty((T1, 2 * nlag))
    for j in range(nlag):
        X1[:, j] = U[r - j]
        X1[:, nlag + j] = Y[r - 1 - j]
    sq_err = np.zeros(Y.size)
    sq_err[nlag:] = (Y[r] - X1 @ w_np) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq_err)])
    out = np.empty(len(starts))
    for i, s in enumerate(starts):
        a = max(nlag, int(s) - hist_len)
        b = int(s)
        if b <= a:
            out[i] = 0.0
        else:
            out[i] = np.sqrt((csum[b] - csum[a]) / (b - a))
    return out

def main():
    meta = json.load(open(os.path.join(OUT, 'exp34_f16_multisine.json')))
    nlag = meta['nlag']
    guard = meta['guard']
    # Use exact standardization scale from exp34_f16_multisine.json
    su, sy = float(meta['su']), float(meta['sy'])
    u1_raw, y1_raw = load('F16Data_FullMSine_Level1.csv', 'Acceleration3')
    u1, y1 = u1_raw / su, y1_raw / sy
    w_np, _, _ = arx_fit(u1, y1, nlag)
    w_t = torch.tensor(w_np, dtype=torch.float32)

    # Level-1 causal residual floor (strictly from linear training split)
    r_l1 = causal_past_resid_rms(u1, y1, w_np, nlag, np.arange(nlag + 256, y1.size, 50), hist_len=256)
    r1_q95 = float(np.quantile(r_l1, 0.95))
    # Deadzone causal gate calibrated strictly on Level-1 linear prior residual
    tau_lo = 2.5 * r1_q95
    tau_hi = 5.0 * r1_q95
    print(f"Level-1 prior 1-step resid RMS q95 = {r1_q95:.5f} | deadzone gate [{tau_lo:.5f}, {tau_hi:.5f}]")

    # Load saved 3-seed models
    nets = []
    for seed in range(3):
        pt = os.path.join(OUT, f'exp34_f16_s{seed}.pt')
        if not os.path.exists(pt):
            raise FileNotFoundError(f"Missing saved weights: {pt}")
        net = Field(2 * nlag, 64, 2, guard)
        net.load_state_dict(torch.load(pt, map_location='cpu', weights_only=True))
        net.eval()
        nets.append(net)

    eval_sets = {
        'multisine': [
            'F16Data_FullMSine_Level2_Validation.csv',
            'F16Data_FullMSine_Level4_Validation.csv',
            'F16Data_FullMSine_Level6_Validation.csv',
            'F16Data_FullMSine_Level7.csv',
        ],
        'sinesweep': [
            'F16Data_SineSw_Level2_Validation.csv',
            'F16Data_SineSw_Level4_Validation.csv',
            'F16Data_SineSw_Level6_Validation.csv',
            'F16Data_SineSw_Level7.csv',
        ]
    }
    evalT = 50
    results = {'r1_q95': r1_q95, 'tau_lo': tau_lo, 'tau_hi': tau_hi}
    for family, files in eval_sets.items():
        results[family] = {}
        for fname in files:
            u_raw, y_raw = load(fname, 'Acceleration3')
            U, Y = u_raw / su, y_raw / sy
            st = np.arange(nlag, Y.size - evalT + 1, evalT)
            a, b, c, d = windows(U, Y, st, evalT, nlag)
            tt = d.numpy()
            r_past = causal_past_resid_rms(U, Y, w_np, nlag, st, hist_len=256)
            alpha_np = np.clip((r_past - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0)
            alpha_t = torch.tensor(alpha_np[:, None], dtype=torch.float32)

            with torch.no_grad():
                pb = free_run(w_t, None, a, b, c, evalT).numpy()
            rb = float(rel_l2(pb.ravel(), tt.ravel()))
            ungated_gains, gated_gains = [], []
            ungated_errs, gated_errs = [], []
            for net in nets:
                with torch.no_grad():
                    po = free_run(w_t, net, a, b, c, evalT).numpy()
                    pg = free_run_gated(w_t, net, a, b, c, evalT, alpha_t).numpy()
                ro = float(rel_l2(po.ravel(), tt.ravel()))
                rg = float(rel_l2(pg.ravel(), tt.ravel()))
                ungated_errs.append(ro); gated_errs.append(rg)
                ungated_gains.append(rb / ro); gated_gains.append(rb / rg)
            results[family][fname] = dict(
                base=rb,
                ungated_med=float(np.median(ungated_errs)),
                gated_med=float(np.median(gated_errs)),
                ungated_gain_med=float(np.median(ungated_gains)),
                gated_gain_med=float(np.median(gated_gains)),
                alpha_mean=float(alpha_np.mean()),
                alpha_med=float(np.median(alpha_np)),
            )
            print(f"[{family:9s}] {fname:40s} | base={rb:.3f} | ungated={np.median(ungated_gains):.2f}x -> gated={np.median(gated_gains):.2f}x (alpha_mean={alpha_np.mean():.3f})")

    out_path = os.path.join(OUT, 'rebuttal_r2_online_gate_f16.json')
    json.dump(results, open(out_path, 'w'), indent=2)
    print("Saved:", out_path)

if __name__ == '__main__':
    main()
