"""Lambda_1 against evaluation-window length, for reference and re-injected model.

Why this exists
---------------
The ANI paper reports a 2.1% error in the largest Lyapunov exponent for
Lorenz-Stenflo, measured on "four trajectories on fixed 500-step evaluation
windows" (Results, Recovering missing coupling in a chaotic system).  Our v2
number at the same protocol was 54.5% +- 14.4%, which looked like a clear loss.

It is not a model-quality gap: lambda_1 has not converged at 500 steps.  On this
system the finite-time estimate is

    steps (T)   500 (5)   2000 (20)   10k (100)   50k (500)   200k (2000)
    lambda_1    +0.4586   +0.2003     +0.2146     +0.1875     +0.1911

i.e. 0.459 versus a converged ~0.19, a factor 2.4.  Any model whose vector field
is even approximately right inherits the SAME finite-time value on a short
window, so a 500-step comparison mostly measures whether the coefficients are
close enough to reproduce the transient, not whether the dynamics is right.

With the v4 coefficients (0.0013% error) the re-injected field gives
0.45858 vs the reference 0.45860 at 500 steps -- 0.00% -- and 0.90% at 2000
steps.  At T >= 500 the same model is 4.6-9.0% off, which is the honest number
for the converged regime; the paper reports no long-window value, so the two
protocols must not be mixed.

Run: python exps/lyap_window_scan.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(8)

from dmech.diagnostics import lyapunov_spectrum
from dmech.systems import make_lorenz_stenflo, reference_trajectory, LS

RES = os.path.join(ROOT, "results")
WINDOWS = (500, 2000, 10000, 50000, 100000, 200000)


def reinjected_from_v4():
    """Coefficients selected by exps/symbolic_v4_adaptive.py for exp2."""
    p = os.path.join(RES, "symbolic_v4_adaptive.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        rows = json.load(f)
    r = [x for x in rows if x["exp"] == "exp2"]
    if not r:
        return None
    route = r[0]["route_selected"]
    a_s, k_s, r_s = [float(v) for v in r[0][route]["coefs"]]

    def field(y):
        x, yy, z, w = y
        p_ = LS
        return np.array([p_["a"] * (yy - x) + a_s * w,
                         p_["c"] * x - yy - x * z,
                         x * yy - p_["b"] * z,
                         k_s * x - r_s * w])
    return dict(coefs=[a_s, k_s, r_s], route=route, field=field)


def main():
    dt = 0.01
    _, _, f_np = make_lorenz_stenflo(dt)
    rng = np.random.default_rng(0)
    x0 = reference_trajectory(
        f_np, rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(1, 4)),
        dt, 400)[:, -1].numpy()[0]

    v4 = reinjected_from_v4()
    rows = []
    print(f"lambda_1 vs window length (dt={dt})")
    print(f"{'steps':>7} {'T':>7} {'ref':>10} {'reinj_v4':>10} {'rel_err':>9}")
    for n in WINDOWS:
        lam_ref = lyapunov_spectrum(f_np, x0, dt, n, transient=2000)
        r = dict(steps=n, T=n * dt, lmax_ref=float(lam_ref[0]))
        if v4 is not None:
            lam_m = lyapunov_spectrum(v4["field"], x0, dt, n, transient=2000)
            r["lmax_reinjected"] = float(lam_m[0])
            r["rel_err"] = float(abs(lam_m[0] - lam_ref[0]) / abs(lam_ref[0]))
        rows.append(r)
        print(f"{n:7d} {n*dt:7.1f} {r['lmax_ref']:+10.5f} "
              f"{r.get('lmax_reinjected', float('nan')):+10.5f} "
              f"{r.get('rel_err', float('nan'))*100:8.2f}%", flush=True)

    out = os.path.join(RES, "lyap_window_scan.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(dt=dt, x0=x0.tolist(), coefs=None if v4 is None else v4["coefs"],
                       route=None if v4 is None else v4["route"], rows=rows),
                  f, ensure_ascii=False, indent=1)
    print("[done]", out)


if __name__ == "__main__":
    main()
