"""Recompute exp4's energy certificate with a central difference.

`max_dEdt` used (E(x+dt f) - E(x))/dt, whose O(dt) term is large on a chaotic
trajectory even when the analytic flow conserves E to 1e-15 (verified in
_dbg_dp.py after the sign fix).  Central difference (E(x+dt f) - E(x-dt f))/(2dt)
removes that term; what remains is the physical damping power, which must be
<= 0 for a passive damper.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import rel_l2, set_seed
from dmech.systems import G, double_pend_base, make_double_pendulum, rk4_step, reference_trajectory
from dmech.symbolic import distill_data, make_poly_fn


def energy(s):
    th1, th2, w1, w2 = s.unbind(-1)
    return 0.5 * (2 * w1 ** 2 + w2 ** 2 + 2 * w1 * w2 * torch.cos(th1 - th2)) \
        - G * (2 * torch.cos(th1) + torch.cos(th2))


def run(seed, damp=0.15):
    dt = 0.02
    ref_f, sim, f_np = make_double_pendulum(dt, damp)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(20, 4))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    x0te = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(12, 4))
    Xte = reference_trajectory(f_np, x0te, dt, 200)
    names = ["th1", "th2", "w1", "w2"]
    D = __import__("dmech.defect", fromlist=["model_defect"]).model_defect(sim, Xtr, dt)
    Xd = Xtr[:, :-1].reshape(-1, 4).numpy()
    Dd = D.reshape(-1, 4).numpy()
    rng2 = np.random.default_rng(seed)
    sel = rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)
    sym = distill_data(Xd[sel], Dd[sel], degree=1, names=names, tol=0.01,
                       max_terms=3, lam=0.02)
    poly = make_poly_fn(sym, degree=1, names=names)
    f_re = lambda s: double_pend_base(s) + poly(s)
    fwd = energy(Xte + dt * f_re(Xte))
    bwd = energy(Xte - dt * f_re(Xte))
    dE = (fwd - bwd) / (2 * dt)
    # the damping power of the recovered model: -sum damp_c * w_c^2
    damp_rec = [sym[2]["coeffs"].get("w1", 0.0), sym[3]["coeffs"].get("w2", 0.0)]
    power = sum(c * Xte[..., 2 + i] ** 2 for i, c in enumerate(damp_rec))
    return dict(seed=seed, max_dEdt=float(dE.max()), mean_dEdt=float(dE.mean()),
                frac_positive=float((dE > 0).float().mean()),
                mean_damping_power=float(power.mean()),
                corr_with_power=float(torch.corrcoef(torch.stack([dE.flatten(), power.flatten()]))[0, 1]),
                damping=damp_rec)


if __name__ == "__main__":
    path = os.path.join(ROOT, "results", "exp4.json")
    with open(path, encoding="utf-8") as f:
        old = json.load(f)
    for rec in old:
        new = run(rec["seed"])
        rec["energy_certificate"] = new
        print(json.dumps(new, ensure_ascii=False), flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=2)
