"""Fairness audit for exp12-PUB: is the target's own calibration underfit?

strict_pub (source prior, no target flow) beat the target's own DE-calibrated
prior on 2/3 basins.  Either the source parameters genuinely generalize, or the
target calibration (DE maxiter=20, popsize=6) is underfit and the gauged
benchmark is unfairly weak.  Compare training-period MSE of both parameter sets
on each target's own training flow.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from exps.exp12_camels import calibrate, simulate_np
from exps.exp12_pub import prep

src_params = np.array([-0.3041, 4.0639, 51.1663, 0.2414, 0.5823, 0.1476, 5.8466])
with open(os.path.join(ROOT, "results", "exp12_pub.json")) as f:
    pub = json.load(f)
out = []
for r in pub:
    d = prep(r["basin"])
    pr = d["prcp"][:d["itr"]].numpy()
    tm = d["tmean"][:d["itr"]].numpy()
    qo = d["qobs"][:d["itr"]].numpy()
    mask = np.isfinite(qo)
    warm = 365

    def mse(x):
        q, _ = simulate_np(x, pr, tm, (0.0, 100.0, 50.0))
        e = q[warm:][mask[warm:]] - qo[warm:][mask[warm:]]
        return float(np.mean(e ** 2))

    own = np.array([r["params"][k] for k in
                    ["T0", "ddf", "Smax", "pet_c", "krec", "kgw", "beta"]])
    m_own, m_src = mse(own), mse(src_params)
    # stronger DE budget to test whether the original calibration underfit
    from scipy.optimize import differential_evolution
    bounds = [(-2.0, 3.0), (0.5, 8.0), (50.0, 600.0), (0.05, 0.6),
              (0.02, 0.6), (0.005, 0.3), (1.0, 6.0)]
    res = differential_evolution(mse, bounds, seed=0, maxiter=60, popsize=10,
                                 tol=1e-5, polish=False, disp=False)
    m_strong = float(res.fun)
    row = dict(basin=r["basin"], train_mse_own=m_own, train_mse_source=m_src,
               train_mse_strong_de=m_strong,
               strong_params=[float(v) for v in res.x])
    out.append(row)
    print(json.dumps(row), flush=True)
with open(os.path.join(ROOT, "results", "exp12_pub_cal_audit.json"), "w") as f:
    json.dump(out, f, indent=2)
