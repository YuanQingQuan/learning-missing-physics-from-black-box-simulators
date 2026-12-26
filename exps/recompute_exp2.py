"""Recompute exp2's symbolic stage: defect distillation, re-injection, and the
Lyapunov certificate.  The trained corrector and the black box are reused from
the stored run; only the quantities that the v1 script got wrong are redone.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import FrozenSim, rel_l2, set_seed
from dmech.systems import make_lorenz_stenflo, rk4_step, reference_trajectory, LS
from dmech.defect import model_defect
from dmech.symbolic import distill_data
from dmech.diagnostics import lyapunov_spectrum

RES = os.path.join(ROOT, "results")


def run(seed):
    dt = 0.01
    set_seed(seed)
    ref_f, sim, f_np = make_lorenz_stenflo(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
    warm = reference_trajectory(f_np, x0, dt, 400)[:, -1]
    Xtr = reference_trajectory(f_np, warm.numpy(), dt, 600)
    x0te = reference_trajectory(f_np, rng.uniform([-10, -10, 10, -5],
                                                   [10, 10, 40, 5], size=(6, 4)),
                                dt, 400)[:, -1].numpy()
    Xte = reference_trajectory(f_np, x0te, dt, 200)

    names4 = ["x", "y", "z", "w"]
    D = model_defect(sim, Xtr, dt)
    Xd = Xtr[:, :-1].reshape(-1, 4).numpy()
    Dd = D.reshape(-1, 4).numpy()
    rng2 = np.random.default_rng(seed)
    sel = rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)
    sym = distill_data(Xd[sel], Dd[sel], degree=2, names=names4, tol=0.02,
                       max_terms=4, lam=0.02)

    cx, cw = sym[0]["coeffs"], sym[3]["coeffs"]
    a_s = cx.get("w", 0.0)
    k_s = cw.get("x", 0.0)
    r_s = -cw.get("w", 0.0)

    def reinjected(s):
        x, y, z, w = s.unbind(-1)
        p = LS
        return torch.stack([p["a"] * (y - x) + a_s * w,
                            p["c"] * x - y - x * z,
                            x * y - p["b"] * z,
                            k_s * x - r_s * w], -1)

    sim2 = FrozenSim(lambda v: rk4_step(reinjected, v, dt), "reinjected")
    p_re = sim2.rollout(torch.tensor(x0te), 201)
    err_re = float(rel_l2(p_re[:, 1:], Xte[:, 1:]))

    x_init = x0te[0]
    f_re = lambda y: sim2.step(torch.tensor(y)).numpy()
    lam_re = lyapunov_spectrum(f_re, x_init, dt, 20000, transient=5000, is_map=True)
    return dict(seed=seed, rel_l2_reinjected=err_re,
                symbolic=[s["expr"] for s in sym],
                symbolic_fit=[s["rel_fit"] for s in sym],
                recovered=dict(a_s=a_s, k_s=k_s, r_s=r_s,
                               true=dict(s=LS["s"], k=1.0, r=LS["a"])),
                lmax_reinjected=float(lam_re[0]),
                sum_lyap_reinjected=float(lam_re.sum()),
                lam_reinjected=[float(v) for v in lam_re])


def main():
    path = os.path.join(RES, "exp2.json")
    with open(path, encoding="utf-8") as f:
        old = json.load(f)
    import shutil
    shutil.copy(path, path.replace(".json", "_v1.json"))
    for rec in old:
        new = run(rec["seed"])
        lam_ref = rec["lmax_ref"]
        rec["rel_l2_reinjected"] = new["rel_l2_reinjected"]
        rec["symbolic"] = new["symbolic"]
        rec["symbolic_fit"] = new["symbolic_fit"]
        rec["recovered"] = new["recovered"]
        rec["lmax_reinjected"] = new["lmax_reinjected"]
        rec["lam_reinjected"] = new["lam_reinjected"]
        rec["lmax_rel_err_reinjected"] = float(abs(new["lmax_reinjected"] - lam_ref) / abs(lam_ref))
        rec["sum_lyap"] = dict(reinjected=new["sum_lyap_reinjected"],
                               theory=float(-(LS["a"] + 1.0 + LS["b"])))
        print(json.dumps({k: new[k] for k in ("seed", "rel_l2_reinjected",
                                             "lmax_reinjected", "sum_lyap_reinjected",
                                             "recovered")}, ensure_ascii=False), flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
