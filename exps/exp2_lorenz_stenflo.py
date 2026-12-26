"""Exp 2: Lorenz-Stenflo.  Frozen 3-D Lorenz + frozen 4th coordinate.
Recover the missing coupling, distil it symbolically and re-inject into the ODE.
Reports Lyapunov spectrum, correlation dimension and approximate entropy.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (MLP, TrainConfig, eval_base, eval_rollout, rel_l2, set_seed,
                        train_blackbox, train_corrector, NeuralRK6, FrozenSim, bb_rollout,
                        curriculum)
from dmech.systems import make_lorenz_stenflo, ls_ref, LS, rk4_step, reference_trajectory
from dmech.symbolic import distill, distill_data
from dmech.defect import model_defect
from dmech.diagnostics import (lyapunov_spectrum, correlation_dimension,
                               approximate_entropy, is_fixed_point)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(seed=0, dt=0.01, quick=False):
    set_seed(seed)
    ref_f, sim, f_np = make_lorenz_stenflo(dt)
    rng = np.random.default_rng(seed)
    # start near the attractor: burn in the reference system
    x0 = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
    warm = reference_trajectory(f_np, x0, dt, 400)[:, -1]
    Xtr = reference_trajectory(f_np, warm.numpy(), dt, 600)
    x0te = reference_trajectory(f_np, rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(6, 4)),
                                dt, 400)[:, -1].numpy()
    Xte = reference_trajectory(f_np, x0te, dt, 200)

    scale = torch.tensor([10.0, 15.0, 30.0, 10.0])
    g = MLP(4, 4, width=96, depth=2, in_scale=scale)
    cfg = TrainConfig(horizons=curriculum(200),
                      epochs_per_stage=60 if quick else 160, lr=3e-3, batch=48)
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg, seed=seed)

    bb = NeuralRK6(4, width=96, dt=dt, in_scale=scale)
    train_blackbox(bb, Xtr, dt=dt, cfg=cfg, seed=seed + 1)

    H = 200
    p_base = eval_base(sim, torch.tensor(x0te), H)
    p_ours = eval_rollout(sim.step, g, torch.tensor(x0te), H, dt)
    p_bb = bb_rollout(bb, torch.tensor(x0te), H)

    def err(p):
        return float(rel_l2(p[:, 1:], Xte[:, 1:]))

    # ---- symbolic identification of the *model defect* ---------------------
    # v1 distilled the trained corrector; a rollout-trained corrector is the
    # physical coupling plus rollout compensation, and the recovered coupling
    # varied across seeds.  The teacher-forced defect is the object the frozen
    # model is actually missing (see exp1/exp3 for the same change).
    names4 = ["x", "y", "z", "w"]
    D = model_defect(sim, Xtr, dt)
    Xd = Xtr[:, :-1].reshape(-1, 4).numpy()
    Dd = D.reshape(-1, 4).numpy()
    rng2 = np.random.default_rng(seed)
    sel = rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)
    sym = distill_data(Xd[sel], Dd[sel], degree=2, names=names4, tol=0.02, max_terms=4,
                       lam=0.02)
    sym_net = distill(g, Xd[rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)],
                      degree=2, names=names4, tol=0.02, max_terms=4)

    cx = sym[0]["coeffs"]
    cw = sym[3]["coeffs"]
    a_s = cx.get("w", 0.0)          # coefficient of w in dx
    k_s = cw.get("x", 0.0)          # coefficient of x in dw
    r_s = -cw.get("w", 0.0)         # dw = -k x - r w
    # network-distilled coupling, kept for comparison
    a_n, k_n, r_n = (sym_net[0]["coeffs"].get("w", 0.0),
                     sym_net[3]["coeffs"].get("x", 0.0),
                     -sym_net[3]["coeffs"].get("w", 0.0))

    def reinjected(s):
        x, y, z, w = s.unbind(-1)
        p = LS
        return torch.stack([p["a"] * (y - x) + a_s * w,
                            p["c"] * x - y - x * z,
                            x * y - p["b"] * z,
                            k_s * x - r_s * w], -1)

    sim2 = FrozenSim(lambda v: rk4_step(reinjected, v, dt), "reinjected")
    p_re = eval_base(sim2, torch.tensor(x0te), H)

    # ---- long-run invariant statistics ------------------------------------
    Nlong = 12000
    x_init = x0te[0]
    traj_ref = reference_trajectory(f_np, [x_init], dt, Nlong)[0].numpy()
    f_base = lambda y: sim.step(torch.tensor(y)).numpy()
    f_ours = lambda y: (sim.step(torch.tensor(y)) + dt * g(torch.tensor(y))).detach().numpy()

    def roll(f, x0, n):
        out = [x0]
        for _ in range(n):
            out.append(f(out[-1]))
        return np.array(out)

    traj_base = roll(f_base, x_init, Nlong)
    traj_ours = roll(f_ours, x_init, Nlong)

    def stats(tr):
        return dict(fixed_point=is_fixed_point(tr),
                    corr_dim=correlation_dimension(tr[2000:]),
                    apen=approximate_entropy(tr[2000:, 0][:1500]))

    NL = 8000 if quick else 20000
    lam_ref = lyapunov_spectrum(f_np, x_init, dt, NL, transient=5000)
    lam_ours = lyapunov_spectrum(f_ours, x_init, dt, NL, transient=5000, is_map=True)
    lam_base = lyapunov_spectrum(f_base, x_init, dt, NL, transient=5000, is_map=True)
    # the symbolically re-injected model is a complete ODE, so its Lyapunov
    # spectrum should match the reference up to the accuracy of the recovered
    # coupling coefficients -- this is the point of symbolic re-injection, and
    # it is a far stricter test than the trajectory error
    f_re = lambda y: sim2.step(torch.tensor(y)).numpy()
    lam_re = lyapunov_spectrum(f_re, x_init, dt, NL, transient=5000, is_map=True)

    res = dict(seed=seed, dt=dt, H=H,
               rel_l2_base=err(p_base), rel_l2_blackbox=err(p_bb),
               rel_l2_ours=err(p_ours), rel_l2_reinjected=err(p_re),
               symbolic=[s["expr"] for s in sym],
               symbolic_fit=[s["rel_fit"] for s in sym],
               symbolic_net=[s["expr"] for s in sym_net],
               recovered=dict(a_s=a_s, k_s=k_s, r_s=r_s,
                              true=dict(s=LS["s"], k=1.0, r=LS["a"])),
               recovered_net=dict(a_s=a_n, k_s=k_n, r_s=r_n),
               lmax_ref=float(lam_ref[0]), lmax_base=float(lam_base[0]),
               lmax_ours=float(lam_ours[0]), lmax_reinjected=float(lam_re[0]),
               lmax_rel_err_base=float(abs(lam_base[0] - lam_ref[0]) / abs(lam_ref[0])),
               lmax_rel_err_ours=float(abs(lam_ours[0] - lam_ref[0]) / abs(lam_ref[0])),
               lmax_rel_err_reinjected=float(abs(lam_re[0] - lam_ref[0]) / abs(lam_ref[0])),
               # the sum of the spectrum is the phase-space divergence, which is
               # exactly -(a + 1 + b) for Lorenz-Stenflo and is unaffected by a
               # state-dependent correction only if tr(J_g) = 0
               sum_lyap=dict(ref=float(lam_ref.sum()), base=float(lam_base.sum()),
                             ours=float(lam_ours.sum()), reinjected=float(lam_re.sum()),
                             theory=float(-(LS["a"] + 1.0 + LS["b"]))),
               stats_ref=stats(traj_ref), stats_base=stats(traj_base), stats_ours=stats(traj_ours))
    np.savez(os.path.join(ROOT, "results", f"exp2_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(),
             bb=p_bb.numpy(), reinjected=p_re.numpy(),
             long_ref=traj_ref[::4], long_base=traj_base[::4], long_ours=traj_ours[::4],
             lam_ref=lam_ref, lam_base=lam_base, lam_ours=lam_ours, lam_reinjected=lam_re)
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    seeds = (0,) if quick else (0, 1, 2)
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp2.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(json.dumps(r, indent=1)[:2200], flush=True)
