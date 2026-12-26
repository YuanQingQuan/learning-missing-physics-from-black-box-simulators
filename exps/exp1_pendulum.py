"""Exp 1: recover the missing dissipation of a damped pendulum from an
undamped frozen simulator.  Also tests symbolic re-injection of the discovered
mechanism into the original equations."""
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
from dmech.systems import make_pendulum, pend_ref, rk4_step, reference_trajectory
from dmech.defect import separate_defect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(seed=0, dt=0.05, quick=False):
    set_seed(seed)
    ref_f, sim, f_np = make_pendulum(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-2.5, -3.0], [2.5, 3.0], size=(24, 2))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    x0te = rng.uniform([-2.5, -3.0], [2.5, 3.0], size=(16, 2))
    Xte = reference_trajectory(f_np, x0te, dt, 200)

    scale = torch.tensor([2.0, 4.0])
    g = MLP(2, 2, width=64, depth=2, in_scale=scale)
    cfg = TrainConfig(horizons=curriculum(200),
                      epochs_per_stage=40 if quick else 120, lr=3e-3, batch=48)
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg, seed=seed)

    bb = NeuralRK6(2, width=64, dt=dt, in_scale=scale)
    train_blackbox(bb, Xtr, dt=dt, cfg=cfg, seed=seed + 1)

    H = 200
    p_base = eval_base(sim, torch.tensor(x0te), H)
    p_ours = eval_rollout(sim.step, g, torch.tensor(x0te), H, dt)
    p_bb = bb_rollout(bb, torch.tensor(x0te), H)

    def err(p):
        return float(rel_l2(p[:, 1:], Xte[:, 1:]))

    # ---- symbolic distillation of the model defect -------------------------
    # Three sources are compared on identical basis functions and identical
    # sample points:
    #   net   : the learned network output  (what v1 distilled)
    #   D_h   : the teacher-forced one-step defect of the frozen simulator
    #   g_phys: the same defect with the integrator truncation removed by a
    #           two-step-size Richardson elimination (dmech.defect)
    # Fitting the network output mixes the physical term with whatever
    # compensation the rollout training added; fitting the defect does not.
    sim_half = make_pendulum(dt / 2.0)[1]
    g_phys, D_h, D_h2 = separate_defect(sim, sim_half, Xtr, dt)
    Xs = Xtr[:, :-1].reshape(-1, 2)
    sel = torch.tensor(np.random.default_rng(seed).choice(len(Xs), min(4000, len(Xs)),
                                                          replace=False))
    grid = Xs[sel]
    A = torch.stack([torch.ones(len(grid)), grid[:, 0], grid[:, 1],
                     torch.sin(grid[:, 0]), grid[:, 0] ** 2, grid[:, 1] ** 2], 1)
    with torch.no_grad():
        gv = g(grid)
    c_th = torch.linalg.lstsq(A, g_phys.reshape(-1, 2)[sel][:, 0:1]).solution.squeeze()
    c_om = torch.linalg.lstsq(A, g_phys.reshape(-1, 2)[sel][:, 1:2]).solution.squeeze()
    c_om_net = torch.linalg.lstsq(A, gv[:, 1:2]).solution.squeeze()
    c_om_d1 = torch.linalg.lstsq(A, D_h.reshape(-1, 2)[sel][:, 1:2]).solution.squeeze()
    dom = float(c_om[2])
    dom_net, dom_d1 = float(c_om_net[2]), float(c_om_d1[2])

    def _poly(s, c):
        th, om = s[..., 0], s[..., 1]
        return (c[0] + c[1] * th + c[2] * om + c[3] * torch.sin(th)
                + c[4] * th ** 2 + c[5] * om ** 2)

    def reinjected_full(s):
        th, om = s[..., 0], s[..., 1]
        return torch.stack([om + _poly(s, c_th),
                            -9.80665 * torch.sin(th) + _poly(s, c_om)], -1)

    def reinjected(s):
        th, om = s[..., 0], s[..., 1]
        return torch.stack([om, -9.80665 * torch.sin(th) + dom * om], -1)

    def reinjected_net(s):
        th, om = s[..., 0], s[..., 1]
        return torch.stack([om, -9.80665 * torch.sin(th) + dom_net * om], -1)

    sim2 = FrozenSim(lambda x: rk4_step(reinjected, x, dt), "reinjected")
    p_re = eval_base(sim2, torch.tensor(x0te), H)
    sim3 = FrozenSim(lambda x: rk4_step(reinjected_full, x, dt), "reinjected-full")
    p_re_full = eval_base(sim3, torch.tensor(x0te), H)
    sim4 = FrozenSim(lambda x: rk4_step(reinjected_net, x, dt), "reinjected-net")
    p_re_net = eval_base(sim4, torch.tensor(x0te), H)

    # dissipation diagnostic: energy decay rate over the test rollout
    def energy(x):
        return 0.5 * x[..., 1] ** 2 + 9.80665 * (1 - torch.cos(x[..., 0]))

    res = dict(seed=seed, dt=dt, H=H,
               rel_l2_base=err(p_base), rel_l2_blackbox=err(p_bb),
               rel_l2_ours=err(p_ours), rel_l2_reinjected=err(p_re),
               rel_l2_reinjected_full=err(p_re_full), rel_l2_reinjected_net=err(p_re_net),
               discovered_damping_coeff=dom, true_damping=-0.3,
               discovered_damping_from_network=dom_net,
               discovered_damping_from_defect=dom_d1,
               energy_end_ref=float(energy(Xte[:, -1]).mean()),
               energy_end_base=float(energy(p_base[:, -1]).mean()),
               energy_end_ours=float(energy(p_ours[:, -1]).mean()),
               # dissipation certificate: for the reinjected field dE/dt = dom*om^2,
               # so dom < 0 makes dE/dt <= 0 identically.  This is the analytic
               # certificate, verified numerically on the test states.
               max_dEdt_reinjected=float((dom * Xte[..., 1] ** 2).max()),
               coef_omega=[float(v) for v in c_om])
    np.savez(os.path.join(ROOT, "results", f"exp1_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(),
             bb=p_bb.numpy(), reinjected=p_re.numpy(), reinjected_full=p_re_full.numpy(),
             reinjected_net=p_re_net.numpy())
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    out = [run(seed=s, quick=quick) for s in (0, 1, 2)]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp1.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "coef_omega"})
