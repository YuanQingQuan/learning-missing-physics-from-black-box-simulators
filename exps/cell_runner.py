"""Run one (experiment, seed) cell and write its records as JSON.

Called by ``rerun_matrix.py`` in a single-threaded process.  Keeping one process
per cell is what makes the arms independent: every arm's weights are built after
``set_seed(arm_seed)``, so no arm's initialisation depends on how many random
draws an earlier arm happened to make (the v2 exp1 blackbox drift 0.111 -> 0.335
came from exactly that coupling).

Every experiment reports the SAME four arms where they exist:

    base        frozen incomplete simulator, no correction
    bb          capacity-matched purely data-driven propagator (NeuralRK6)
    ours        DeltaMech corrector around the frozen simulator
    reinjected  symbolic correction written back into the full field (if any)

All arms are trained with the shared ``dmech.core._select_snapshot`` selector.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)

from dmech.core import (MLP, TrainConfig, FrozenSim, set_seed, train_corrector,
                        train_blackbox, NeuralRK6, bb_rollout, eval_rollout,
                        eval_base, rel_l2, curriculum, TrustRegionGate)
from dmech.protocol import arm_seed


def _setup_exp1(seed, quick):
    from dmech.systems import make_pendulum, reference_trajectory
    dt = 0.05
    ref_f, sim, f_np = make_pendulum(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-2.5, -3.0], [2.5, 3.0], size=(24, 2))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    x0te = rng.uniform([-2.5, -3.0], [2.5, 3.0], size=(16, 2))
    Xte = reference_trajectory(f_np, x0te, dt, 200)
    scale = torch.tensor([2.0, 4.0])
    cfg = TrainConfig(horizons=curriculum(200),
                      epochs_per_stage=40 if quick else 120, lr=3e-3, batch=48)
    return dict(dt=dt, sim=sim, Xtr=Xtr, Xte=Xte, scale=scale, cfg=cfg,
                H=200, sim_factory=lambda: make_pendulum(dt)[1])


def _setup_exp2(seed, quick):
    from dmech.systems import make_lorenz_stenflo, reference_trajectory
    dt = 0.01
    ref_f, sim, f_np = make_lorenz_stenflo(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
    warm = reference_trajectory(f_np, x0, dt, 400)[:, -1]
    Xtr = reference_trajectory(f_np, warm.numpy(), dt, 600)
    x0te = reference_trajectory(
        f_np, rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(6, 4)),
        dt, 400)[:, -1].numpy()
    Xte = reference_trajectory(f_np, x0te, dt, 200)
    scale = torch.tensor([10.0, 15.0, 30.0, 10.0])
    cfg = TrainConfig(horizons=curriculum(200),
                      epochs_per_stage=30 if quick else 160, lr=3e-3, batch=48)
    return dict(dt=dt, sim=sim, Xtr=Xtr, Xte=Xte, scale=scale, cfg=cfg,
                H=200, sim_factory=lambda: make_lorenz_stenflo(dt)[1])


def _setup_exp3(seed, quick):
    from dmech.systems import make_glycolysis, reference_trajectory, rk4_step
    dt = 0.05
    ref_f, _, f_np = make_glycolysis(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([0.2, 0.3], [2.0, 2.5], size=(32, 2))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    dX = (Xtr[:, 2:] - Xtr[:, :-2]) / (2 * dt)
    Xc = Xtr[:, 1:-1]
    A = np.concatenate([Xc.reshape(-1, 2), np.ones((Xc.shape[0] * Xc.shape[1], 1))], 1)
    W = np.linalg.lstsq(A, dX.reshape(-1, 2), rcond=None)[0]
    At, ct = torch.tensor(W[:2].T), torch.tensor(W[2])
    base_f = lambda s: s @ At.T + ct
    sim = FrozenSim(lambda x: rk4_step(base_f, x, dt), "sindy-affine")
    x0te = rng.uniform([0.2, 0.3], [2.0, 2.5], size=(12, 2))
    Xte = reference_trajectory(f_np, x0te, dt, 200)
    scale = torch.tensor([3.0, 2.6])
    cfg = TrainConfig(horizons=curriculum(200, base=(1, 5, 10, 20, 40, 80, 140)),
                      epochs_per_stage=50 if quick else 140, lr=2e-3, batch=48,
                      clip=50.0)
    return dict(dt=dt, sim=sim, Xtr=Xtr, Xte=Xte, scale=scale, cfg=cfg,
                H=200, gate=True, sim_factory=lambda: sim)


def _setup_exp4(seed, quick):
    from dmech.systems import make_double_pendulum, reference_trajectory
    dt, damp = 0.02, 0.15
    ref_f, sim, f_np = make_double_pendulum(dt, damp)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(24, 4))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    x0te = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(16, 4))
    Xte = reference_trajectory(f_np, x0te, dt, 200)
    scale = torch.tensor([1.5, 1.5, 2.0, 2.0])
    cfg = TrainConfig(horizons=curriculum(200),
                      epochs_per_stage=40 if quick else 120, lr=2e-3, batch=48)
    return dict(dt=dt, sim=sim, Xtr=Xtr, Xte=Xte, scale=scale, cfg=cfg,
                H=200, sim_factory=lambda: make_double_pendulum(dt, damp)[1])


def _setup_exp5(seed, quick):
    from dmech.systems import make_morris_lecar, reference_trajectory
    from dmech.core import train_defect_regression
    dt = 1.0
    ref_f, sim, f_np = make_morris_lecar(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-40, 0.0], [10, 0.4], size=(16, 2))
    Xtr = reference_trajectory(f_np, x0, dt, 1200)
    x0te = rng.uniform([-40, 0.0], [10, 0.4], size=(10, 2))
    Xte = reference_trajectory(f_np, x0te, dt, 400)
    scale = torch.tensor([20.0, 0.3])
    cfg = TrainConfig(horizons=(1,), epochs_per_stage=200 if quick else 500,
                      lr=1e-3, batch=64, clip=20.0)
    cfg_bb = TrainConfig(horizons=(1, 5, 20, 50, 100, 200),
                         epochs_per_stage=15 if quick else 25,
                         lr=3e-4, batch=24, clip=10.0, detach_every=10)
    return dict(dt=dt, sim=sim, Xtr=Xtr, Xte=Xte, scale=scale, cfg=cfg,
                cfg_bb=cfg_bb, H=400, defect_reg=True,
                epochs_defect=800 if quick else 3000,
                sim_factory=lambda: make_morris_lecar(dt)[1])


SETUP = dict(exp1=_setup_exp1, exp2=_setup_exp2, exp3=_setup_exp3,
             exp4=_setup_exp4, exp5=_setup_exp5)


def spike_count(V, thresh=0.0):
    V = np.asarray(V)
    above = V > thresh
    return int(np.sum((~above[:-1]) & above[1:]))


def run(exp, seed, quick=False):
    s = SETUP[exp](seed, quick)
    dt, Xtr, Xte, scale, cfg, H = (s["dt"], s["Xtr"], s["Xte"], s["scale"],
                                   s["cfg"], s["H"])
    sim = s["sim"]
    rec = dict(exp=exp, seed=seed, dt=dt, H=H)

    # ---- base: frozen incomplete simulator, no fit at all ----------------
    p_base = eval_base(sim, Xte[:, 0], H)
    rec["rel_l2_base"] = float(rel_l2(p_base[:, 1:], Xte[:, 1:]))

    # ---- ours: DeltaMech corrector ---------------------------------------
    set_seed(arm_seed(seed, "ours"))
    inner = MLP(Xtr.shape[-1], Xtr.shape[-1], width=128 if exp == "exp3" else 64,
                depth=3 if exp == "exp3" else 2, in_scale=scale)
    g = TrustRegionGate(inner, Xtr, margin=0.15) if s.get("gate") else inner
    if s.get("defect_reg"):
        from dmech.core import train_defect_regression
        train_defect_regression(sim, inner, Xtr, dt=dt,
                                epochs=s["epochs_defect"], lr=2e-3,
                                batch=1024, seed=arm_seed(seed, "ours"))
        # the defect regression above is fitted on ``inner``; the gate (if any)
        # is applied only at rollout time, so train the residual refinement on g
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg, seed=arm_seed(seed, "ours"))
    p_ours = eval_rollout(sim.step, g, Xte[:, 0], H, dt)
    rec["rel_l2_ours"] = float(rel_l2(p_ours[:, 1:], Xte[:, 1:]))

    # ---- bb: capacity-matched purely data-driven propagator ---------------
    set_seed(arm_seed(seed, "bb"))          # seed BEFORE construction
    bb = NeuralRK6(Xtr.shape[-1], width=64, dt=dt, in_scale=scale)
    bb_cfg = s.get("cfg_bb", cfg)
    train_blackbox(bb, Xtr, dt=dt, cfg=bb_cfg, seed=arm_seed(seed, "bb"))
    p_bb = bb_rollout(bb, Xte[:, 0], H)
    rec["rel_l2_blackbox"] = float(rel_l2(p_bb[:, 1:], Xte[:, 1:]))

    if exp == "exp5":
        rec["spikes_ref"] = [spike_count(t[:, 0]) for t in Xte.numpy()]
        rec["spikes_base"] = [spike_count(t[:, 0]) for t in p_base.numpy()]
        rec["spikes_ours"] = [spike_count(t[:, 0]) for t in p_ours.numpy()]
        rec["spikes_bb"] = [spike_count(t[:, 0]) for t in p_bb.numpy()]
        rec["vmax_ref"] = float(Xte[..., 0].max())
        rec["vmax_ours"] = float(p_ours[..., 0].max())
    return rec


def main():
    exp, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    quick = "--quick" in sys.argv
    rec = run(exp, seed, quick)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    print(json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
