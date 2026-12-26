"""Exp 4: damped double pendulum from a frozen undamped double pendulum."""
from __future__ import annotations
import json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (MLP, TrainConfig, eval_base, eval_rollout, rel_l2, set_seed,
                        train_blackbox, train_corrector, NeuralRK6, bb_rollout, curriculum,
                        FrozenSim)
from dmech.systems import (make_double_pendulum, double_pend_base, rk4_step,
                           reference_trajectory)
from dmech.symbolic import distill, distill_data, make_poly_fn
from dmech.defect import model_defect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(seed=0, dt=0.02, quick=False, damp=0.15):
    set_seed(seed)
    ref_f, sim, f_np = make_double_pendulum(dt, damp)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(20, 4))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    x0te = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(12, 4))
    Xte = reference_trajectory(f_np, x0te, dt, 200)

    scale = torch.tensor([1.2, 1.2, 3.0, 3.0])
    g = MLP(4, 4, width=96, depth=2, in_scale=scale)
    cfg = TrainConfig(horizons=curriculum(200), epochs_per_stage=50 if quick else 140,
                      lr=3e-3, batch=48)
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg, seed=seed)
    bb = NeuralRK6(4, width=96, dt=dt, in_scale=scale)
    train_blackbox(bb, Xtr, dt=dt, cfg=cfg, seed=seed + 1)

    H = 200
    p_base = eval_base(sim, torch.tensor(x0te), H)
    p_ours = eval_rollout(sim.step, g, torch.tensor(x0te), H, dt)
    p_bb = bb_rollout(bb, torch.tensor(x0te), H)
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))

    # symbolic identification of the *model defect* (see exp1/exp3): the
    # teacher-forced defect is the missing physics, whereas the trained
    # corrector also carries rollout compensation.  The network version is kept
    # as a comparison so the difference is visible rather than asserted.
    names = ["th1", "th2", "w1", "w2"]
    D = model_defect(sim, Xtr, dt)
    Xd = Xtr[:, :-1].reshape(-1, 4).numpy()
    Dd = D.reshape(-1, 4).numpy()
    rng2 = np.random.default_rng(seed)
    sel = rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)
    sym = distill_data(Xd[sel], Dd[sel], degree=1, names=names, tol=0.01, max_terms=3,
                       lam=0.02)
    sym_net = distill(g, Xd[rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)],
                      degree=1, names=names, tol=0.01, max_terms=3)

    def energy(s):
        th1, th2, w1, w2 = s.unbind(-1)
        T = 0.5 * (2 * w1 ** 2 + w2 ** 2 + 2 * w1 * w2 * torch.cos(th1 - th2))
        V = -9.80665 * (2 * torch.cos(th1) + torch.cos(th2))
        return T + V

    # re-injection: base field + the distilled defect, integrated with the same
    # RK4 stepper the frozen model uses
    poly = make_poly_fn(sym, degree=1, names=names)
    sim2 = FrozenSim(lambda x: rk4_step(lambda s: double_pend_base(s) + poly(s), x, dt),
                     "reinjected")
    p_re = eval_base(sim2, torch.tensor(x0te), H)
    # dissipation certificate: dE/dt must be <= 0 pointwise on the test states
    f_re = lambda s: double_pend_base(s) + poly(s)
    dEdt = (energy(Xte + dt * f_re(Xte)) - energy(Xte)) / dt

    res = dict(seed=seed, dt=dt, H=H, damp=damp,
               rel_l2_base=err(p_base), rel_l2_blackbox=err(p_bb), rel_l2_ours=err(p_ours),
               rel_l2_reinjected=err(p_re),
               symbolic=[s["expr"] for s in sym], symbolic_fit=[s["rel_fit"] for s in sym],
               symbolic_net=[s["expr"] for s in sym_net],
               symbolic_fit_net=[s["rel_fit"] for s in sym_net],
               recovered_damping=[sym[2]["coeffs"].get("w1", 0.0), sym[3]["coeffs"].get("w2", 0.0)],
               recovered_damping_net=[sym_net[2]["coeffs"].get("w1", 0.0),
                                      sym_net[3]["coeffs"].get("w2", 0.0)],
               max_dEdt_reinjected=float(dEdt.max()),
               energy_end_ref=float(energy(Xte[:, -1]).mean()),
               energy_end_base=float(energy(p_base[:, -1]).mean()),
               energy_end_ours=float(energy(p_ours[:, -1]).mean()))
    np.savez(os.path.join(ROOT, "results", f"exp4_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(), bb=p_bb.numpy(),
             reinjected=p_re.numpy())
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    seeds = (0,) if quick else (0, 1, 2)
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp4.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(r, flush=True)
