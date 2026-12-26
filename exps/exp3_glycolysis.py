"""Exp 3: glycolytic (Sel'kov) oscillator.
Base = affine SINDy model identified from data (linear library only).
Target = restore the nonlinear x^2 y autocatalytic term.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (MLP, TrainConfig, eval_base, eval_rollout, rel_l2, set_seed,
                        train_blackbox, train_corrector, NeuralRK6, FrozenSim, bb_rollout,
                        curriculum, TrustRegionGate)
from dmech.systems import make_glycolysis, selkov_ref, rk4_step, reference_trajectory
from dmech.symbolic import distill, distill_data
from dmech.defect import model_defect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_affine_sindy(X, dt):
    """Identify dX/dt ~ A x + c by finite differences + least squares (linear lib)."""
    dX = (X[:, 2:] - X[:, :-2]) / (2 * dt)
    Xc = X[:, 1:-1]
    A = np.concatenate([Xc.reshape(-1, 2), np.ones((Xc.shape[0] * Xc.shape[1], 1))], 1)
    Y = dX.reshape(-1, 2)
    W = np.linalg.lstsq(A, Y, rcond=None)[0]
    return W[:2].T, W[2]


def run(seed=0, dt=0.05, quick=False):
    set_seed(seed)
    ref_f, _, f_np = make_glycolysis(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([0.2, 0.3], [2.0, 2.5], size=(32, 2))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    A, c = fit_affine_sindy(Xtr.numpy(), dt)
    At, ct = torch.tensor(A), torch.tensor(c)

    def base_f(s):
        return s @ At.T + ct

    sim = FrozenSim(lambda x: rk4_step(base_f, x, dt), "sindy-affine")
    x0te = rng.uniform([0.2, 0.3], [2.0, 2.5], size=(12, 2))
    Xte = reference_trajectory(f_np, x0te, dt, 200)

    scale = torch.tensor([3.0, 2.6])
    g = TrustRegionGate(MLP(2, 2, width=128, depth=3, in_scale=scale), Xtr, margin=0.15)
    cfg = TrainConfig(horizons=curriculum(200, base=(1, 5, 10, 20, 40, 80, 140)),
                      epochs_per_stage=50 if quick else 140,
                      lr=2e-3, batch=48, clip=50.0)
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg, seed=seed)
    bb = NeuralRK6(2, width=64, dt=dt, in_scale=scale)
    train_blackbox(bb, Xtr, dt=dt, cfg=cfg, seed=seed + 1)

    H = 200
    p_base = eval_base(sim, torch.tensor(x0te), H)
    p_ours = eval_rollout(sim.step, g, torch.tensor(x0te), H, dt)
    p_bb = bb_rollout(bb, torch.tensor(x0te), H)
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))

    # ---- symbolic identification of the *model defect* ---------------------
    # v1 distilled the trained network output.  A rollout-trained corrector is
    # the physical term plus whatever compensation the optimiser added, so the
    # recovered x^2 y coefficients drifted between seeds (0.63/-1.07, 0.85/...).
    # The teacher-forced defect D = (x_{k+1} - S(x_k))/dt is exactly the object
    # the frozen model is missing, and it is seed-independent.
    D = model_defect(sim, Xtr, dt)
    Xd = Xtr[:, :-1].reshape(-1, 2).numpy()
    Dd = D.reshape(-1, 2).numpy()
    rng2 = np.random.default_rng(seed)
    sel2 = rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)
    sym = distill_data(Xd[sel2], Dd[sel2], degree=3, names=["x", "y"], tol=0.01,
                       max_terms=8, lam=0.02)
    inner = g.inner if isinstance(g, TrustRegionGate) else g
    sym_net = distill(inner, Xd[rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)],
                      degree=3, names=["x", "y"], tol=0.01, max_terms=8)

    # re-injection: add the *whole* distilled correction to the affine base.
    # Adding only the x*x*y term double-counts the nonlinearity the affine fit
    # already absorbed, which makes the re-injected model worse than the base.
    from dmech.symbolic import make_poly_fn
    cxx_y0 = sym[0]["coeffs"].get("x*x*y", 0.0)
    cxx_y1 = sym[1]["coeffs"].get("x*x*y", 0.0)
    poly = make_poly_fn(sym, degree=3, names=["x", "y"])
    # the distilled polynomial is only valid where it was fitted; outside the
    # visited state box a cubic extrapolates violently, so the re-injected model
    # gets the same trust-region gate as the neural corrector
    _flat = Xtr.reshape(-1, 2)
    _lo, _hi = _flat.min(0).values, _flat.max(0).values
    _span = (_hi - _lo).clamp_min(1e-6)
    _lo, _hi = _lo - 0.25 * _span, _hi + 0.25 * _span
    with torch.no_grad():
        _gmax = D.abs().reshape(-1, 2).max(0).values.clamp_min(1e-6) * 1.5

    def reinj(s):
        d = (torch.maximum(_lo - s, s - _hi) / _span).clamp_min(0.0)
        gate = torch.exp(-4.0 * (d ** 2).sum(-1, keepdim=True))
        # cap the symbolic term at the amplitude the neural correction actually
        # used on the training distribution: a cubic fitted on a bounded set has
        # no licence to produce arbitrarily large tendencies outside it
        nl = torch.clamp(gate * poly(s), -_gmax, _gmax)
        return s @ At.T + ct + nl

    sim2 = FrozenSim(lambda v: rk4_step(reinj, v, dt), "reinjected")
    p_re = eval_base(sim2, torch.tensor(x0te), H)

    res = dict(seed=seed, dt=dt, H=H, rel_l2_base=err(p_base), rel_l2_blackbox=err(p_bb),
               rel_l2_ours=err(p_ours), rel_l2_reinjected=err(p_re),
               affine_A=A.tolist(), affine_c=c.tolist(),
               symbolic=[s["expr"] for s in sym], symbolic_fit=[s["rel_fit"] for s in sym],
               symbolic_net=[s["expr"] for s in sym_net],
               symbolic_fit_net=[s["rel_fit"] for s in sym_net],
               recovered_xxy=[cxx_y0, cxx_y1], true_xxy=[1.0, -1.0],
               recovered_xxy_net=[sym_net[0]["coeffs"].get("x*x*y", 0.0),
                                  sym_net[1]["coeffs"].get("x*x*y", 0.0)])
    np.savez(os.path.join(ROOT, "results", f"exp3_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(), bb=p_bb.numpy(),
             reinjected=p_re.numpy())
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    seeds = (0,) if quick else (0, 1, 2)
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp3.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print({k: v for k, v in r.items() if k not in ("affine_A", "affine_c")}, flush=True)
