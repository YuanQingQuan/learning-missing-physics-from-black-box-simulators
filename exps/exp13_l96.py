"""Exp 13: two-scale Lorenz-96 subgrid closure (simulation, high-dim chaos).

Main line: recover a physical mechanism missing from a traditional simulation,
from limited observations.  Here the "traditional model" is the slow-only L96
equation -- it lacks the feedback from the unresolved fast variables.  The
reference is the full two-scale system; only the slow variables X are observed.
DeltaMech freezes the slow-only solver and learns the missing fast-feedback
tendency as a closure g(X).  This is the canonical subgrid-closure testbed and
extends the project from low-dim ODE / dissipative PDE to high-dim chaos.

Base   = slow-only L96 (no fast feedback), RK4.
Ref    = full two-scale L96 (K slow + K*J fast), RK4, slow X recorded.
Ours   = frozen slow-only step + learned local closure g(X).
BB     = black-box MLP replacing the whole tendency (same inputs, no prior).
Grey   = linear damping closure -a*X (a fitted scalar) -- a structure baseline.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (TrainConfig, FrozenSim, set_seed, train_corrector, rel_l2,
                        curriculum, eval_rollout, MLP, BoundedCorrector)
from dmech.pdeconv import PDECorrector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K, J = 16, 8
F, h, c, b = 10.0, 1.0, 10.0, 10.0
DT = 0.005          # internal RK4 step (fast time scale c=10)
SUB = 5             # output every SUB steps -> dt_out = 0.025
DT_OUT = DT * SUB


def _slow_tend(X):
    return torch.roll(X, 1, -1) * (torch.roll(X, -1, -1) - torch.roll(X, 2, -1)) - X + F


def _full_tend(X, Y):
    # Y: [B, K, J]
    coup = (h * c / J)
    dX = _slow_tend(X) - coup * Y.sum(-1)
    dY = (c * b * torch.roll(Y, -1, -1) * (torch.roll(Y, 1, -1) - torch.roll(Y, -2, -1))
          - c * Y + coup * X.unsqueeze(-1))
    return dX, dY


def _rk4_full(X, Y, dt):
    k1x, k1y = _full_tend(X, Y)
    k2x, k2y = _full_tend(X + 0.5 * dt * k1x, Y + 0.5 * dt * k1y)
    k3x, k3y = _full_tend(X + 0.5 * dt * k2x, Y + 0.5 * dt * k2y)
    k4x, k4y = _full_tend(X + dt * k3x, Y + dt * k3y)
    return (X + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x),
            Y + dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y))


def _rk4_slow(X, dt):
    k1 = _slow_tend(X)
    k2 = _slow_tend(X + 0.5 * dt * k1)
    k3 = _slow_tend(X + 0.5 * dt * k2)
    k4 = _slow_tend(X + dt * k3)
    return X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def slow_step(X):
    for _ in range(SUB):
        X = _rk4_slow(X, DT)
    return X


def gen_ref(seed, n_traj=6, spin=2000, rec=1200):
    rng = np.random.default_rng(seed)
    X = torch.tensor(rng.normal(0, 1, (n_traj, K)))
    Y = torch.tensor(rng.normal(0, 0.1, (n_traj, K, J)))
    for _ in range(spin):
        X, Y = _rk4_full(X, Y, DT)
    recs = []
    for i in range(rec):
        for _ in range(SUB):
            X, Y = _rk4_full(X, Y, DT)
        recs.append(X.clone())
        if not torch.isfinite(X).all():
            raise RuntimeError(f"L96 diverged at {i}")
    return torch.stack(recs, 1)        # [n_traj, rec, K]


def audit_twin():
    """torch RK4 full vs independent numpy RK4 twin must agree to round-off."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (1, K)); Y = rng.normal(0, 0.1, (1, K, J))
    Xt = torch.tensor(X); Yt = torch.tensor(Y)
    def np_tend(x, y):
        dx = np.roll(x, 1, -1) * (np.roll(x, -1, -1) - np.roll(x, 2, -1)) - x + F - (h * c / J) * y.sum(-1)
        dy = c * b * np.roll(y, -1, -1) * (np.roll(y, 1, -1) - np.roll(y, -2, -1)) - c * y + (h * c / J) * x[..., None]
        return dx, dy
    maxerr = 0.0
    for _ in range(200):
        k1x, k1y = np_tend(X, Y)
        k2x, k2y = np_tend(X + .5 * DT * k1x, Y + .5 * DT * k1y)
        k3x, k3y = np_tend(X + .5 * DT * k2x, Y + .5 * DT * k2y)
        k4x, k4y = np_tend(X + DT * k3x, Y + DT * k3y)
        X = X + DT / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        Y = Y + DT / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        Xt, Yt = _rk4_full(Xt, Yt, DT)
        maxerr = max(maxerr, float(np.abs(X - Xt.numpy()).max()))
    return maxerr


def run(seed=0, quick=False):
    t0 = time.time()
    set_seed(seed)
    cache = os.path.join(ROOT, "data", f"l96_ref_K{K}_J{J}_s{seed}.npz")
    if os.path.exists(cache):
        Xref = torch.tensor(np.load(cache)["X"])
    else:
        Xref = gen_ref(seed)
        np.savez_compressed(cache, X=Xref.numpy())
    half = Xref.shape[1] // 2
    Xtr = Xref[:, :half]
    Xte_src = Xref[:, half:]
    H = 200
    x0 = Xte_src[:, 0]                      # [n_traj, K]
    Xte = Xte_src[:, :H + 1]                # [n_traj, H+1, K]
    sim = FrozenSim(slow_step, "L96-slow-only")

    # local, translation-equivariant closure (matches L96's nearest-neighbour form)
    g = BoundedCorrector(PDECorrector(channels=1, width=32, depth=3, out_scale=1.0,
                                      dim=1, kernel=5), amplitude=2.0)
    class Wrap(torch.nn.Module):
        def __init__(self, inner): super().__init__(); self.inner = inner
        def forward(self, x): return self.inner(x.unsqueeze(-1))[..., 0]
    g = Wrap(g)
    cfg = TrainConfig(horizons=curriculum(H, base=(1, 5, 20, 50, 100)),
                      epochs_per_stage=12 if quick else 30, lr=1e-3, batch=8,
                      mode="map", clip=20.0, detach_every=10)
    train_corrector(sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)

    # black-box: MLP replacing the whole slow tendency increment (no frozen prior)
    bb = MLP(K, K, width=64, depth=3, out_scale=2.0, zero_init=False)
    cfgb = TrainConfig(horizons=curriculum(H, base=(1, 5, 20, 50, 100)),
                       epochs_per_stage=12 if quick else 30, lr=1e-3, batch=8,
                       mode="map", clip=20.0, detach_every=10)
    # bb is trained as a stand-alone map x_{k+1}=bb(x_k) via a zero base
    zero_sim = FrozenSim(lambda x: torch.zeros_like(x), "zero")
    train_corrector(zero_sim, bb, Xtr, dt=1.0, cfg=cfgb, seed=seed)

    p_base = sim.rollout(x0, H + 1)
    p_ours = eval_rollout(sim.step, g, x0, H, mode="map")
    p_bb = eval_rollout(zero_sim.step, bb, x0, H, mode="map")
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))

    def climate(p):
        return dict(mean=float(p.mean()), std=float(p.std()),
                    energy=float((p ** 2).mean()))
    res = dict(seed=seed, K=K, J=J, H=H, dt_out=DT_OUT,
               rel_l2_base=err(p_base), rel_l2_ours=err(p_ours), rel_l2_bb=err(p_bb),
               climate_ref=climate(Xte), climate_base=climate(p_base),
               climate_ours=climate(p_ours), climate_bb=climate(p_bb),
               twin_maxerr=audit_twin())
    np.savez(os.path.join(ROOT, "results", f"exp13_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(), bb=p_bb.numpy())
    print(f"seed{seed} done {time.time()-t0:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    sd = [int(x) for a in sys.argv if a.startswith("seed")
          for x in a.split("=", 1)[1].split(",")]
    seeds = sd if sd else ((0,) if quick else (0, 1, 2))
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp13.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print({k: v for k, v in r.items() if not k.startswith("climate")}, flush=True)