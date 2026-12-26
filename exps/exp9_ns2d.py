"""Exp 9: 2-D incompressible Navier-Stokes (vorticity form).
Base = incomplete physics keeping only the viscous term (no advection).
Target = recover the missing transport and the flow statistics.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (TrainConfig, FrozenSim, set_seed, train_corrector, rel_l2,
                        curriculum, eval_rollout)
from dmech.pde import SpectralNS2D, energy_spectrum
from dmech.pdeconv import (SpectralCorrector, SpectralBackscatter, TwoPart,
                           enstrophy_loss)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def random_ic(n, rng, kmax=6, amp=1.0):
    w = torch.zeros(n, n)
    for _ in range(12):
        kx, ky = rng.integers(-kmax, kmax + 1, 2)
        if kx == 0 and ky == 0:
            continue
        ph = rng.uniform(0, 2 * np.pi)
        x = torch.linspace(0, 2 * np.pi, n + 1)[:-1]
        X, Y = torch.meshgrid(x, x, indexing="ij")
        w += amp * rng.uniform(0.5, 1.5) * torch.cos(kx * X + ky * Y + ph)
    return w - w.mean()


def rollout_solver(solver, w0, T):
    ws, w = [w0], w0
    for _ in range(T):
        w = solver.step(w)
        ws.append(w)
    return torch.stack(ws)


def run(seed=0, n=64, nu=1e-2, dt=0.05, quick=False, closure="twopart", aux=0.3):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    T = 120 if quick else 200
    ntr = 4 if quick else 8
    nte = 3
    full = SpectralNS2D(n=n, nu=nu, dt=dt, viscous_only=False)
    base = SpectralNS2D(n=n, nu=nu, dt=dt, viscous_only=True)
    sim = FrozenSim(lambda w: base.step(w), "viscous-only-NS")

    ics = [random_ic(n, rng) for _ in range(ntr + nte)]
    refs = torch.stack([rollout_solver(full, w, T) for w in ics])   # [N, T+1, n, n]
    Xtr, Xte = refs[:ntr], refs[ntr:]

    # Two-component closure.  Component 1 is the verified skew-adjoint transport
    # (redistributes enstrophy, conserves it to 1e-11); component 2 is a
    # non-negative per-band backscatter that restores what a coarse solve
    # over-dissipates.  Measured history: transport alone rel-L2 1.047 and
    # enstrophy 0.0706 vs 0.1265 reference (too dissipative); a free-form
    # high-band CNN with an enstrophy-preserving projection was worse still
    # (1.18-2.82).  Either component alone loses, the pair is the closure.
    # a_max=0.5 gave g ~ 0.1*w per step at the initial logit (1.1x every step);
    # the learned-transport half also went non-finite on this solver.  Both are
    # replaced by the frozen prior's own closure (SpectralCorrector, which is
    # what v1 used) plus the backscatter -- the honest ablation is "v1 + one
    # extra component", not "swap the whole closure".
    # NOTE: the previous "backscatter gain ~ 0" history was an artefact of a
    # 1/n^2 normalisation bug in SpectralBackscatter (fixed in pdeconv.py);
    # a_max here is now a per-step fraction, physically scaled by nu*k^2*dt
    # (0.05 .. 0.11 at the contributing bands for nu=1e-2, dt=0.05).
    if closure == "spec":
        # v1 closure + enstrophy auxiliary: SpectralCorrector is sign-free, so
        # the statistics can be corrected without an explicit backscatter
        # component.  Tests whether the rel-L2 regression of TwoPart came from
        # the backscatter or from the aux weight.
        g = SpectralCorrector(n, width=24, depth=3, out_scale=0.02)
    else:
        g = TwoPart(SpectralCorrector(n, width=24, depth=3, out_scale=0.02),
                    SpectralBackscatter(n, nband=10, a_max=0.05, kmin_frac=0.15,
                                        init_logit=-2.0))
    cfg = TrainConfig(horizons=curriculum(T, base=(1, 2, 5, 10, 20, 40, 80)),
                      epochs_per_stage=20 if quick else 60, lr=2e-3, batch=2,
                      mode="map", clip=20.0, detach_every=5,
                      aux_weight=aux, aux_loss=enstrophy_loss)
    train_corrector(sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)

    x0 = Xte[:, 0]
    p_base = sim.rollout(x0, T + 1)
    p_ours = eval_rollout(sim.step, g, x0, T, mode="map")
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))

    kb, sb = energy_spectrum(Xte[0, -1])
    _, sbase = energy_spectrum(p_base[0, -1])
    _, sours = energy_spectrum(p_ours[0, -1])
    spec_err = lambda s: float(np.linalg.norm(np.log(s[1:20] + 1e-12) - np.log(sb[1:20] + 1e-12)) /
                               np.linalg.norm(np.log(sb[1:20] + 1e-12)))
    en = lambda w: float(0.5 * (w ** 2).mean())
    res = dict(seed=seed, n=n, nu=nu, dt=dt, T=T, closure=closure, aux_weight=aux,
               rel_l2_base=err(p_base), rel_l2_ours=err(p_ours),
               spectrum_relerr_base=spec_err(sbase), spectrum_relerr_ours=spec_err(sours),
               enstrophy_ref=en(Xte[:, -1]), enstrophy_base=en(p_base[:, -1]),
               enstrophy_ours=en(p_ours[:, -1]),
               backscatter_band_gains=(g.second.band_gains()
                                       if hasattr(g, "second") else None))
    tag = "" if (closure == "twopart" and aux == 0.3) else f"_{closure}_a{aux}"
    np.savez(os.path.join(ROOT, "results", f"exp9{tag}_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(),
             k=kb, spec_ref=sb, spec_base=sbase, spec_ours=sours)
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    closure = next((a.split("=")[1] for a in sys.argv if a.startswith("closure=")), "twopart")
    aux = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("aux=")), 0.3)
    seeds = tuple(int(x) for a in sys.argv if a.startswith("seed")
                  for x in a.split("=", 1)[1].split(",")) or ((0,) if quick else (0, 1))
    out = [run(seed=s, quick=quick, closure=closure, aux=aux) for s in seeds]
    tag = "" if (closure == "twopart" and aux == 0.3) else f"_{closure}_a{aux}"
    out_name = next((a.split("=")[1] for a in sys.argv if a.startswith("out=")),
                    f"exp9{tag}.json")
    with open(os.path.join(ROOT, "results", out_name), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(r, flush=True)
