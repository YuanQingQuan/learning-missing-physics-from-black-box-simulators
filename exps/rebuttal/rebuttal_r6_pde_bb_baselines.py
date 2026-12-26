"""Rebuttal Exp R6: Same-Architecture Pure Black-Box Baselines for 2D Decaying NS & 2D Kolmogorov.

Fills the '---' pure black-box cells in Table 2 by training an identical
TwoPart(SpectralCorrector, SpectralBackscatter) network with the exact same
curriculum and auxiliary loss, but replacing the physical prior S_h with the
identity map S_id(w) = w (purely data-driven residual neural propagator).
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

from dmech.device import enable_gpu
torch.set_default_dtype(torch.float32)
enable_gpu()

from dmech.core import (TrainConfig, FrozenSim, set_seed, train_corrector,
                        rel_l2, curriculum, eval_rollout)
from dmech.pde import SpectralNS2D
from dmech.pdeconv import SpectralCorrector, SpectralBackscatter, TwoPart, enstrophy_loss
import exp9_ns2d as e9

OUT = os.path.join(ROOT, "results", "rebuttal_r6_pde_bb_baselines.json")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_ns2d_bb(seeds=(0, 1, 2)):
    n, nu, dt, T, ntr, nte = 64, 1e-2, 0.05, 200, 8, 3
    errs = []
    for seed in seeds:
        t0 = time.perf_counter()
        set_seed(seed)
        rng = np.random.default_rng(seed)
        full = SpectralNS2D(n=n, nu=nu, dt=dt, viscous_only=False)
        ics = [e9.random_ic(n, rng) for _ in range(ntr + nte)]
        refs = torch.stack([e9.rollout_solver(full, w, T) for w in ics]).float().to(DEV)
        Xtr, Xte = refs[:ntr], refs[ntr:]

        id_sim = FrozenSim(lambda w: w, "identity-bb")
        g = TwoPart(SpectralCorrector(n, width=24, depth=3, out_scale=0.02),
                    SpectralBackscatter(n, nband=10, a_max=0.05, kmin_frac=0.15, init_logit=-2.0)).float().to(DEV)
        cfg = TrainConfig(horizons=curriculum(T, base=(1, 2, 5, 10, 20, 40, 80)),
                          epochs_per_stage=60, lr=2e-3, batch=2,
                          mode="map", clip=20.0, detach_every=5,
                          aux_weight=0.3, aux_loss=enstrophy_loss)
        train_corrector(id_sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)
        p_bb = eval_rollout(id_sim.step, g, Xte[:, 0], T, mode="map")
        e = float(rel_l2(p_bb[:, 1:], Xte[:, 1:]))
        errs.append(e)
        print(f"[NS2D Pure-BB seed {seed}] rel_l2={e:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return dict(seeds=list(seeds), rel_l2_all=errs, rel_l2_med=float(np.median(errs)),
                rel_l2_min=float(np.min(errs)), rel_l2_max=float(np.max(errs)))


def run_kolmo_bb(seeds=(0, 1, 2)):
    n = 128
    cache = os.path.join(ROOT, "data", "kolmo_ref_1024_0.0001_0.01_2000_1600_sub.npz")
    z = np.load(cache)
    Wref = torch.tensor(z["coarse"], dtype=torch.float32, device=DEV)
    half = Wref.shape[0] // 2
    Xtr = Wref[:half].unsqueeze(0)
    Xte_src = Wref[half:]
    H = 400
    starts = [0, 100, 200, 300]
    x0 = torch.stack([Xte_src[s] for s in starts])
    Xte = torch.stack([Xte_src[s:s + H + 1] for s in starts])

    errs = []
    for seed in seeds:
        t0 = time.perf_counter()
        set_seed(seed)
        id_sim = FrozenSim(lambda w: w, "identity-bb")
        g = TwoPart(SpectralCorrector(n, width=24, depth=3, out_scale=0.02),
                    SpectralBackscatter(n, nband=10, a_max=0.006, kmin_frac=0.15, init_logit=-0.7)).float().to(DEV)
        cfg = TrainConfig(horizons=curriculum(H, base=(1, 5, 20, 50, 100, 200)),
                          epochs_per_stage=30, lr=1e-3, batch=1,
                          mode="map", clip=20.0, detach_every=10,
                          aux_weight=0.3, checkpoint_corrector=True,
                          aux_loss=enstrophy_loss)
        train_corrector(id_sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)
        p_bb = eval_rollout(id_sim.step, g, x0, H, mode="map")
        e = float(rel_l2(p_bb[:, 1:], Xte[:, 1:]))
        errs.append(e)
        print(f"[Kolmo Pure-BB seed {seed}] rel_l2={e:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return dict(seeds=list(seeds), rel_l2_all=errs, rel_l2_med=float(np.median(errs)),
                rel_l2_min=float(np.min(errs)), rel_l2_max=float(np.max(errs)))


if __name__ == "__main__":
    print("Device:", DEV, flush=True)
    res = {"ns2d_pure_bb": run_ns2d_bb(), "kolmogorov_pure_bb": run_kolmo_bb()}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
