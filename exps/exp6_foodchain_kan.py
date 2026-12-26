"""Exp 6: three-trophic-level predator-prey chain.
Base = KAN black-box predictor trained on a limited observation window, then frozen.
Target = complete its missing interaction structure from additional reference data.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (MLP, TrainConfig, eval_rollout, rel_l2, set_seed,
                        train_corrector, train_defect_regression, FrozenSim, curriculum, TrustRegionGate,
                        PositiveProjector, BoundedCorrector, PostStep)
from dmech.kan import KAN
from dmech.systems import make_foodchain, reference_trajectory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def train_kan(kan, X, cfg, seed=0):
    set_seed(seed)
    opt = torch.optim.Adam(kan.parameters(), lr=cfg.lr)
    total = len(cfg.horizons) * cfg.epochs_per_stage
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    for h in cfg.horizons:
        for ep in range(cfg.epochs_per_stage):
            N, T = X.shape[0], X.shape[1]
            hh = min(h, T - 1)
            idx = torch.randint(0, N, (cfg.batch,))
            t0 = torch.randint(0, max(T - hh, 1), (cfg.batch,))
            x0 = X[idx, t0]
            tgt = torch.stack([X[idx, t0 + j] for j in range(1, hh + 1)], 1)
            pred = kan.rollout_grad(x0, hh)
            loss = rel_l2(pred[:, 1:], tgt)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(kan.parameters(), cfg.clip)
            opt.step(); sch.step()
    return kan


def run(seed=0, dt=0.1, quick=False):
    set_seed(seed)
    ref_f, _, f_np = make_foodchain(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([0.4, 0.2, 0.1], [1.2, 0.8, 0.5], size=(32, 3))
    Xfull = reference_trajectory(f_np, x0, dt, 1200)
    # the KAN is pre-trained on a short early window only (limited observations).
    # 200 steps = 20 time units, i.e. slightly more than one population cycle.
    Xpre = Xfull[:, :200]
    Xtr = Xfull[:, 200:]

    kan = KAN([3, 12, 12, 3], degree=5, out_scale=0.05)
    cfg_pre = TrainConfig(horizons=(1, 5, 10, 20, 50, 100), epochs_per_stage=40 if quick else 90,
                          lr=3e-3, batch=48, clip=50.0)
    train_kan(kan, Xpre, cfg_pre, seed)
    for p in kan.parameters():
        p.requires_grad_(False)
    sim = FrozenSim(lambda x: x + kan(x.reshape(-1, 3)).reshape(x.shape), "frozen-KAN")

    scale = torch.tensor([1.0, 0.8, 0.5])
    # PostStep matters here: the increment lands on S(x), not on x, so a
    # positivity projection computed against x guarantees nothing.  During a
    # population crash S(x) << x and the pre-step version let 9-11 of 12
    # trajectories fall below 1e-3; projecting against S(x) removes them.
    g = PostStep(
        PositiveProjector(
            TrustRegionGate(
                BoundedCorrector(MLP(3, 3, width=128, depth=3, in_scale=scale),
                                 amplitude=0.05 * scale),
                Xtr, margin=0.15),
            floor=5e-3),
        sim.step)

    # --- why defect regression and not long-rollout training here -------------
    # The frozen KAN is a discrete propagator whose error is a *local* defect.
    # Long-rollout relative-L2 training on this oscillatory system rewards
    # collapsing onto the mean: once phase error accumulates, predicting the
    # mean beats predicting the wrong phase, so the corrector learns effective
    # damping and the limit cycle dies (measured oscillation amplitude 5e-4 vs
    # reference 0.12, with 12/12 trajectories driven to pseudo-extinction).
    # Three variants of a temporal-standard-deviation auxiliary loss all
    # diverged to NaN.  Regressing the one-step defect D = Phi(x) - S(x)
    # removes the collapse incentive entirely: on seed 0 it gives rel-L2 0.244
    # with period 18.26 against a reference 17.89 and 77% of the reference
    # oscillation amplitude, i.e. the attractor survives.
    train_defect_regression(sim, g, Xtr, dt=1.0, epochs=1200 if quick else 2500,
                            lr=3e-3, batch=64, seed=seed, mode="map")

    x0te = rng.uniform([0.4, 0.2, 0.1], [1.2, 0.8, 0.5], size=(12, 3))
    Xte = reference_trajectory(f_np, x0te, dt, 300)
    H = 300
    p_base = sim.rollout(torch.tensor(x0te), H + 1)
    p_ours = eval_rollout(sim.step, g, torch.tensor(x0te), H, dt, mode="map")
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))
    # a longer window is needed for the cycle diagnostic: one population cycle
    # is ~18 time units, so a 300-step (30-unit) window contains barely one peak
    Xdiag = reference_trajectory(f_np, x0te, dt, 700)
    p_base_d = sim.rollout(torch.tensor(x0te), 701)
    p_ours_d = eval_rollout(sim.step, g, torch.tensor(x0te), 700, dt, mode="map")

    # population-cycle diagnostics: mean peak-to-peak interval of the resource
    # series (FFT bin resolution is far too coarse for a 25-time-unit window)
    from scipy.signal import find_peaks

    def period(tr):
        v = np.asarray(tr)[50:, 0]
        if v.max() - v.min() < 1e-6:
            return float("nan")
        pk, _ = find_peaks(v, prominence=0.02 * (v.max() - v.min()))
        return float(np.mean(np.diff(pk)) * dt) if len(pk) >= 2 else float("nan")

    def period_err(pred):
        a = np.array([period(t) for t in pred])
        b = np.array([period(t) for t in Xdiag.numpy()])
        m = np.isfinite(a) & np.isfinite(b)
        return float(np.mean(np.abs(a[m] - b[m]) / b[m])) if m.any() else float("nan")

    res = dict(seed=seed, dt=dt, H=H, rel_l2_base=err(p_base), rel_l2_ours=err(p_ours),
               period_ref=[period(t) for t in Xdiag.numpy()],
               period_base=[period(t) for t in p_base_d.numpy()],
               period_ours=[period(t) for t in p_ours_d.numpy()],
               period_relerr_base=period_err(p_base_d.numpy()),
               period_relerr_ours=period_err(p_ours_d.numpy()),
               extinct_ref=int((Xte.numpy() < 1e-3).any(axis=(1, 2)).sum()),
               extinct_base=int((p_base.numpy() < 1e-3).any(axis=(1, 2)).sum()),
               extinct_ours=int((p_ours.numpy() < 1e-3).any(axis=(1, 2)).sum()),
               osc_amp_ref=float(Xdiag.numpy()[:, -200:, :].std(1).mean()),
               osc_amp_base=float(p_base_d.numpy()[:, -200:, :].std(1).mean()),
               osc_amp_ours=float(p_ours_d.numpy()[:, -200:, :].std(1).mean()))
    np.savez(os.path.join(ROOT, "results", f"exp6_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy())
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    seeds = (0,) if quick else (0, 1, 2)
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp6.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(r, flush=True)
