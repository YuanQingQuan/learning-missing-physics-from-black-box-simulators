"""Exp 10: Kolmogorov turbulence.
Base   = 128x128 under-resolved LES (same nu, no subgrid model).
Ref    = 1024x1024 pseudo-spectral DNS, spectrally coarse-grained to 128.
Split  = strict temporal isolation: training windows from the first half of the
         record, validation/test rollouts only from the second half.
Target = recover subgrid dynamics, keep the k^-5/3 and k^-3 spectral ranges.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (TrainConfig, FrozenSim, set_seed, train_corrector, rel_l2,
                        curriculum, eval_rollout)
from dmech.pde import SpectralNS2D, kolmogorov_forcing, energy_spectrum, Substepped
from dmech.pdeconv import (SpectralCorrector, SpectralBackscatter, TwoPart,
                           enstrophy_loss)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def coarse_grain(w_fine, n_coarse):
    """Spectral truncation + subsampling (sharp low-pass filter)."""
    nf = w_fine.shape[-1]
    F = torch.fft.fft2(w_fine)
    half = n_coarse // 2
    out = torch.zeros(*w_fine.shape[:-2], n_coarse, n_coarse, dtype=F.dtype)
    idx_p = torch.arange(half)
    idx_n = torch.arange(nf - half, nf)
    idx = torch.cat([idx_p, idx_n])
    out[..., :half, :half] = F[..., idx_p, :][..., :, idx_p]
    out[..., :half, half:] = F[..., idx_p, :][..., :, idx_n]
    out[..., half:, :half] = F[..., idx_n, :][..., :, idx_p]
    out[..., half:, half:] = F[..., idx_n, :][..., :, idx_n]
    out = out * (n_coarse / nf) ** 2
    return torch.fft.ifft2(out).real


def slope_loss(pred, tgt, lo=20, hi=50):
    """Inertial-range spectral-slope mismatch (physics-informed auxiliary loss).

    The state rel-L2 rewards large-scale agreement and is blind to the k^-5/3
    vs k^-3 shape; the measured failure was a slope of -5.75 against -4.69 while
    rel-L2 improved.  Matching the *slope* of the log-log energy spectrum in the
    inertial band is the minimal scalar that carries that information.  Both
    spectra are taken on the same grid/shells, so the loss is a pure shape
    constraint -- it prescribes no amplitude.
    """
    def slope_of(u):
        # subsample frames: the slope is a statistical property of the field,
        # and a 400-frame 128^2 FFT per epoch dominates the training cost
        # (measured ~3x).  Every T//6-th frame carries the same shell average.
        step = max(1, u.shape[1] // 6)
        u = u[:, ::step]
        n = u.shape[-1]
        F = torch.fft.fft2(u)
        E = (F.real ** 2 + F.imag ** 2).mean(dim=(0, 1)) / (n ** 4)
        kx = torch.fft.fftfreq(n, d=1.0 / n)
        kk = torch.sqrt(kx[:, None] ** 2 + kx[None, :] ** 2).round().long()
        ks = torch.arange(lo, hi + 1, device=u.device)
        vals = torch.stack([E[(kk == k) & (kk > 0)].mean() for k in ks])
        x = torch.log(ks.to(vals.dtype)); y = torch.log(vals.clamp_min(1e-30))
        xm, ym = x.mean(), y.mean()
        s = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
        return s
    return (slope_of(pred) - slope_of(tgt)).pow(2)


def run(seed=0, n=128, nref=1024, nu=1e-4, dt=0.01, quick=False, v1=False,
        slopeaux=False):
    set_seed(seed)
    torch.manual_seed(seed)
    spin = 2000
    rec = 1600
    f_fine = kolmogorov_forcing(nref)
    f_coarse = kolmogorov_forcing(n)
    # CFL-safe substepping: dt_out = 0.01 for both, internal steps differ
    sub_fine = max(1, int(np.ceil(dt / 0.001)))
    sub_coarse = max(1, int(np.ceil(dt / 0.005)))
    dns = Substepped(SpectralNS2D(n=nref, nu=nu, dt=dt / sub_fine, forcing=f_fine), sub_fine)
    les = Substepped(SpectralNS2D(n=n, nu=nu, dt=dt / sub_coarse, forcing=f_coarse), sub_coarse)
    sim = FrozenSim(lambda w: les.step(w), f"LES-{n}")

    cache = os.path.join(ROOT, "data", f"kolmo_ref_{nref}_{nu}_{dt}_{spin}_{rec}_sub.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        Wref = torch.tensor(z["coarse"]); Wfine_last = torch.tensor(z["fine_last"])
        assert torch.isfinite(Wref).all(), "cached reference contains NaN"
    else:
        rng = np.random.default_rng(seed)
        w = torch.tensor(rng.normal(0, 0.1, (nref, nref)))
        t0 = time.time()
        for i in range(spin):
            w = dns.step(w)
            if not torch.isfinite(w).all():
                raise RuntimeError(f"DNS diverged during spin-up at step {i}")
            if i % 500 == 0:
                print(f"spin {i}/{spin} elapsed {time.time()-t0:.0f}s", flush=True)
        recs = []
        for i in range(rec):
            w = dns.step(w)
            if not torch.isfinite(w).all():
                raise RuntimeError(f"DNS diverged during recording at step {i}")
            recs.append(coarse_grain(w, n))
            if i % 400 == 0:
                print(f"rec {i}/{rec} elapsed {time.time()-t0:.0f}s", flush=True)
        Wref = torch.stack(recs)
        Wfine_last = w
        np.savez_compressed(cache, coarse=Wref.numpy(), fine_last=w.numpy())
        print("reference generated", tuple(Wref.shape), f"{time.time()-t0:.0f}s", flush=True)

    half = rec // 2
    Xtr = Wref[:half].unsqueeze(0)              # [1, half, n, n]
    Xte_src = Wref[half:]
    H = 400
    starts = [0, 100, 200, 300] if half >= 700 else [0, 50, 100]
    starts = [s for s in starts if s + H + 1 <= Xte_src.shape[0]]
    x0 = torch.stack([Xte_src[s] for s in starts])
    Xte = torch.stack([Xte_src[s:s + H + 1] for s in starts])

    # Two-component closure.  The measured failure of the single-component
    # version is a spectral slope that is too steep in the inertial range
    # (-5.78 vs -4.69 reference at k=20-50): the LES is over-dissipating.  The
    # backscatter amplitude is system-specific -- exp9 runs at nu*k^2*dt ~ 2
    # per step and needs a large a, exp10 at ~0.016 and needs a small one --
    # so a_max is set per experiment instead of shared.
    if v1 or slopeaux:
        # single-component spectral closure (v1).  With --slopeaux the missing
        # shape information is supplied by the inertial-range slope loss instead
        # of a backscatter component whose per-band gains are unidentifiable
        # (measured on exp9: log_a never leaves initialisation).
        g = SpectralCorrector(n, width=24, depth=3, out_scale=0.02)
    else:
        g = TwoPart(SpectralCorrector(n, width=24, depth=3, out_scale=0.02),
                    SpectralBackscatter(n, nband=10, a_max=0.006, kmin_frac=0.15,
                                        init_logit=-0.7))
    cfg = TrainConfig(horizons=curriculum(H, base=(1, 5, 20, 50, 100, 200)),
                      epochs_per_stage=12 if quick else 30, lr=1e-3, batch=1,
                      mode="map", clip=20.0, detach_every=10,
                      aux_weight=0.3, checkpoint_corrector=True,
                      aux_loss=slope_loss if slopeaux else enstrophy_loss)
    train_corrector(sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)

    p_base = sim.rollout(x0, H + 1)
    p_ours = eval_rollout(sim.step, g, x0, H, mode="map")
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))
    curve_b = [float(rel_l2(p_base[:, h:h + 1], Xte[:, h:h + 1])) for h in range(1, H + 1, 20)]
    curve_o = [float(rel_l2(p_ours[:, h:h + 1], Xte[:, h:h + 1])) for h in range(1, H + 1, 20)]

    k, s_ref = energy_spectrum(Xte[0, -1])
    _, s_b = energy_spectrum(p_base[0, -1])
    _, s_o = energy_spectrum(p_ours[0, -1])
    # Bias-corrected spectra.  The default estimator SUMS modes per shell, which
    # adds an extra factor ~k and biases every fitted slope by +1 (verified on
    # synthetic data: a prescribed E ~ k^-4 is reported as -2.99).  The
    # shell-AVERAGED estimator is the conventional E(k) and is what the paper's
    # "consistent with k^-5/3 and k^-3" claim refers to.  Both are written out so
    # the correction is auditable rather than silent.
    _, a_ref = energy_spectrum(Xte[0, -1], average=True)
    _, a_b = energy_spectrum(p_base[0, -1], average=True)
    _, a_o = energy_spectrum(p_ours[0, -1], average=True)

    def slope(s, lo, hi):
        m = (k >= lo) & (k <= hi) & (s > 1e-14)
        if m.sum() < 3:
            return float("nan")
        return float(np.polyfit(np.log(k[m]), np.log(s[m]), 1)[0])

    res = dict(seed=seed, n=n, nref=nref, nu=nu, dt=dt, H=H, spin=spin, rec=rec,
               rel_l2_base=err(p_base), rel_l2_ours=err(p_ours),
               curve_base=curve_b, curve_ours=curve_o,
               slope_ref_5_15=slope(s_ref, 5, 15), slope_base_5_15=slope(s_b, 5, 15),
               slope_ours_5_15=slope(s_o, 5, 15),
               slope_ref_20_50=slope(s_ref, 20, 50), slope_base_20_50=slope(s_b, 20, 50),
               slope_ours_20_50=slope(s_o, 20, 50),
               slope_ref_1_3=slope(s_ref, 1, 3), slope_base_1_3=slope(s_b, 1, 3),
               slope_ours_1_3=slope(s_o, 1, 3),
               # bias-corrected (shell-averaged) slopes + the resolved-only band.
               # k_128 <= 42 is the 2/3 dealiasing limit of the coarse solver, so
               # [20, 50] straddles resolved and truncated shells; [20, 42] is the
               # widest band that is entirely physical.
               slope_avg_ref_5_15=slope(a_ref, 5, 15),
               slope_avg_base_5_15=slope(a_b, 5, 15),
               slope_avg_ours_5_15=slope(a_o, 5, 15),
               slope_avg_ref_20_42=slope(a_ref, 20, 42),
               slope_avg_base_20_42=slope(a_b, 20, 42),
               slope_avg_ours_20_42=slope(a_o, 20, 42),
               slope_avg_ref_20_50=slope(a_ref, 20, 50),
               slope_avg_base_20_50=slope(a_b, 20, 50),
               slope_avg_ours_20_50=slope(a_o, 20, 50),
               backscatter_band_gains=(g.second.band_gains()
                                       if hasattr(g, "second") else None),
               forcing_mode=4)
    np.savez(os.path.join(ROOT, "results", f"exp10_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(),
             k=k, spec_ref=s_ref, spec_base=s_b, spec_ours=s_o)
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    v1 = "--v1" in sys.argv
    slopeaux = "--slopeaux" in sys.argv
    tag = "exp10_v1" if v1 else "exp10_slopeaux" if slopeaux else "exp10"
    seeds = tuple(int(x) for a in sys.argv if a.startswith("seed")
                  for x in a.split("=", 1)[1].split(",")) or (0,)
    out = [run(seed=s, quick=quick, v1=v1, slopeaux=slopeaux) for s in seeds]
    out_name = next((a.split("=")[1] for a in sys.argv if a.startswith("out=")),
                    f"{tag}.json")
    with open(os.path.join(ROOT, "results", out_name), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print({k: v for k, v in r.items() if not k.startswith("curve")}, flush=True)
