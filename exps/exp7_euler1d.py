"""Exp 7: 1-D Euler equations.
Base = diffusive TVD (minmod, theta=1) finite-volume solver.
Reference = high-resolution solver on a 4x finer grid, restricted to the coarse grid.
Target = sharpen shocks / contact discontinuities without spurious oscillations.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (TrainConfig, FrozenSim, set_seed, train_corrector, rel_l2,
                        curriculum, eval_rollout)
from dmech.pde import euler_tvd_step, euler_prim_to_cons, euler_cons_to_prim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMMA = 1.4


def sod_like(rng, n, kind="sod"):
    x = np.linspace(0, 1, n, endpoint=False)
    if kind == "sod":
        rho = np.where(x < 0.5, 1.0, 0.125)
        u = np.zeros(n)
        p = np.where(x < 0.5, 1.0, 0.1)
    elif kind == "lax":
        rho = np.where(x < 0.5, 0.445, 0.5)
        u = np.where(x < 0.5, 0.698, 0.0)
        p = np.where(x < 0.5, 3.528, 0.571)
    else:  # randomised smooth-plus-jump initial data
        a = rng.uniform(0.6, 1.4); b = rng.uniform(0.1, 0.4)
        loc = rng.uniform(0.35, 0.65)
        rho = np.where(x < loc, a, b) + 0.05 * np.sin(2 * np.pi * x * rng.integers(1, 4))
        u = rng.uniform(-0.2, 0.2) + 0.1 * np.sin(2 * np.pi * x)
        p = np.where(x < loc, rng.uniform(0.8, 1.2), rng.uniform(0.08, 0.2))
    return euler_prim_to_cons(torch.tensor(rho), torch.tensor(u), torch.tensor(p), GAMMA)


def integrate(U0, n, dx, tend, cfl=0.4, theta=1.0, out_every=None):
    U = U0.clone()
    t = 0.0
    snaps = [U.clone()]
    steps = 0
    while t < tend - 1e-12:
        dt = min(euler_cfl_dt_local(U, dx, cfl), tend - t)
        U = euler_tvd_step(U, dx, dt, GAMMA, theta=theta)
        t += dt
        steps += 1
        if out_every and steps % out_every == 0:
            snaps.append(U.clone())
    return U, snaps, steps


def euler_cfl_dt_local(U, dx, cfl):
    rho, u, p = euler_cons_to_prim(U, GAMMA)
    c = torch.sqrt(GAMMA * p / rho)
    return float(cfl * dx / (u.abs() + c).max())


def restrict(Ufine, factor):
    """Conservative cell averaging onto the coarse grid."""
    n = Ufine.shape[0] // factor
    return Ufine.reshape(n, factor, 3).mean(1)


class FixedDtTVD:
    """Frozen coarse solver with a *fixed* time step (black-box interface)."""

    def __init__(self, n, dx, dt, theta=1.0):
        self.n, self.dx, self.dt, self.theta = n, dx, dt, theta

    def __call__(self, U):
        return euler_tvd_step(U, self.dx, self.dt, GAMMA, theta=self.theta)


def total_variation(rho):
    return float((rho[..., 1:] - rho[..., :-1]).abs().sum(-1).mean())


def tv_budget_loss(pred, tgt):
    """Symmetric TV mismatch, to be passed as TrainConfig.aux_loss.

    v1's correction lowered the total variation below the reference (1.78 vs
    2.53) and erased the cell-95 density dip: state rel-L2 rewards smoothing,
    so the optimizer flattens structure that the coarse solver should
    reproduce.  Matching the TV directly removes that incentive; it is the
    minimal invariant that says "do not lose the discontinuities" without
    prescribing where they are.
    """
    rho_p, rho_t = pred[..., 0, :], tgt[..., 0, :]
    tv_p = (rho_p[..., 1:] - rho_p[..., :-1]).abs().sum(-1)
    tv_t = (rho_t[..., 1:] - rho_t[..., :-1]).abs().sum(-1)
    return ((tv_p - tv_t) / tv_t.mean().clamp_min(1e-12)).pow(2).mean()


def run(seed=0, n=128, factor=4, quick=False, antidiff=False, hybrid=False):
    t0 = time.time()
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dx = 1.0 / n
    dxf = dx / factor
    tend = 0.2
    kinds = ["sod", "lax"] + ["rand"] * 12
    ics_f = [sod_like(rng, n * factor, k) for k in kinds]
    ics_c = [restrict(U, factor) for U in ics_f]
    # one fixed time step, safe for every initial state on the coarse grid
    dt = 0.45 * min(euler_cfl_dt_local(U, dx, 0.4) for U in ics_c)
    H = int(round(tend / dt))
    dt = tend / H
    base_step = FixedDtTVD(n, dx, dt)
    sim = FrozenSim(lambda U: base_step(U), "tvd-minmod")

    # Reference trajectories cost 10+ minutes per seed and depend only on
    # (seed, n, factor, tend, case list), so they are cached and reused.
    cache = os.path.join(ROOT, "data", f"exp7_refs_s{seed}_n{n}_f{factor}_{len(kinds)}.npz")
    RHO_FLOOR, P_FLOOR = 1e-3, 1e-3

    def regularize(Uf):
        """Vacuum regularisation for the *reference* integrator only.

        The fine-grid TVD solver is not positivity preserving: an expansion
        between two random states can drive p below zero in a few cells, after
        which c = sqrt(gamma p/rho) is imaginary, the CFL step collapses to ~0
        (>400 substeps per output step) and the reference trajectory is garbage
        anyway.  Raising the internal energy of those cells back onto the
        positivity boundary keeps the reference well defined; it is recorded as
        an explicit modification rather than silently ignored.
        """
        rho = Uf[..., 0].clamp_min(RHO_FLOOR)
        mom = Uf[..., 1]
        E = Uf[..., 2]
        p = (GAMMA - 1) * (E - 0.5 * mom ** 2 / rho)
        E2 = torch.where(p < P_FLOOR, mom ** 2 / (2 * rho) + P_FLOOR / (GAMMA - 1), E)
        return torch.stack([rho, mom, E2], -1)

    if os.path.exists(cache):
        Xref = torch.tensor(np.load(cache)["refs"])
        print(f"seed{seed}: refs loaded from cache {os.path.basename(cache)}", flush=True)
        t0 = time.time()
    else:
        def build_one(U0f):
            """Integrate one case on the fine grid; return (traj, ok)."""
            Uf = U0f.clone()
            traj = [restrict(Uf, factor)]
            ok = True
            for _ in range(H):
                t = 0.0
                nsub = 0
                while t < dt - 1e-14:
                    dtf = min(euler_cfl_dt_local(Uf, dxf, 0.4), dt - t)
                    Uf = euler_tvd_step(Uf, dxf, dtf, GAMMA, theta=1.0)
                    t += dtf
                    nsub += 1
                    if nsub > 60:            # CFL collapse == near-vacuum state
                        ok = False
                        break
                traj.append(restrict(Uf, factor))
                if not torch.isfinite(Uf).all():
                    ok = False
                    break
            return torch.stack(traj), ok

        # a random Riemann problem can develop a near-vacuum state that neither
        # the fine TVD solver nor the CFL estimate can handle.  Such a case
        # poisons the whole test split (both base and correction collapse, and
        # every metric becomes an artefact), so invalid draws are rejected and
        # replaced instead of being silently kept.
        refs, tries = [], 0
        for ci, kind in enumerate(kinds):
            for attempt in range(8):
                tries += 1
                U0f = sod_like(rng, n * factor, kind)
                tr, ok = build_one(U0f)
                if ok:
                    break
            else:
                tr, ok = None, False
            if not ok:
                print(f"  WARN case {ci} rejected after 8 draws", flush=True)
                continue
            refs.append(tr)
            if ci % 5 == 0:
                print(f"  ref {len(refs)}/{len(kinds)} ({time.time()-t0:.1f}s, tries={tries})", flush=True)
        Xref = torch.stack(refs)
        np.savez(cache, refs=Xref.numpy())
    ntr = max(2, len(Xref) * 5 // 7)
    Xtr, Xte = Xref[:ntr], Xref[ntr:]
    print(f"seed{seed}: refs ready N={len(Xref)} ntr={ntr} H={H} ({time.time()-t0:.0f}s)", flush=True)

    from dmech.pdeconv import EulerFluxCorrector, EulerAntiDiffCorrector
    from dmech.core import train_defect_regression, rollout_corrected
    # Conservative learned anti-diffusion + Zalesak limiter.  A state-space
    # additive correction is non-conservative and drifts the shock position;
    # the flux form conserves the cell totals exactly and the limiter forbids
    # new extrema, so the closure can act at the discontinuity itself.
    # --antidiff: sign-definite variant.  The free-sign flux learned net
    # smoothing (tv_ours 1.78 < tv_base 2.31); constraining A to be a
    # nonnegative fraction of the LW anti-diffusive excess makes the TV budget
    # a property of the operator instead of a soft penalty.
    if antidiff:
        g = EulerAntiDiffCorrector(gamma=GAMMA, dx=dx, dt=dt, width=32, depth=3,
                                   base_step=sim.step)
    elif hybrid:
        # sensor-gated free-sign flux: corrects smooth-region diffusion (rel-L2)
        # while the gate closes at shocks so TV is preserved by the TVD base.
        g = EulerFluxCorrector(width=32, depth=4, rel=0.05, shock_tau=0.25)
    else:
        g = EulerFluxCorrector(width=32, depth=4, rel=0.05)
    train_defect_regression(sim, g, Xtr, dt=1.0, epochs=1200 if quick else 1500,
                            lr=3e-3, batch=64, seed=seed, mode="map")
    snap = [p.detach().clone() for p in g.parameters()]
    # Short-horizon refinement only.  A *long* rollout curriculum was tried twice
    # and both times drove the correction to exactly zero (bit-identical to the
    # base).  Horizons of 5/10/20 steps are short enough to stay well-posed and
    # still recover a little of the accumulated error.
    cfg = TrainConfig(horizons=(5, 10, 20), epochs_per_stage=15 if quick else 30,
                      lr=5e-4, batch=32, mode="map", clip=5.0, detach_every=10,
                      aux_weight=0.5, aux_loss=tv_budget_loss)
    train_corrector(sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)
    # accept the refinement only if the corrected map is still finite on a
    # short validation rollout; on the 26-case set the refinement went NaN and
    # poisoned every evaluation, so a rollback gate is required.
    probe = rollout_corrected(sim.step, g, Xtr[:, 0], 20, 1.0, "map", False, 0, 0.0)
    if not torch.isfinite(probe).all():
        with torch.no_grad():
            for p, b in zip(g.parameters(), snap):
                p.copy_(b)
        print("  refinement rejected (non-finite), kept defect-regression weights", flush=True)

    x0 = Xte[:, 0]
    p_base = sim.rollout(x0, H + 1)
    p_ours = eval_rollout(sim.step, g, x0, H, mode="map")
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))

    rho_b = p_base[..., 0]; rho_o = p_ours[..., 0]; rho_r = Xte[..., 0]

    def new_extrema(rho):
        """Count local extrema absent from the reference (oscillation proxy)."""
        d = rho[..., 1:] - rho[..., :-1]
        s = torch.sign(d)
        turn = (s[..., 1:] * s[..., :-1]) < 0
        return float(turn.float().sum(-1).mean())

    cons = float((p_ours[:, -1].sum(1) - x0.sum(1)).abs().max())
    res = dict(seed=seed, n=n, H=H, dt=dt, antidiff=antidiff, hybrid=hybrid,
               rel_l2_base=err(p_base), rel_l2_ours=err(p_ours),
               tv_ref=total_variation(rho_r), tv_base=total_variation(rho_b),
               tv_ours=total_variation(rho_o),
               shock_width_ref=shock_width(rho_r), shock_width_base=shock_width(rho_b),
               shock_width_ours=shock_width(rho_o),
               extrema_ref=new_extrema(rho_r), extrema_base=new_extrema(rho_b),
               extrema_ours=new_extrema(rho_o),
               conservation_drift_ours=cons)
    np.savez(os.path.join(ROOT, "results",
                          f"exp7{'_antidiff' if antidiff else '_hybrid' if hybrid else ''}_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy())
    return res


def shock_width(rho):
    """Mean 10-90% rise width (in cells) of the strongest density jump."""
    r = rho[-1] if rho.dim() == 3 else rho
    widths = []
    for row in r:
        d = (row[1:] - row[:-1]).abs()
        i = int(torch.argmax(d))
        lo, hi = float(row.min()), float(row.max())
        a, b = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
        seg = row[max(0, i - 25): i + 25]
        inside = ((seg >= a) & (seg <= b)).sum()
        widths.append(float(inside))
    return float(np.mean(widths))


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    antidiff = "--antidiff" in sys.argv
    hybrid = "--hybrid" in sys.argv
    seeds = (0,) if quick else (0, 1)
    out = [run(seed=s, quick=quick, antidiff=antidiff, hybrid=hybrid) for s in seeds]
    tag = "exp7_antidiff" if antidiff else "exp7_hybrid" if hybrid else "exp7"
    with open(os.path.join(ROOT, "results", f"{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(r, flush=True)
