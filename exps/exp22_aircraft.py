"""Exp 22: longitudinal aircraft — missing induced-drag polar and pitch damping.

Reference : CL = CLal*alpha, CD = CD0 + k*CL^2,
            Cm = Cm0 + Cmal*alpha + Cmde*de + Cmq*qhat
Frozen prior: CD = CD0 (parasitic drag only), Cm without Cmq.
Observations: [V, alpha, q, theta] plus the elevator setting, which is held
fixed within a trajectory but varies between trajectories.

The two missing terms are monomials in the scaled state:
    d(V)/dt  += c_V * y_V^2 * y_alpha^2      (induced drag, c_V = -0.7 * 0.5*rho*S*k*CLal^2/m)
    d(q)/dt  += c_q * y_V * y_q              (pitch damping, c_q = -70 * 0.5*rho*S*cbar^2*Cmq/(2*Iy))
so recovering them from data recovers k (the induced-drag factor) and Cmq (the
pitch-damping derivative), both of which flight-test identification estimates.
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (MLP, FrozenSim, TrainConfig, bb_rollout, curriculum,
                        eval_base, eval_rollout, rel_l2, set_seed, train_blackbox,
                        train_corrector, NeuralRK6)
from dmech.defect import derivative_5point, derivative_centers, model_defect
from dmech.symbolic import distill_data, make_poly_fn
from dmech.systems import (AC, AC_SCALE, ac_base_scaled, ac_ref_scaled, ac_rhs_np,
                           ac_trim, make_aircraft, reference_trajectory, rk4_step)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALE = np.array(AC_SCALE)
TORCH_SCALE = torch.tensor(AC_SCALE)
NAMES = ["V", "al", "q", "th", "de"]
DE_TRAIN = (-0.03, 0.0, 0.03)
DE_TEST = (-0.03, 0.0, 0.03)
DE_HELD = (-0.045, 0.045)
H_HELD = 150          # held-out control settings depart from trim quickly, so the
                      # extrapolation test is scored on a shorter window

# analytic mapping from library coefficients back to aerodynamic derivatives
# (channel V:  d y_V/dt = c_V * y_V^2 y_al^2 with c_V = -0.7 * 0.5*rho*S*k*CLal^2/m
#  channel q:  d y_q/dt = c_q * y_V y_q  with c_q = -70 * 0.5*rho*S*cbar^2*Cmq/(2*Iy))
K_FROM_CV = -AC["m"] / (0.7 * 0.5 * AC["rho"] * AC["S"] * AC["CLal"] ** 2)
CMQ_FROM_CQ = 2.0 * AC["Iy"] / (70.0 * 0.5 * AC["rho"] * AC["S"] * AC["cbar"] ** 2)


def sample_x0(rng, n, de_values):
    V = rng.uniform(45.0, 95.0, n)
    al = rng.uniform(0.020, 0.120, n)
    q = rng.uniform(-0.08, 0.08, n)
    gam = rng.uniform(-0.15, 0.15, n)
    th = al + gam
    de = rng.choice(np.asarray(de_values, dtype=float), n)
    return np.stack([V, al, q, th, de], -1) / SCALE


def eig_summary(f_phys, x_trim, eps=1e-6):
    """Short-period damping ratio / natural frequency from the 4x4 Jacobian."""
    x0 = np.asarray(x_trim, dtype=float)          # 5 components, de held fixed
    J = np.zeros((4, 4))
    for i in range(4):
        e = np.zeros_like(x0)
        e[i] = eps
        J[:, i] = (f_phys(x0 + e)[:4] - f_phys(x0 - e)[:4]) / (2.0 * eps)
    ev = np.linalg.eigvals(J)
    cx = sorted([z for z in ev if abs(z.imag) > 1e-8], key=lambda z: -abs(z))
    out = dict(eig=[f"{z.real:+.5f}{z.imag:+.5f}j" for z in ev])
    if cx:
        z = cx[0]
        out["wn"] = float(abs(z))
        out["zeta"] = float(-z.real / abs(z))
        out["period"] = float(2.0 * np.pi / abs(z.imag))
    return out


def run(seed=0, dt=0.1, H=300, epochs=60, ntrain=16, T_train=900, ntest=6,
        degree=4, tag="", horizons=None, width=96):
    set_seed(seed)
    ref, sim, f_np, b_np = make_aircraft(dt)
    rng = np.random.default_rng(seed)

    Xtr = reference_trajectory(f_np, sample_x0(rng, ntrain, DE_TRAIN), dt, T_train)
    Xte = reference_trajectory(f_np, sample_x0(rng, ntest, DE_TEST), dt, H)
    Xho = reference_trajectory(f_np, sample_x0(rng, ntest, DE_HELD), dt, H_HELD)

    g = MLP(5, 5, width=width, depth=2, out_scale=0.05)
    hz = tuple(horizons) if horizons else curriculum(H)
    cfg = TrainConfig(horizons=hz, epochs_per_stage=epochs, lr=3e-3, batch=48)
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg, seed=seed)
    bb = NeuralRK6(5, width=width, dt=dt)
    train_blackbox(bb, Xtr, dt=dt, cfg=cfg, seed=seed + 1)

    x0te = Xte[:, 0]
    x0ho = Xho[:, 0].clone()

    def errors(X, x0, n):
        p_b = eval_base(sim, x0, n)
        p_o = eval_rollout(sim.step, g, x0, n, dt=dt)
        p_n = bb_rollout(bb, x0, n)
        return {k: float(rel_l2(p[:, 1:, :4], X[:, 1:, :4])) for k, p in
                (("base", p_b), ("blackbox", p_n), ("ours", p_o))}, (p_b, p_o, p_n)

    e_te, (p_b, p_o, p_n) = errors(Xte, x0te, H)
    e_ho, _ = errors(Xho, x0ho, H_HELD)

    # ---- symbolic recovery of the two missing terms -------------------------
    D = model_defect(sim, Xtr, dt)                      # route A: black-box one-step
    Xd = Xtr[:, :-1].reshape(-1, 5).numpy()
    Dd = D.reshape(-1, 5).numpy()
    rng2 = np.random.default_rng(seed + 7)
    sel = rng2.choice(len(Xd), min(4000, len(Xd)), replace=False)
    symA = distill_data(Xd[sel], Dd[sel], degree=degree, names=NAMES,
                        tol=1e-4, max_terms=4, lam=0.02)

    Xc = derivative_centers(Xtr, 4).reshape(-1, 5).numpy()   # route B: centered
    fref = derivative_5point(Xtr, dt).reshape(-1, 5).numpy()
    Yb = fref - b_np(Xc)
    selB = rng2.choice(len(Xc), min(4000, len(Xc)), replace=False)
    symB = distill_data(Xc[selB], Yb[selB], degree=degree, names=NAMES,
                        tol=1e-4, max_terms=4, lam=0.02)

    keys = [("V*V*al*al", "k", K_FROM_CV), ("V*q", "Cmq", CMQ_FROM_CQ)]
    rec = {}
    for tag_, sym in (("A", symA), ("B", symB)):
        rec[tag_] = {}
        for term, name, mult in keys:
            c = sym[0]["coeffs"].get(term, 0.0) if name == "k" else sym[2]["coeffs"].get(term, 0.0)
            rec[tag_][name] = float(c * mult)

    # ---- reinjection with the distilled defect ------------------------------
    def make_reinjected(sym):
        poly = make_poly_fn(sym, degree=degree, names=NAMES)
        step = lambda x: rk4_step(lambda s: ac_base_scaled(s) + poly(s), x, dt)
        return FrozenSim(step, "reinjected"), poly

    r_out = {}
    for tag_, sym in (("A", symA), ("B", symB)):
        sim_re, poly = make_reinjected(sym)
        p_re = eval_base(sim_re, x0te, H)
        r_out[tag_] = dict(rel_l2=float(rel_l2(p_re[:, 1:, :4], Xte[:, 1:, :4])),
                           expr=[s["expr"] for s in sym],
                           rel_fit=[s["rel_fit"] for s in sym])

    # ---- physical certificate: short-period damping -------------------------
    tr = ac_trim()
    f_ref = lambda x: ac_rhs_np(x, AC, True, True)
    f_base = lambda x: ac_rhs_np(x, AC, False, False)
    polyA = make_poly_fn(symA, degree=degree, names=NAMES)
    with torch.no_grad():
        polyA_np = lambda x: polyA(torch.tensor(np.atleast_2d(x) / SCALE)).numpy()[0] * SCALE
    f_reA = lambda x: ac_rhs_np(np.atleast_2d(x), AC, False, False)[0] + polyA_np(x)
    cert = dict(ref=eig_summary(f_ref, tr), base=eig_summary(f_base, tr),
                reinjA=eig_summary(f_reA, tr), trim=tr.tolist(),
                trim_residual_ref=float(np.abs(f_ref(tr)).max()),
                trim_residual_base=float(np.abs(f_base(tr)).max()))

    # ---- independent audits -------------------------------------------------
    xs = np.stack([rng.uniform(50, 90, 64), rng.uniform(0.0, 0.12, 64),
                   rng.uniform(-0.1, 0.1, 64), rng.uniform(-0.05, 0.2, 64),
                   rng.uniform(-0.05, 0.05, 64)], -1) / SCALE
    twin = float(np.abs(ac_ref_scaled(torch.tensor(xs)).numpy() - f_np(xs)).max())

    res = dict(seed=seed, dt=dt, H=H, epochs=epochs, tag=tag,
               rel_l2_test=e_te, rel_l2_heldout=e_ho,
               recovered=rec, reinjection=r_out, certificate=cert, twin_max_abs=twin,
               n_train=ntrain, x0_train_shape=list(Xtr.shape))
    np.savez(os.path.join(ROOT, "results", f"exp22_traj_seed{seed}{tag}.npz"),
             ref=Xte.numpy(), base=p_b.numpy(), ours=p_o.numpy(), bb=p_n.numpy())
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--H", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--hz", type=str, default=None, help="comma separated horizons")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--out", type=str, default="exp22_aircraft.json")
    a = ap.parse_args()
    if a.seeds:
        seeds = tuple(int(s) for s in a.seeds.split(","))
    elif a.smoke or a.quick:
        seeds = (0,)
    else:
        seeds = (0, 1, 2)
    epochs = a.epochs or (6 if a.smoke else (50 if a.quick else 140))
    hz = tuple(int(s) for s in a.hz.split(",")) if a.hz else None
    out = [run(seed=s, H=a.H, epochs=epochs, tag=a.tag, horizons=hz) for s in seeds]
    with open(os.path.join(ROOT, "results", a.out), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        t, h = r["rel_l2_test"], r["rel_l2_heldout"]
        print(f"seed {r['seed']}: rel-L2 base {t['base']:.4f} | bb {t['blackbox']:.4f} | "
              f"ours {t['ours']:.4f} || held-out base {h['base']:.4f} bb {h['blackbox']:.4f} "
              f"ours {h['ours']:.4f}", flush=True)
        print(f"   k: true {AC['k_ind']} A {r['recovered']['A']['k']:.5f} "
              f"B {r['recovered']['B']['k']:.5f} | Cmq: true {AC['Cmq']} "
              f"A {r['recovered']['A']['Cmq']:.4f} B {r['recovered']['B']['Cmq']:.4f}", flush=True)
        print(f"   reinj A {r['reinjection']['A']['rel_l2']:.4f} B {r['reinjection']['B']['rel_l2']:.4f}"
              f" | zeta_ref {r['certificate']['ref'].get('zeta')} "
              f"base {r['certificate']['base'].get('zeta')} "
              f"reA {r['certificate']['reinjA'].get('zeta')}", flush=True)
