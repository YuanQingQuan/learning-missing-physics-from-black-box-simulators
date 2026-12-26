"""Diagnose the three places where we currently lose to ANI, before changing code.

Three hypotheses, each falsifiable in under two minutes:

H1 (lambda_1, exp2).  ``exps/exp2_lorenz_stenflo.py`` builds the re-injected
    model from ONLY three coefficients (a_s, k_s, r_s) and drops everything
    else the distillation found.  It is therefore not the distilled model but a
    hand-truncated one, and reporting its Lyapunov exponent as "the re-injected
    model's lambda_1" understates the symbolically recovered system.  Test: 
    rebuild from the FULL distilled expression (all terms printed in
    ``results/exp2.json`` field ``symbolic``) and re-measure.

H2 (symbolic coefficients).  We distil the one-step defect at a single dt, which
    carries an O(dt) curvature contamination.  ``dmech.defect.separate_defect``
    removes it with a two-half-step Richardson pair, and was applied in exp1
    only.  Test: distil from ``2*D_{h/2} - D_h`` for exp2/3/4 and compare the
    recovered coefficients against the single-dt values.

H3 (battery cycle-150).  Our corrector has no structural knowledge that the
    battery defect is an *aging* drift: a generic MLP sees ``cycle_fraction``
    as one of six inputs.  Diagnostic: is the per-cycle defect dominated by a
    smooth function of cycle index (structural) or by within-cycle state
    dependence (what the MLP can actually capture)?
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(8)

from dmech.core import FrozenSim, rel_l2
from dmech.systems import (make_lorenz_stenflo, make_glycolysis, make_double_pendulum,
                           reference_trajectory, rk4_step, LS, SELKOV, double_pend_base)
from dmech.symbolic import poly_library, stridge
from dmech.defect import model_defect, model_defect_twohalf, separate_defect

RES = os.path.join(ROOT, "results")


# ------------------------------------------------------------------ H1
def h1_full_reinjection(seed=0, nsteps=300000, nl=4):
    """Rebuild exp2's re-injected model from the FULL distilled polynomial and
    compare lambda_1 to (a) the 3-term truncation the script used, (b) reference."""
    from dmech.diagnostics import lyapunov_spectrum

    d = json.load(open(os.path.join(RES, "exp2.json"), encoding="utf-8"))
    rec = [r for r in d if r["seed"] == seed][0]
    dt = rec["dt"]
    sym = rec["symbolic"]
    names = ["x", "y", "z", "w"]
    print(f"[H1] seed{seed} distilled expressions:")
    for i, e in enumerate(sym):
        print(f"     d{names[i]} = {e}")

    def parse_terms(expr, names):
        """Very small parser for the 'c*mono c*mono ...' strings we emit."""
        out = {}
        for tok in expr.replace("-", " -").replace("+", " +").split():
            tok = tok.strip()
            if not tok or tok in ("+", "-"):
                continue
            if "*" in tok:
                c, mono = tok.split("*", 1)
                out[mono] = float(c)
            else:
                try:
                    out["1"] = float(tok)
                except ValueError:
                    pass
        return out

    terms = [parse_terms(e, names) for e in sym]

    def full_field(s):
        x, y, z, w = s.unbind(-1)
        p = LS
        base = [p["a"] * (y - x), p["c"] * x - y - x * z,
                x * y - p["b"] * z, torch.zeros_like(w)]
        out = []
        for j in range(4):
            acc = base[j].clone()
            for mono, c in terms[j].items():
                v = torch.ones_like(x)
                if mono != "1":
                    for f in mono.split("*"):
                        v = v * {"x": x, "y": y, "z": z, "w": w}[f]
                acc = acc + c * v
            out.append(acc)
        return torch.stack(out, -1)

    # 3-term truncation, exactly as the shipped script builds it
    a_s = rec["recovered"]["a_s"]
    k_s = rec["recovered"]["k_s"]
    r_s = rec["recovered"]["r_s"]

    def trunc_field(s):
        x, y, z, w = s.unbind(-1)
        p = LS
        return torch.stack([p["a"] * (y - x) + a_s * w,
                            p["c"] * x - y - x * z,
                            x * y - p["b"] * z,
                            k_s * x - r_s * w], -1)

    from dmech.systems import make_lorenz_stenflo as mk
    _, _, f_np = mk(dt)
    rng = np.random.default_rng(seed)
    x0 = reference_trajectory(f_np, rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5],
                                                size=(1, 4)), dt, 400)[:, -1].numpy()[0]

    lam_ref = lyapunov_spectrum(f_np, x0, dt, nsteps, transient=5000)
    lam_tr = lyapunov_spectrum(lambda y: trunc_field(torch.tensor(y)).numpy(),
                               x0, dt, nsteps, transient=5000, is_map=True)
    lam_fl = lyapunov_spectrum(lambda y: full_field(torch.tensor(y)).numpy(),
                               x0, dt, nsteps, transient=5000, is_map=True)
    out = dict(seed=seed, nsteps=nsteps,
               lmax_ref=float(lam_ref[0]),
               lmax_truncated=float(lam_tr[0]),
               lmax_full=float(lam_fl[0]),
               err_truncated=float(abs(lam_tr[0] - lam_ref[0]) / abs(lam_ref[0])),
               err_full=float(abs(lam_fl[0] - lam_ref[0]) / abs(lam_ref[0])),
               sum_ref=float(lam_ref.sum()), sum_full=float(lam_fl.sum()),
               sum_theory=-(LS["a"] + 1.0 + LS["b"]))
    print(f"[H1] lambda_1  ref={out['lmax_ref']:+.5f}  "
          f"3-term={out['lmax_truncated']:+.5f} ({out['err_truncated']*100:.1f}%)  "
          f"full={out['lmax_full']:+.5f} ({out['err_full']*100:.1f}%)")
    print(f"[H1] div  ref={out['sum_ref']:+.4f}  full={out['sum_full']:+.4f}  "
          f"theory={out['sum_theory']:+.4f}")
    return out


# ------------------------------------------------------------------ H2
def _distil(Theta, labels, y, lam=0.02, tol=0.01, max_terms=8, norms=None):
    if norms is None:
        norms = np.linalg.norm(Theta, axis=0) / np.sqrt(len(Theta))
        norms[norms < 1e-12] = 1.0
    Tn = Theta / norms
    best = None
    for t in np.geomspace(tol, max(tol * 40, 0.5), 12):
        w = stridge(Tn, y, lam=lam, tol=t)
        wn = w / norms
        rel = np.linalg.norm(Theta @ wn - y) / max(np.linalg.norm(y), 1e-12)
        if best is None or rel < best[1]:
            best = (wn, rel)
        if rel < 0.10 and (max_terms is None or (np.abs(wn) > 1e-4).sum() <= max_terms):
            break
    return best[0], best[1]


def h2_stepsize_separation(system="exp2", seed=0):
    """Does the two-half-step Richardson pair improve the recovered coefficient?"""
    if system == "exp2":
        dt = 0.01
        _, sim, f_np = make_lorenz_stenflo(dt)
        sim_half = make_lorenz_stenflo(dt / 2.0)[1]
        rng = np.random.default_rng(seed)
        x0 = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
        Xtr = reference_trajectory(f_np, reference_trajectory(f_np, x0, dt, 400)[:, -1].numpy(),
                                   dt, 600)
        names = ["x", "y", "z", "w"]
        degree, truth = 2, {"s": 1.5, "k": 1.0, "r": 1.0}
        pick = lambda sym: (sym[0]["coeffs"].get("w", 0.0),
                            sym[3]["coeffs"].get("x", 0.0),
                            -sym[3]["coeffs"].get("w", 0.0))
        truthvec = (1.5, 1.0, 1.0)
    elif system == "exp3":
        dt = 0.05
        _, _, f_np = make_glycolysis(dt)
        rng = np.random.default_rng(seed)
        x0 = rng.uniform([0.2, 0.3], [2.0, 2.5], size=(32, 2))
        Xtr = reference_trajectory(f_np, x0, dt, 600)
        # affine SINDy prior, as in the shipped script
        dX = (Xtr[:, 2:] - Xtr[:, :-2]) / (2 * dt)
        Xc = Xtr[:, 1:-1]
        A = np.concatenate([Xc.reshape(-1, 2), np.ones((Xc.shape[0] * Xc.shape[1], 1))], 1)
        W = np.linalg.lstsq(A, dX.reshape(-1, 2), rcond=None)[0]
        At, ct = torch.tensor(W[:2].T), torch.tensor(W[2])
        bf = lambda s: s @ At.T + ct
        sim = FrozenSim(lambda x: rk4_step(bf, x, dt), "affine")
        import copy
        bf_h = lambda s: s @ At.T + ct
        sim_half = FrozenSim(lambda x: rk4_step(bf_h, x, dt / 2.0), "affine-half")
        names = ["x", "y"]
        degree = 3
        pick = lambda sym: (sym[0]["coeffs"].get("x*x*y", 0.0),
                            sym[1]["coeffs"].get("x*x*y", 0.0))
        truthvec = (1.0, -1.0)
    else:
        dt = 0.02
        _, sim, f_np = make_double_pendulum(dt)
        sim_half = make_double_pendulum(dt / 2.0)[1]
        rng = np.random.default_rng(seed)
        x0 = rng.uniform([-1.2, -1.2, -1.5, -1.5], [1.2, 1.2, 1.5, 1.5], size=(24, 4))
        Xtr = reference_trajectory(f_np, x0, dt, 600)
        names = ["th1", "th2", "w1", "w2"]
        degree = 1
        pick = lambda sym: (sym[2]["coeffs"].get("w1", 0.0),
                            sym[3]["coeffs"].get("w2", 0.0))
        truthvec = (-0.15, -0.15)

    D1 = model_defect(sim, Xtr, dt)
    D2 = model_defect_twohalf(sim_half, Xtr, dt)
    g_phys, _, _ = separate_defect(sim, sim_half, Xtr, dt, order=1)
    X = Xtr[:, :-1].reshape(-1, Xtr.shape[-1]).numpy()
    rng2 = np.random.default_rng(seed)
    sel = rng2.choice(len(X), min(4000, len(X)), replace=False)

    Theta, labels = poly_library(X[sel], degree, names)
    res = {}
    for tag, D in (("single_dt", D1), ("two_halfstep", g_phys)):
        Dd = D.reshape(-1, D.shape[-1]).numpy()[sel]
        got = []
        for j in range(len(names)):
            w, rel = _distil(Theta, labels, Dd[:, j], max_terms=3 if degree == 1 else 8)
            got.append(dict(zip(labels, w)))
        coefs = pick([{"coeffs": g} for g in got])
        errs = [abs(c - t) / abs(t) for c, t in zip(coefs, truthvec)]
        res[tag] = dict(coefs=[float(c) for c in coefs],
                        rel_err=[float(e) for e in errs],
                        mean_rel_err=float(np.mean(errs)))
        print(f"[H2 {system} s{seed}] {tag:12s} coefs={[round(c,5) for c in coefs]} "
              f"mean|err|={res[tag]['mean_rel_err']*100:.3f}%")
    return res


# ------------------------------------------------------------------ H3
def h3_battery_structure():
    """Where does the battery voltage defect live: per-cycle offset, or state?"""
    sys.path.insert(0, os.path.join(ROOT, "exps"))
    from exp11_battery import build_dataset, data_dir  # noqa
    d, q0 = build_dataset(os.path.join(ROOT, "data", "B0005.mat"), n=200,
                          convention="rated")
    tr = list(range(0, 134))
    te = list(range(150, 168))
    # use a cheap 1RC-ish prior proxy: the mean voltage curve of the training set
    Vtr = np.stack([d[i]["V"] for i in tr]).mean(0)
    out = dict(n_train=len(tr), n_test=len(te), per_cycle_rmse=[], bias=[])
    for i in tr + te:
        e = d[i]["V"] - Vtr
        out["per_cycle_rmse"].append(float(np.sqrt((e ** 2).mean())))
        out["bias"].append(float(e.mean()))
        out.setdefault("cycle", []).append(i)
    e_tr = np.array(out["bias"][:len(tr)])
    e_te = np.array(out["bias"][len(tr):])
    # how much of the total defect energy is explained by the cycle MEAN alone?
    tot = 0.0
    within = 0.0
    for k, i in enumerate(tr):
        e = d[i]["V"] - Vtr
        tot += float((e ** 2).sum())
        within += float(((e - e.mean()) ** 2).sum())
    out["frac_energy_from_cycle_mean"] = 1.0 - within / tot
    out["train_bias_drift"] = float(e_tr[0] - e_tr[-1])
    out["test_bias_mean"] = float(e_te.mean())
    print(f"[H3] training-set mean-curve prior: "
          f"{out['frac_energy_from_cycle_mean']*100:.1f}% of defect energy is a "
          f"per-cycle constant offset")
    print(f"[H3] bias drift over train cycles: {e_tr[0]:+.4f} -> {e_tr[-1]:+.4f} V; "
          f"test mean bias {e_te.mean():+.4f} V")
    print(f"[H3] per-cycle RMSE train {np.mean(out['per_cycle_rmse'][:len(tr)]):.4f} "
          f"test {np.mean(out['per_cycle_rmse'][len(tr):]):.4f}")
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    rep = {}
    if which in ("all", "h1"):
        rep["H1"] = h1_full_reinjection(seed=0, nsteps=60000)
    if which in ("all", "h2"):
        for s in ("exp2", "exp3", "exp4"):
            rep[f"H2_{s}"] = h2_stepsize_separation(s, seed=0)
    if which in ("all", "h3"):
        rep["H3"] = h3_battery_structure()
    with open(os.path.join(RES, "diagnose_weak_spots.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    print("\n[done] results/diagnose_weak_spots.json")
