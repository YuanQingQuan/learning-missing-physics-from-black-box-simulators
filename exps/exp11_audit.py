"""Battery closure audit: WHERE the remaining error is, and which family can reach it.

Motivation
----------
Our v4 corrector reaches cycle-150 MSE 1.91e-03 (rated SoC) against ANI-4's
9.90e-04.  Before blaming the corrector, this script answers two questions that
must be answered with data:

  1. WHERE is the error?  Split cycle 150's squared error by SoC band.
  2. WHICH FUNCTION FAMILY could reach the paper's number?  For each family,
     fit it on the test cycle ITSELF (an oracle, i.e. an upper bound on what any
     method using that family could achieve) and report its MSE.

The oracle is deliberately generous: it sees the cycle it is scored on.  If a
family's ORACLE is worse than ANI-4's reported number, no amount of training
inside that family can explain the gap, so the gap is either a family choice or
a protocol difference.  This is the distinction the report needs.

Findings recorded by this script (B0005, train 0-133, test 150-167, rated):
  * The PRIOR's squared error at cycle 150 is 77.1% in SoC 0.3-0.5, and our
    v4 corrector's is 89.9% (the latter measured by exps/exp11_structural.py's
    predictor, reproduced in the docstring of that file's diagnostic run; this
    script reports the prior's split, which needs no model).
    Under the rated convention cycle 150 DISCHARGES TO SoC 0.318, so that band
    is the discharge KNEE, not a mid-plateau region.
  * The affine-in-V family (what v4 uses as its structural term) has an oracle
    of 3.94e-03 -- WORSE than our achieved 1.91e-03, which certifies that the
    cross-cycle interpolation is doing real work rather than overfitting.
  * Polynomial-in-V of degree 5 has an oracle of 2.37e-04, i.e. the function
    class is NOT the binding constraint.
  * But interpolating high-degree per-cycle coefficients across cycles is
    unstable: degree 8 gives 2.05e-02 and degree 12 gives 1.63, both far worse
    than v4.  So "just use a higher-degree polynomial" is refuted, and the
    degree sweep is reported so the refutation is reproducible.

Run: python exps/exp11_audit.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

from dmech.battery import build_dataset
from dmech.core import set_seed
import exp11_battery as e11
from exp11_battery import K_NODES, DATA

RES = os.path.join(ROOT, "results")
TR = list(range(0, 134))
TE = list(range(150, 168))
BANDS = [(0.9, 1.01), (0.7, 0.9), (0.5, 0.7), (0.3, 0.5), (0.0, 0.3)]


def poly(x, k):
    return np.stack([x ** i for i in range(k + 1)], 1)


def band_error(v, V, soc):
    out = []
    for lo, hi in BANDS:
        m = (soc >= lo) & (soc < hi)
        if m.sum() == 0:
            continue
        out.append(dict(lo=lo, hi=hi, n=int(m.sum()),
                        rmse=float(np.sqrt(np.mean((v[m] - V[m]) ** 2)))))
    return out


def energy_share(v, V, soc):
    e = (v - V) ** 2
    tot = float(e.sum())
    out = []
    for lo, hi in BANDS:
        m = (soc >= lo) & (soc < hi)
        if m.sum() == 0:
            continue
        out.append(dict(lo=lo, hi=hi, share=float(e[m].sum() / tot)))
    return out


def families(g, p):
    """Oracle MSE of each candidate correction family on ONE cycle."""
    V, soc = g["V"], g["soc"]
    vb, vrc = e11.simulate_vb(g, p)
    cn = np.asarray(p["ocv_nodes"])
    ocv = lambda s: e11.ocv(np.clip(s, 0.0, 1.05), cn, K_NODES)
    out = {}

    X = np.stack([np.ones_like(vb), vb - vb.mean()], 1)
    c = np.linalg.lstsq(X, V - vb, rcond=None)[0]
    out["affine_in_V"] = float(np.mean((vb + X @ c - V) ** 2))

    r = minimize(lambda t: np.mean((ocv(soc + t[0]) - vrc - V) ** 2), [-0.1],
                 method="Nelder-Mead",
                 options=dict(maxiter=8000, xatol=1e-7, fatol=1e-12))
    out["ocv_shift"] = float(r.fun)

    r = minimize(lambda t: np.mean((ocv(t[0] + t[1] * soc) - vrc - V) ** 2), [0.0, 1.0],
                 method="Nelder-Mead",
                 options=dict(maxiter=8000, xatol=1e-7, fatol=1e-12))
    out["ocv_affine_arg"] = float(r.fun)

    for k in (3, 5, 8, 12, 20):
        Xk = poly(vb - vb.mean(), k)
        ck = np.linalg.lstsq(Xk, V - vb, rcond=None)[0]
        out[f"polyV{k}"] = float(np.mean((vb + Xk @ ck - V) ** 2))

    for k in (3, 5, 8, 12, 20):
        Xk = poly(soc - soc.mean(), k)
        ck = np.linalg.lstsq(Xk, V - vb, rcond=None)[0]
        out[f"polyS{k}"] = float(np.mean((vb + Xk @ ck - V) ** 2))
    return out


def crosscycle_poly(rated, p, k):
    """Fit degree-k coefficients per TRAIN cycle, interpolate, predict test cycles.

    This is the honest version of "use a higher-degree polynomial": the
    coefficients must be predicted from earlier cycles, never from the test
    cycle.  It is reported because it fails, and the failure is the reason the
    higher-degree family was NOT adopted.
    """
    C, MU, S = [], [], []
    for i in TR:
        g = rated[i]
        vb, _ = e11.simulate_vb(g, p)
        mu, s = vb.mean(), vb.std()
        X = poly((vb - mu) / s, k)
        C.append(np.linalg.lstsq(X, g["V"] - vb, rcond=None)[0])
        MU.append(mu)
        S.append(s)
    C, MU, S = np.array(C), np.array(MU), np.array(S)
    xs = np.array(TR, float)

    def make(src):
        f = PchipInterpolator(xs, src, extrapolate=False)
        tail = xs >= xs[-1] - 40
        pf = np.polyfit(xs[tail], src[tail], 1)

        def g(c):
            c = float(c)
            return float(f(c)) if xs[0] <= c <= xs[-1] else float(np.polyval(pf, c))
        return g

    fC = [make(C[:, j]) for j in range(k + 1)]
    fM, fS = make(MU), make(S)

    def pred(i):
        g = rated[i]
        vb, _ = e11.simulate_vb(g, p)
        mu, s = fM(i), fS(i)
        X = poly((vb - mu) / s, k)
        co = np.array([fC[j](i) for j in range(k + 1)])
        return vb + X @ co

    mse150 = float(np.mean((pred(150) - rated[150]["V"]) ** 2))
    m18 = float(np.mean([np.sqrt(np.mean((pred(i) - rated[i]["V"]) ** 2)) for i in TE]))
    return mse150, m18


def main():
    set_seed(0)
    rated, q0 = build_dataset(DATA, n=200, convention="rated")
    p = e11.fit_ecm([rated[i] for i in TR])

    out = dict(rc_order=2, convention="rated", paper_ani4_mse=9.90e-04,
               paper_prior_mse=2.7e-02, paper_baseline_mse=7.5e-03)

    print("cycle 150: prior vs observed, by SoC band")
    g = rated[150]
    vb, _ = e11.simulate_vb(g, p)
    print(f"  {'band':>10} {'n':>4} {'prior RMSE':>11} {'energy share':>13}")
    bands = band_error(vb, g["V"], g["soc"])
    shares = energy_share(vb, g["V"], g["soc"])
    for b, s in zip(bands, shares):
        print(f"  {b['lo']:.1f}-{b['hi']:.1f} {b['n']:4d} {b['rmse']:11.4f} "
              f"{s['share']*100:12.1f}%")
    out["cycle150_prior_bands"] = [
        dict(lo=b["lo"], hi=b["hi"], n=b["n"], rmse=b["rmse"], share=s["share"])
        for b, s in zip(bands, shares)]
    out["cycle150_discharge_end_soc"] = float(g["soc"][-1])
    out["cycle150_prior_mse"] = float(np.mean((vb - g["V"]) ** 2))
    print(f"  discharge ends at SoC {g['soc'][-1]:.3f}  "
          f"-> the 0.3-0.5 band IS the knee")

    # The v4 predictor's own band split, so the 89.9% has an artifact rather
    # than a trace of an ad-hoc script.  Imported lazily: exp11_structural pulls
    # in the full training path, and the audit must still run if it is missing.
    try:
        import exp11_structural as s11
        from dmech.core import MLP
        from exp11_battery import feat_full, _train_mlp
        A, B = s11.fit_structural(rated, TR, p)
        fa, fb = s11.interp_structural(A, B, TR)
        Xf, _, Y, _ = e11.build_X(rated, TR, p)
        resid = Y.clone()
        off = 0
        for i in TR:
            gi = rated[i]
            n_i = len(gi["soc"])
            vbi, _ = e11.simulate_vb(gi, p)
            resid[off:off + n_i] -= fa(i) + fb(i) * (vbi - vbi.mean())
            off += n_i
        net = MLP(6, 1, width=128, depth=3,
                  in_scale=torch.tensor([0.05, 4.0, 1.0, 30.0, 2.0, 1.0]),
                  out_scale=1.0)
        _train_mlp(net, Xf, resid, 6000)
        F = torch.tensor(feat_full(g, 150, _, vb))
        with torch.no_grad():
            v4 = vb + fa(150) + fb(150) * (vb - vb.mean()) + net(F)[:, 0].numpy()
        s4 = energy_share(v4, g["V"], g["soc"])
        print(f"\n  v4 corrector: cycle150 MSE {np.mean((v4-g['V'])**2):.3e}  "
              f"band shares " + " ".join(f"{x['lo']:.1f}-{x['hi']:.1f}:{x['share']*100:.1f}%"
                                         for x in s4))
        out["cycle150_v4_bands"] = s4
        out["cycle150_v4_mse"] = float(np.mean((v4 - g["V"]) ** 2))
    except Exception as exc:                      # pragma: no cover
        print(f"  [warn] v4 band split skipped: {exc}")

    print("\nper-cycle ORACLE by family (fitted on the cycle it is scored on)")
    orc = {}
    for cyc in (150, 155, 160, 167):
        orc[cyc] = families(rated[cyc], p)
        print(f"  cycle {cyc}: " + "  ".join(
            f"{k}={v:.3e}" for k, v in orc[cyc].items()
            if k in ("affine_in_V", "ocv_shift", "ocv_affine_arg", "polyV3", "polyV5")))
    out["oracle_by_family"] = {str(k): v for k, v in orc.items()}

    print("\ncross-cycle interpolation of degree-k coefficients (train 0-133 -> test)")
    print(f"  {'k':>3} {'cycle150 MSE':>13} {'18-cycle mean':>14}")
    cc = {}
    for k in (3, 5, 8, 12):
        m150, m18 = crosscycle_poly(rated, p, k)
        cc[k] = dict(cycle150_mse=m150, mean18=m18)
        print(f"  {k:3d} {m150:13.3e} {m18:14.4f}")
    out["crosscycle_poly"] = {str(k): v for k, v in cc.items()}

    path = os.path.join(RES, "exp11_audit.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n[done]", path)


if __name__ == "__main__":
    main()
