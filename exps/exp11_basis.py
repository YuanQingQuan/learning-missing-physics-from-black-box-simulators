"""Battery: which structural basis, and is a higher degree actually better?

The v4 corrector uses an AFFINE-in-V structural term fitted per cycle.  The
audit (exps/exp11_audit.py) showed the error is concentrated at the discharge
knee, and that a degree-5 polynomial in V can represent it far better than an
affine function can (per-cycle oracle 2.37e-04 vs 3.94e-03).  But an oracle
sees the test cycle, so it does not settle whether the higher degree survives
CROSS-CYCLE extrapolation -- i.e. whether coefficients fitted on cycles 0-133
predict cycle 150+.

This script settles it, and it is careful about one thing that is easy to get
wrong: NORMALISATION.

  * Illegal: interpolating the per-cycle mean/std of V from training cycles and
    using those for the test cycle.  That is what an earlier attempt did, and
    it throws away observable information -- the test cycle's own prior output
    vb = simulate_vb(g, p) is available at prediction time, so its mean/std
    may be used directly.
  * Legal: normalise by the TEST cycle's own vb statistics.  vb depends only on
    the measured soc/I/T and the frozen prior, never on the measured voltage.

With the legal normalisation the earlier "higher degree explodes" conclusion
was an artefact of the interpolation scheme, not of the polynomial family.

Reported for each structural degree, WITHOUT and WITH an MLP on the residual:
cycle-150 MSE (the paper's Fig. 7 quantity) and the 18-cycle mean RMSE over
cycles 150-167.  The two can disagree, and both are shown.

Run: python exps/exp11_basis.py [--quick]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

from dmech.battery import build_dataset
from dmech.core import MLP, set_seed
import exp11_battery as e11
from exp11_battery import feat_full, _train_mlp, DATA

RES = os.path.join(ROOT, "results")
TR = list(range(0, 134))
TE = list(range(150, 168))
VA = list(range(134, 150))
DEGREES = (1, 2, 3, 5)
SLOPE_WINDOW = 40


def norm_basis(vb, k):
    """Polynomial basis in V, normalised by THIS cycle's prior output.

    vb = simulate_vb(g, p) is observable at prediction time, so its mean/std
    are legal inputs.  Using interpolated training statistics instead is both
    unnecessary and (measured) much worse.
    """
    mu, s = float(vb.mean()), float(vb.std())
    z = (vb - mu) / max(s, 1e-9)
    return np.stack([z ** i for i in range(k + 1)], 1)


def fit_per_cycle(rated, p, k, idxs=None):
    """Per-cycle least-squares coefficients of the defect on this basis."""
    C = []
    for i in (TR if idxs is None else idxs):
        g = rated[i]
        vb, _ = e11.simulate_vb(g, p)
        C.append(np.linalg.lstsq(norm_basis(vb, k), g["V"] - vb, rcond=None)[0])
    return np.array(C)


def make_interp(C):
    """Per-coefficient interpolator: PCHIP inside, linear trend outside."""
    xs = np.array(TR, float)
    out = []
    for j in range(C.shape[1]):
        f = PchipInterpolator(xs, C[:, j], extrapolate=False)
        tail = xs >= xs[-1] - SLOPE_WINDOW
        pf = np.polyfit(xs[tail], C[tail, j], 1)
        out.append((f, pf))
    return out, xs


def structural_pred(rated, p, k, interp, xs):
    def coal(i):
        return np.array([float(f(i)) if xs[0] <= i <= xs[-1] else float(np.polyval(pf, i))
                         for f, pf in interp])

    def pred(i):
        g = rated[i]
        vb, _ = e11.simulate_vb(g, p)
        return vb + norm_basis(vb, k) @ coal(i)
    return pred, coal


def select_degree(rated, p, Xf, Y, xsc, epochs, candidates=DEGREES):
    """Pick the structural degree on the VALIDATION cycles 134-149.

    Choosing the degree by looking at cycles 150-167 would be post-hoc tuning
    on the test set, and with four candidates the winner is partly noise.  The
    selection therefore uses the held-out validation block the codebase already
    reserves, and the test number is reported for the selected degree ONLY --
    plus the full test table for transparency, labelled as such.
    """
    best = None
    for k in candidates:
        C = fit_per_cycle(rated, p, k)
        interp, xs = make_interp(C)
        spred, coal = structural_pred(rated, p, k, interp, xs)
        # structural-only validation error (no MLP, so selection is cheap and
        # does not depend on the MLP's own random draw)
        v = float(np.mean([np.sqrt(np.mean((spred(i) - rated[i]["V"]) ** 2))
                           for i in VA]))
        print(f"  [select] degree {k}: validation RMSE {v:.4f}", flush=True)
        if best is None or v < best[0]:
            best = (v, k)
    return best[1], best[0]


def main():
    quick = "--quick" in sys.argv
    epochs = 1500 if quick else 6000
    seeds = [int(s) for a in sys.argv if a.startswith("seed")
             for s in a.split("=", 1)[1].split(",")]
    seeds = seeds or [0]
    allout = []
    for seed in seeds:
        allout.append(_run_one(seed, epochs))
    out_name = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("out=")),
                    "exp11_basis.json")
    path = os.path.join(RES, out_name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(allout if len(allout) > 1 else allout[0], f,
                  ensure_ascii=False, indent=1)
    print("\n[done]", path)


def _run_one(seed, epochs):
    set_seed(seed)
    rated, q0 = build_dataset(DATA, n=200, convention="rated")
    p = e11.fit_ecm([rated[i] for i in TR])
    Xf, _, Y, _ = e11.build_X(rated, TR, p)
    xsc = torch.tensor([0.05, 4.0, 1.0, 30.0, 2.0, 1.0])

    print("degree selection on VALIDATION cycles 134-149 (never on 150-167)")
    k_sel, v_sel = select_degree(rated, p, Xf, Y, xsc, epochs)
    print(f"  -> selected degree {k_sel} (validation {v_sel:.4f})\n")

    rows = []
    print(f"{'degree':>6} {'struct c150':>12} {'struct 18cyc':>13} "
          f"{'+MLP c150':>11} {'+MLP 18cyc':>11} {'mlpRMSE':>8}")
    for k in DEGREES:
        C = fit_per_cycle(rated, p, k)
        interp, xs = make_interp(C)
        spred, coal = structural_pred(rated, p, k, interp, xs)

        # residual MLP: remove the structural part from the training target
        resid = Y.clone()
        off = 0
        for i in TR:
            gi = rated[i]
            n_i = len(gi["soc"])
            vb, _ = e11.simulate_vb(gi, p)
            resid[off:off + n_i] -= norm_basis(vb, k) @ coal(i)
            off += n_i
        net = MLP(6, 1, width=128, depth=3, in_scale=xsc, out_scale=1.0)
        r = _train_mlp(net, Xf, resid, epochs)

        def full(i):
            g = rated[i]
            vb, vrc = e11.simulate_vb(g, p)
            F = torch.tensor(feat_full(g, i, vrc, vb))
            with torch.no_grad():
                return vb + norm_basis(vb, k) @ coal(i) + net(F)[:, 0].numpy()

        s150 = float(np.mean((spred(150) - rated[150]["V"]) ** 2))
        s18 = float(np.mean([np.sqrt(np.mean((spred(i) - rated[i]["V"]) ** 2))
                             for i in TE]))
        f150 = float(np.mean((full(150) - rated[150]["V"]) ** 2))
        f18 = float(np.mean([np.sqrt(np.mean((full(i) - rated[i]["V"]) ** 2))
                             for i in TE]))
        win_base = int(sum(np.mean((full(i) - rated[i]["V"]) ** 2)
                           < np.mean((e11.simulate_vb(rated[i], p)[0]
                                      - rated[i]["V"]) ** 2) for i in TE))
        rows.append(dict(degree=k, struct_c150=s150, struct_18=s18,
                         mlp_c150=f150, mlp_18=f18, mlp_train_rmse=r,
                         wins_vs_prior=win_base, selected=(k == k_sel)))
        print(f"{k:6d} {s150:12.3e} {s18:13.4f} {f150:11.3e} {f18:11.4f} {r:8.4f}"
              + ("   <- selected" if k == k_sel else ""), flush=True)

    sel = [r for r in rows if r["selected"]][0]
    out = dict(seed=seed, convention="rated", epochs=epochs, selected_degree=k_sel,
               selection_validation_rmse=v_sel, selected=sel, rows=rows,
               reference=dict(v4_full_c150=1.9084e-03, v4_full_18=0.0303,
                              ani4_c150=9.90e-04,
                              polyV5_oracle_c150=2.370e-04),
               note=("degree chosen on validation cycles 134-149; test numbers "
                     "for every degree are shown for transparency but only the "
                     "selected row is a valid result.  Normalisation uses the "
                     "test cycle's own vb statistics, which are observable."))
    return out


if __name__ == "__main__":
    main()
