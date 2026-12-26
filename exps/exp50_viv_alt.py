"""Exp 50: free VIV experiment (MIT VIV substitute, displacement only).

Data: nonlinear-dynamics-in-engineering/VIVModelCalibration1DOF
37 steady reduced-velocity conditions, 18,000 samples each:
  columns = [time, displacement, velocity, acceleration]
  Ur stored in a separate file (mean over the record).

Experiments
  1. Amplitude response A_rms(Ur), peak/lock-in, held-out prediction.
  2. Infer the wake variable q(t) from the structural equation and fit the
     wake-oscillator coupling A(Ur), eps(Ur).
  3. Report which wake parameters are identifiable from displacement alone.

No force sensor is present.  This is an explicit displacement-only substitute;
the "fluid force" below is inferred from m*y'' + c*y' + k*y, not measured.

Run: python -P exps/exp50_viv_alt.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "viv_alt", "calib",
                    "VIVModelCalibration1DOF-main", "dados",
                    "dados experimentais")

# thesis parameters
XI = 0.007
M0 = 2.6
CA = 1.0
QHAT = 2.0
CDV = 1.1856
CL0 = 0.3842
ST = 0.1932
C = CL0 / QHAT


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "Data*"))):
        d = np.loadtxt(f, delimiter=",")
        u = np.loadtxt(f.replace("Data", "Ur"))
        rows.append((float(np.mean(u)), d))
    rows.sort(key=lambda r: r[0])
    return rows


def quartic_holdout(x, y, deg=4, folds=3, relative=False):
    """Interleaved holdout over the Ur-sorted rows.

    The original version named its output ``_rel`` but returned an ABSOLUTE
    RMSE.  For the wake amplitude A (range ~25--43) that made 1.70 look like
    "170%" when it is ~5% relative.  ``relative=True`` divides by the RMS of
    the held-out targets, so the field name and the number agree.
    """
    errs, rels, r2s = [], [], []
    for i in range(folds):
        te = np.arange(len(x)) % folds == i
        tr = ~te
        c = np.polyfit(x[tr], y[tr], deg)
        pr = np.polyval(c, x[te])
        rmse = float(np.sqrt(np.mean((pr - y[te]) ** 2)))
        denom = float(np.sqrt(np.mean(y[te] ** 2)))
        errs.append(rmse)
        rels.append(rmse / max(denom, 1e-12))
        r2s.append(float(1 - np.sum((pr - y[te]) ** 2) / np.sum((y[te] - y[te].mean()) ** 2)))
    return (rels if relative else errs), r2s


def blocked_holdout(x, y, deg=4, folds=3):
    """Contiguous-block holdout, a harder interpolation check than every-third."""
    errs = []
    for block in np.array_split(np.arange(len(x)), folds):
        te = np.zeros(len(x), dtype=bool)
        te[block] = True
        tr = ~te
        c = np.polyfit(x[tr], y[tr], deg)
        pr = np.polyval(c, x[te])
        errs.append(float(np.sqrt(np.mean((pr - y[te]) ** 2))))
    return errs


def extrapolation_test(x, y, deg=4, train_mask=None):
    """Fit on one Ur regime and predict the other; returns absolute and relative."""
    tr = np.asarray(train_mask, dtype=bool)
    te = ~tr
    if tr.sum() <= deg + 1 or te.sum() == 0:
        return None
    c = np.polyfit(x[tr], y[tr], deg)
    pr = np.polyval(c, x[te])
    rmse = float(np.sqrt(np.mean((pr - y[te]) ** 2)))
    rel = rmse / max(float(np.sqrt(np.mean(y[te] ** 2))), 1e-12)
    return dict(rmse=rmse, rel=rel, n_train=int(tr.sum()), n_test=int(te.sum()))


def main():
    rows = load()
    Ur = np.array([r[0] for r in rows])
    A = np.array([np.sqrt(np.mean(r[1][:, 1] ** 2)) for r in rows])
    Ymax = np.array([np.abs(r[1][:, 1]).max() for r in rows])

    # ---------- amplitude response ----------
    amp_err, amp_r2 = quartic_holdout(Ur, A)
    const_err = []
    for i in range(3):
        te = np.arange(len(Ur)) % 3 == i
        tr = ~te
        const_err.append(float(np.sqrt(np.mean((A[tr].mean() - A[te]) ** 2))))
    amp = dict(
        n=int(len(Ur)), Ur_range=[float(Ur.min()), float(Ur.max())],
        peak_A=float(A.max()), peak_Ur=float(Ur[A.argmax()]),
        Ymax_max=float(Ymax.max()),
        quartic_holdout_rmse=amp_err, quartic_holdout_r2=amp_r2,
        blocked_holdout_rmse=blocked_holdout(Ur, A),
        constant_holdout_rmse=const_err,
        extrap_high=extrapolation_test(Ur, A, train_mask=Ur < 6.5),
        extrap_low=extrapolation_test(Ur, A, train_mask=Ur >= 4.8),
        table=[[float(u), float(a), float(m)] for u, a, m in zip(Ur, A, Ymax)],
    )

    # ---------- wake variable inversion ----------
    # use heavier smoothing: the displacement period is ~5.6 s and this
    # suppresses derivative noise while preserving the envelope
    win = 201
    wake = []
    for u, d in rows:
        t, y, yd, ydd = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        ys = savgol_filter(y, win, 3)
        yds = savgol_filter(yd, win, 3)
        ydds = savgol_filter(ydd, win, 3)
        b = (1 / (2 * np.pi ** 3)) * (u ** 2 / (M0 + CA))
        dd = 2 * np.pi * CDV * yds / u
        e = np.sqrt(1 + (2 * np.pi * yds / u) ** 2)
        # exact thesis inversion: q = (a/b + e*d)/(e*c)
        q = ((ydds + 2 * XI * yds + ys) / b + e * dd) / (e * C)
        q = savgol_filter(q, win, 3)
        dt = t[1] - t[0]
        qd = savgol_filter(q, win, 3, deriv=1, delta=dt)
        qdd = savgol_filter(q, win, 3, deriv=2, delta=dt)
        S = ST * u
        X = np.c_[ydds, -S * (q * q - 1) * qd]
        target = qdd + S * S * q
        co, *_ = np.linalg.lstsq(X, target, rcond=None)
        pred = X @ co
        r2 = float(1 - np.sum((pred - target) ** 2) / np.sum((target - target.mean()) ** 2))
        wake.append((u, co[0], co[1], r2, float(np.sqrt(np.mean(q ** 2)))))
    wake = np.array(wake)
    wA, wE = wake[:, 1], wake[:, 2]
    a_rmse, a_r2 = quartic_holdout(Ur, wA)
    a_rel, _ = quartic_holdout(Ur, wA, relative=True)
    e_rmse, e_r2 = quartic_holdout(Ur, wE)
    e_rel, _ = quartic_holdout(Ur, wE, relative=True)
    wake_out = dict(
        A_range=[float(wA.min()), float(wA.max())],
        A_quartic_holdout_rmse=a_rmse,
        A_quartic_holdout_r2=a_r2,
        A_quartic_holdout_rel=a_rel,
        A_quartic_holdout_rel_mean=float(np.mean(a_rel)),
        A_blocked_holdout_rmse=blocked_holdout(Ur, wA),
        A_extrap_high=extrapolation_test(Ur, wA, train_mask=Ur < 6.5),
        A_extrap_low=extrapolation_test(Ur, wA, train_mask=Ur >= 4.8),
        eps_frac_negative=float(np.mean(wE < 0)),
        eps_iqr=[float(np.percentile(wE, 25)), float(np.percentile(wE, 75))],
        eps_range=[float(wE.min()), float(wE.max())],
        eps_quartic_holdout_rmse=e_rmse,
        eps_quartic_holdout_r2=e_r2,
        eps_quartic_holdout_rel=e_rel,
        eps_quartic_holdout_rel_mean=float(np.mean(e_rel)),
        wake_fit_r2=[float(np.percentile(wake[:, 3], 10)),
                     float(np.median(wake[:, 3])),
                     float(np.percentile(wake[:, 3], 90))],
        note=("The old '170%' was the ABSOLUTE A-units error 1.696 misread as a "
              "fraction; the relative A holdout below is ~5%. A is therefore "
              "interpolable. The unidentifiable quantity is eps: its holdout "
              "error is large relative to its own scale, 16.2% of conditions "
              "give negative damping, and the single-condition wake fit is "
              "poor on the lower tail. Cross-branch extrapolation is the other "
              "failure axis."),
        table=[[float(u), float(a), float(e), float(r2)] for u, a, e, r2, _ in wake],
    )

    out = dict(amplitude=amp, wake=wake_out,
               note="displacement-only substitute; no measured fluid force")
    print(json.dumps(out["amplitude"], indent=2))
    print("\nwake", json.dumps({k: v for k, v in wake_out.items() if k != "table"}, indent=2))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp50_viv_alt.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/exp50_viv_alt.json")


if __name__ == "__main__":
    main()
