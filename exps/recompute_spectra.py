"""Recompute the spectral-slope diagnostics from cached trajectories.

Why: ``energy_spectrum`` summed modes per shell, which adds a factor ~k to the
spectrum and biases every fitted log-log slope by +1.  Verified on synthetic
data with a prescribed |w_hat|^2 ~ k^-4 -- the summed estimator reported -2.99.
Any conclusion drawn from a *slope* (e.g. "our inertial-range slope overshoots
to -5.75 while the reference is -4.69") is therefore reading a biased
estimator, and the bias direction differs between fields only through their
shell occupancy, so it need not cancel in a comparison.

This script does not retrain anything: it reloads ``results/exp{9,10}_traj_seed*``
and refits with (a) the shell-averaged estimator and (b) the band restricted to
the resolved wavenumbers only, where a 2/3-dealiased solver has physical signal.

The 2/3 rule masks |kx| < n/3 AND |ky| < n/3, a *square*: shells survive out to
|k| = (n/3)*sqrt(2), but the shell occupancy drops sharply at |k| = n/3 because
the corner modes are removed first.  Fitting through that transition mixes two
different populations, so the honest band tops out at n/3.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.pde import energy_spectrum

RES = os.path.join(ROOT, "results")


def fit(k, s, lo, hi):
    m = (k >= lo) & (k <= hi) & (s > 1e-30) & np.isfinite(s)
    if m.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(k[m]), np.log(s[m]), 1)[0])


def analyse(path, bands):
    z = np.load(path)
    n = z["ref"].shape[-1]
    kmax = n / 3.0
    out = dict(file=os.path.basename(path), n=n, kmax_dealias=round(kmax, 2))
    fields = {}
    for key in ("ref", "base", "ours"):
        # last frame of the first test trajectory: the same field the original
        # script used for its slope fit
        w = torch.tensor(z[key][0, -1])
        _, summed = energy_spectrum(w)
        k, avged = energy_spectrum(w, average=True)
        fields[key] = dict(sum=summed, avg=avged)
    out["k"] = k.tolist()
    for lo, hi in bands:
        if hi > kmax:
            continue
        lbl = f"{lo}_{hi}"
        for key in ("ref", "base", "ours"):
            out[f"slope_sum_{key}_{lbl}"] = fit(k, fields[key]["sum"], lo, hi)
            out[f"slope_avg_{key}_{lbl}"] = fit(k, fields[key]["avg"], lo, hi)
    return out


def main():
    report = []
    specs = [("results/exp9_traj_seed*.npz", [(1, 15), (1, 21), (5, 21)]),
             ("results/exp10_traj_seed*.npz", [(5, 15), (20, 42), (20, 50)])]
    for pat, bands in specs:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            r = analyse(p, bands)
            report.append(r)
            print(json.dumps(r, indent=1), flush=True)
    with open(os.path.join(RES, "spectral_reanalysis.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("[done] results/spectral_reanalysis.json", flush=True)


if __name__ == "__main__":
    main()
