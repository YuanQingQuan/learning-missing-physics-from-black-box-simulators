"""Collapse the duplicated-timestamp rows and re-audit channel coverage.

Each CSV stores 4 rows per 100 Hz timestamp (a flattened export of several
record blocks), so ~4x redundant rows and NaN elsewhere.  Group by time first,
then count how many *timestamps* carry each channel.
"""
from __future__ import annotations

import glob
import os

import numpy as np

IDX = dict(th=2, q=8, ele=27, Vtot=16, al=42, rpm=24, qf=37)


def collapse(A):
    t = A[:, 0]
    u, inv = np.unique(t, return_inverse=True)
    out = np.full((len(u), A.shape[1]), np.nan)
    for j in range(A.shape[1]):
        col = A[:, j]
        m = np.isfinite(col)
        if not m.any():
            continue
        s = np.bincount(inv[m], weights=col[m], minlength=len(u))
        c = np.bincount(inv[m], minlength=len(u))
        out[:, j] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return u, out


def main():
    rows = []
    for p in sorted(glob.glob("data/uavdb_cub/*.csv")):
        A = np.genfromtxt(p, delimiter=",")
        if A.ndim != 2 or A.shape[1] < 43:
            continue
        t, B = collapse(A)
        cov = {k: float(np.mean(np.isfinite(B[:, i]))) for k, i in IDX.items()}
        rows.append((os.path.basename(p)[5:], t[-1] - t[0], len(t), cov))
    rows.sort(key=lambda r: -min(r[3]["al"], r[3]["ele"]))
    print("{:44s} {:>5s} {:>5s} {:>6s} {:>6s} {:>6s}".format("file", "dur", "n", "alpha", "elev", "Vtot"))
    for name, dur, n, c in rows:
        print("{:44s} {:5.1f} {:5d} {:6.2f} {:6.2f} {:6.2f}".format(
            name[:44], dur, n, c["al"], c["ele"], c["Vtot"]))
    best = [r for r in rows if r[3]["al"] > 0.5]
    print("\nalpha coverage > 50% of timestamps:", len(best), "of", len(rows))


if __name__ == "__main__":
    main()
