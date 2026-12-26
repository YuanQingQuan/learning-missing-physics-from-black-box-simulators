"""NASA PCoE B0005 loader: discharge cycles only, resampled to a common SoC grid.

Two SoC conventions are kept separate, exactly as the evaluation protocol
requires:
  * ``rated``  : SoC = 1 - Q_discharged / Q_rated  (rated capacity 2.0 Ah)
  * ``initial``: SoC = 1 - Q_discharged / Q_cycle0 (capacity of the first cycle)
"""
from __future__ import annotations

import os
import numpy as np
import scipy.io as sio

RATED_AH = 2.0


def load_b0005(path):
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    b = m["B0005"]
    cycles = []
    for c in b.cycle:
        if str(c.type).strip() != "discharge":
            continue
        d = c.data
        t = np.asarray(d.Time, float)
        V = np.asarray(d.Voltage_measured, float)
        I = np.asarray(d.Current_measured, float)     # negative during discharge
        T = np.asarray(d.Temperature_measured, float)
        cap = float(getattr(d, "Capacity", np.nan))
        if len(t) < 20 or not np.isfinite(cap):
            continue
        cycles.append(dict(t=t, V=V, I=I, T=T, capacity=cap,
                           amb=float(c.ambient_temperature)))
    return cycles


def discharge_grid(cyc, n=200, convention="rated", q0=None):
    """Interpolate V, I, T onto a uniform discharged-charge fraction grid."""
    t, I = cyc["t"], cyc["I"]
    Q = np.concatenate([[0.0], np.cumsum(-I[1:] * np.diff(t))]) / 3600.0   # Ah
    Qtot = Q[-1]
    denom = RATED_AH if convention == "rated" else q0
    s = Q / denom
    keep = s <= 1.0
    if keep.sum() < 20:
        return None
    sg = np.linspace(0, min(1.0, s[keep][-1]), n)
    V = np.interp(sg, s[keep], cyc["V"][keep])
    Ig = np.interp(sg, s[keep], cyc["I"][keep])
    Tg = np.interp(sg, s[keep], cyc["T"][keep])
    return dict(soc=1.0 - sg, V=V, I=Ig, T=Tg, Q=sg * denom, capacity=cyc["capacity"])


def build_dataset(path, n=200, convention="rated"):
    cycles = load_b0005(path)
    q0 = cycles[0]["capacity"]
    out = []
    for c in cycles:
        g = discharge_grid(c, n, convention, q0)
        if g is not None:
            out.append(g)
    return out, q0
