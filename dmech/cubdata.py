"""Loader for the UAVDB 26% Cub Crafters CC11-100 manoeuvre CSVs.

Channel indices follow ``data/uavdb_cub/header.txt`` (44 columns):
   0 Time(s) | 1-3 Euler phi/theta/psi (deg) | 4-6 accel | 7-9 body rates p/q/r
   10-12 mag | 13-15 GPS vel | 16 V_tot(m/s) | 17-21 lat/long/east/north/alt
   22-23 battery V/I | 24 RPM | 25 PWM% | 26-29 aileron/elevator/rudder/flap (deg)
   30 airspeed | 31 pressure | 32 temp | 33-35 filtered accel | 36-38 filtered rates (deg/s)
   39-41 body vel u/v/w | 42-43 alpha/beta (deg)

Two quirks had to be handled before any of this is usable:

* each 100 Hz timestamp is written as ~4 flat CSV rows (an export artefact of
  several record blocks), so raw row counts are ~4x the sample count and every
  channel looks 70-95% NaN.  Group by timestamp first.
* theta/psi/rates/RPM are logged at 100 Hz, the control surfaces over 61-72% of
  the timestamps (in contiguous bursts), and the GPS-derived block
  (V_tot, alpha, beta, u/v/w) at only 4.3 Hz (~0.23 s spacing).
"""
from __future__ import annotations

import glob
import os

import numpy as np

IDX = dict(t=0, phi=1, th=2, psi=3, p=7, q=8, r=9, Vtot=16, alt=21,
           rpm=24, pwm=25, ail=26, ele=27, rud=28, flap=29,
           ias=30, u=39, v=40, w=41, al=42, be=43, qf=37, pf=36, rf=38)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "uavdb_cub")


def collapse(A):
    """Average the duplicated rows that share a timestamp."""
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


def fill_sparse(t_raw, y, t, max_gap=0.30):
    """Interpolate a sparsely logged channel from raw time ``t_raw`` onto ``t``.

    Returns (y_on_t, ok) where ok marks samples inside a genuinely recorded
    stretch (no interpolation across gaps longer than ``max_gap``).
    """
    m = np.isfinite(y)
    if m.sum() < 2:
        return np.full_like(t, np.nan), np.zeros_like(t, bool)
    tv, yv = t_raw[m], y[m]
    out = np.interp(t, tv, yv)
    ok = np.ones_like(t, bool)
    for g0, g1 in zip(tv[:-1], tv[1:]):
        if g1 - g0 > max_gap:
            ok &= ~((t > g0) & (t < g1))
    return out, ok


def load_man(path, dt=0.02, t0=None, t1=None, max_gap=0.30):
    """Load one manoeuvre onto a uniform ``dt`` grid (radians / rad per s)."""
    A = np.genfromtxt(path, delimiter=",")
    t_raw, B = collapse(A)
    t0 = t_raw[0] if t0 is None else t0
    t1 = t_raw[-1] if t1 is None else t1
    n = int(round((t1 - t0) / dt)) + 1
    t = t0 + dt * np.arange(n)

    def interp(name, max_gap=max_gap):
        return fill_sparse(t_raw, B[:, IDX[name]], t, max_gap)

    d = dict(path=path, name=os.path.basename(path)[5:-4], t=t, dt=dt)

    th, d["ok_th"] = interp("th")
    d["th"] = np.deg2rad(th)
    q, d["ok_q"] = interp("q")
    d["q_degps"] = q                 # logged channel, degrees per second
    d["q"] = np.deg2rad(q)           # rad/s
    qf, _ = interp("qf")
    d["q_filt"] = np.deg2rad(qf)
    de, d["ok_de"] = interp("ele", max_gap=0.10)
    d["de"] = np.deg2rad(de)
    V, d["ok_V"] = interp("Vtot", max_gap=0.60)
    d["V"] = V
    al, d["ok_al"] = interp("al", max_gap=0.60)
    d["al"] = np.deg2rad(al)
    d["al_native"] = np.isfinite(
        np.interp(t, t_raw, np.where(np.isfinite(B[:, IDX["al"]]), 1.0, np.nan), left=np.nan, right=np.nan))
    rpm, d["ok_rpm"] = interp("rpm", max_gap=0.10)
    d["rpm"] = rpm
    flap, _ = interp("flap", max_gap=0.10)
    d["flap"] = flap
    return d


def list_man(path=None):
    return sorted(glob.glob(os.path.join(path or DATA, "*.csv")))


def find(pattern):
    return [p for p in list_man() if pattern in os.path.basename(p)]
