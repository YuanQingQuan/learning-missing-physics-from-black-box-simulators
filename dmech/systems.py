"""Reference dynamics and frozen incomplete simulators.

Every ``make_*`` returns (ref_step, base_sim, meta).  The base simulator is built
from the *incomplete* equations only; it is wrapped in FrozenSim and never edited.
Reference trajectories are produced with a high-accuracy integrator.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.integrate import solve_ivp

from .core import FrozenSim

torch.set_default_dtype(torch.float64)

G = 9.80665


def rk4_step(f, x, dt):
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def reference_trajectory(f_np, x0s, dt, nsteps, rtol=1e-11, atol=1e-12):
    """High accuracy reference on a uniform grid of length nsteps+1."""
    x0s = np.atleast_2d(np.asarray(x0s, dtype=float))
    out = []
    t_eval = np.arange(nsteps + 1) * dt
    for x0 in x0s:
        sol = solve_ivp(lambda t, y: f_np(y), (0, t_eval[-1]), x0, t_eval=t_eval,
                        method="DOP853", rtol=rtol, atol=atol)
        if not sol.success or sol.y.shape[1] != len(t_eval):
            raise RuntimeError("reference integration failed: " + sol.message)
        out.append(sol.y.T)
    return torch.tensor(np.stack(out))


def make_sim(f_torch, dt, name):
    def step(x):
        return rk4_step(f_torch, x, dt)
    return FrozenSim(step, name=name)


# ---------------------------------------------------------------- exp 1
def pend_ref(s):
    th, om = s[..., 0], s[..., 1]
    return torch.stack([om, -0.3 * om - G * torch.sin(th)], -1)


def pend_base(s):
    th, om = s[..., 0], s[..., 1]
    return torch.stack([om, -G * torch.sin(th)], -1)


def make_pendulum(dt=0.05):
    f_np = lambda y: np.array([y[1], -0.3 * y[1] - G * math.sin(y[0])])
    return pend_ref, make_sim(pend_base, dt, "undamped-pendulum"), f_np


# ---------------------------------------------------------------- exp 2
# Lorenz-Stenflo (Stenflo 1996): x'=a(y-x)+s w ; y'=c x - y - x z ; z'=x y - b z ; w'=-x - a w
LS = dict(a=1.0, b=0.7, c=26.0, s=1.5)


def ls_ref(s, p=LS):
    x, y, z, w = s.unbind(-1)
    return torch.stack([p["a"] * (y - x) + p["s"] * w,
                        p["c"] * x - y - x * z,
                        x * y - p["b"] * z,
                        -x - p["a"] * w], -1)


def ls_base(s, p=LS):
    """Frozen 3-D Lorenz subsystem; w is a frozen auxiliary coordinate."""
    x, y, z, w = s.unbind(-1)
    return torch.stack([p["a"] * (y - x),
                        p["c"] * x - y - x * z,
                        x * y - p["b"] * z,
                        torch.zeros_like(w)], -1)


def make_lorenz_stenflo(dt=0.01):
    p = LS
    f_np = lambda y: np.array([p["a"] * (y[1] - y[0]) + p["s"] * y[3],
                               p["c"] * y[0] - y[1] - y[0] * y[2],
                               y[0] * y[1] - p["b"] * y[2],
                               -y[0] - p["a"] * y[3]])
    return ls_ref, make_sim(ls_base, dt, "lorenz3d-frozen-w"), f_np


# ---------------------------------------------------------------- exp 3
SELKOV = dict(a=0.08, b=0.6)


def selkov_ref(s, p=SELKOV):
    x, y = s.unbind(-1)
    return torch.stack([-x + p["a"] * y + x * x * y, p["b"] - p["a"] * y - x * x * y], -1)


def make_glycolysis(dt=0.05):
    p = SELKOV
    f_np = lambda y: np.array([-y[0] + p["a"] * y[1] + y[0] ** 2 * y[1],
                               p["b"] - p["a"] * y[1] - y[0] ** 2 * y[1]])
    return selkov_ref, None, f_np


# ---------------------------------------------------------------- exp 4
def double_pend_ref(s, damp=0.15):
    th1, th2, w1, w2 = s.unbind(-1)
    m1 = m2 = 1.0
    l1 = l2 = 1.0
    d = th1 - th2
    cd, sd = torch.cos(d), torch.sin(d)
    den = (m1 + m2) * l1 - m2 * l1 * cd ** 2
    # Cramer's rule on the standard two-body Lagrange system.  The v1 sign
    # pattern here was wrong: with damp=0 the flow did not conserve the
    # textbook energy (measured dE/dt = -0.16 / +0.29 at two test states,
    # against 1e-15 for this version), which invalidated the energy
    # certificate in exp4.  Fixed 2026-11-23.
    d1 = (-(m1 + m2) * G * torch.sin(th1) - m2 * l2 * w2 ** 2 * sd
          + m2 * G * torch.sin(th2) * cd - m2 * l1 * w1 ** 2 * sd * cd)
    d2 = ((m1 + m2) * (l1 * w1 ** 2 * sd - G * torch.sin(th2))
          + (m1 + m2) * G * torch.sin(th1) * cd + m2 * l2 * w2 ** 2 * sd * cd)
    a1 = d1 / (l1 * den) - damp * w1
    a2 = d2 / (l2 * den) - damp * w2
    return torch.stack([w1, w2, a1, a2], -1)


def double_pend_base(s):
    return double_pend_ref(s, damp=0.0)


def make_double_pendulum(dt=0.02, damp=0.15):
    def f_np(y):
        t = torch.tensor(y)
        return double_pend_ref(t, damp).numpy()
    return lambda s: double_pend_ref(s, damp), make_sim(double_pend_base, dt, "undamped-double-pendulum"), f_np


# ---------------------------------------------------------------- exp 5
ML = dict(C=20.0, gCa=4.4, gK=8.0, gL=2.0, VCa=120.0, VK=-84.0, VL=-60.0,
          V1=-1.2, V2=18.0, V3=2.0, V4=30.0, I=90.0, phi=0.04)


def ml_rhs(s, p=ML):
    V, N = s.unbind(-1)
    m_inf = 0.5 * (1 + torch.tanh((V - p["V1"]) / p["V2"]))
    n_inf = 0.5 * (1 + torch.tanh((V - p["V3"]) / p["V4"]))
    lam = p["phi"] * torch.cosh((V - p["V3"]) / (2 * p["V4"]))
    dV = (p["I"] - p["gCa"] * m_inf * (V - p["VCa"]) - p["gK"] * N * (V - p["VK"])
          - p["gL"] * (V - p["VL"])) / p["C"]
    dN = lam * (n_inf - N)
    return torch.stack([dV, dN], -1)


def make_morris_lecar(dt=1.0):
    """Base: coarse forward-Euler solver (dt=1 ms) of the same equations."""
    p = ML

    def base_step(s):
        return s + dt * ml_rhs(s, p)

    f_np = lambda y: ml_rhs(torch.tensor(y), p).numpy()
    return ml_rhs, FrozenSim(base_step, name="morris-lecar-forward-euler"), f_np


# ---------------------------------------------------------------- exp 6
def lv_rhs(s, p=None):
    """Three trophic levels: resource x, herbivore y, predator z."""
    x, y, z = s.unbind(-1)
    r, K, a1, b1, a2, b2, d1, d2 = 1.0, 1.5, 1.6, 0.7, 1.1, 0.6, 0.25, 0.15
    fx = a1 * x * y / (1 + b1 * x)
    fy = a2 * y * z / (1 + b2 * y)
    return torch.stack([r * x * (1 - x / K) - fx,
                        fx - fy - d1 * y,
                        fy - d2 * z], -1)


def make_foodchain(dt=0.1):
    f_np = lambda y: lv_rhs(torch.tensor(y)).numpy()
    return lv_rhs, None, f_np


# ---------------------------------------------------------------- exp 8
FHN = dict(eps=5.0, a=0.75, b=0.75)


def fhn_rhs(s, eps=5.0, a=0.75, b=0.75):
    v, w = s.unbind(-1)
    return torch.stack([v - v ** 3 / 3 - w, (v + a - b * w) / eps], -1)


def make_fhn(dt=0.2):
    f_np = lambda y: fhn_rhs(torch.tensor(y)).numpy()
    return fhn_rhs, None, f_np


# ---------------------------------------------------------------- exp 22: aircraft
# Longitudinal rigid-body flight dynamics with the elevator held fixed inside a
# trajectory (so the frozen step map stays a state map, and different
# trajectories sample different control settings).
#
# Reference :  CL = CLal*alpha
#              CD = CD0 + k*CL^2                  (induced-drag polar)
#              Cm = Cm0 + Cmal*alpha + Cmde*de + Cmq*qhat
# Frozen prior: CD = CD0                          (parasitic drag only)
#              Cm without Cmq                    (no pitch damping)
# Everything else (thrust, mass, inertia, lift slope, static stability) is
# shared, so the defect isolates exactly the two missing terms.
AC = dict(m=1200.0, S=16.0, cbar=1.5, Iy=2200.0, rho=1.225,
          CLal=4.8, CD0=0.028, k_ind=0.055,
          Cm0=0.02, Cmal=-0.80, Cmq=-11.0, Cmde=-1.1, T=1505.0)
# state = [V, alpha, q, theta, de]; these are the working scales, and all
# experiments run in y = x / AC_SCALE so that every channel is O(1).
AC_SCALE = (70.0, 0.1, 0.1, 0.1, 0.05)


def ac_rhs(s, p=AC, induced=True, pitch_damp=True):
    V, al, q, th, de = s.unbind(-1)
    gam = th - al
    qbar = 0.5 * p["rho"] * V ** 2
    CL = p["CLal"] * al
    CD = p["CD0"] + (p["k_ind"] * CL * CL if induced else 0.0)
    L = qbar * p["S"] * CL
    D = qbar * p["S"] * CD
    qhat = q * p["cbar"] / (2.0 * V)
    Cm = (p["Cm0"] + p["Cmal"] * al + p["Cmde"] * de
          + (p["Cmq"] * qhat if pitch_damp else 0.0))
    M = qbar * p["S"] * p["cbar"] * Cm
    Vdot = (p["T"] * torch.cos(al) - D) / p["m"] - G * torch.sin(gam)
    gdot = (L + p["T"] * torch.sin(al)) / (p["m"] * V) - G * torch.cos(gam) / V
    return torch.stack([Vdot, q - gdot, M / p["Iy"], q, torch.zeros_like(V)], -1)


def ac_rhs_np(y, p=AC, induced=True, pitch_damp=True):
    """NumPy twin of :func:`ac_rhs`, vectorised over leading axes."""
    y = np.asarray(y, dtype=float)
    V, al, q, th, de = (y[..., i] for i in range(5))
    gam = th - al
    qbar = 0.5 * p["rho"] * V ** 2
    CL = p["CLal"] * al
    CD = p["CD0"] + (p["k_ind"] * CL * CL if induced else 0.0)
    L = qbar * p["S"] * CL
    D = qbar * p["S"] * CD
    qhat = q * p["cbar"] / (2.0 * V)
    Cm = (p["Cm0"] + p["Cmal"] * al + p["Cmde"] * de
          + (p["Cmq"] * qhat if pitch_damp else 0.0))
    M = qbar * p["S"] * p["cbar"] * Cm
    Vdot = (p["T"] * np.cos(al) - D) / p["m"] - G * np.sin(gam)
    gdot = (L + p["T"] * np.sin(al)) / (p["m"] * V) - G * np.cos(gam) / V
    return np.stack([Vdot, q - gdot, M / p["Iy"], q, np.zeros_like(V)], -1)


def _ac_scaled_scale():
    return torch.tensor(AC_SCALE, dtype=torch.get_default_dtype())


def ac_ref_scaled(s, p=AC):
    sc = _ac_scaled_scale()
    return ac_rhs(s * sc, p, True, True) / sc


def ac_base_scaled(s, p=AC):
    sc = _ac_scaled_scale()
    return ac_rhs(s * sc, p, False, False) / sc


def make_aircraft(dt=0.1):
    """Returns (ref_step_scaled, FrozenSim(base), ref_np_scaled, base_np_scaled)."""
    sc = np.array(AC_SCALE)
    f_np = lambda y: ac_rhs_np(np.asarray(y) * sc, AC, True, True) / sc
    b_np = lambda y: ac_rhs_np(np.asarray(y) * sc, AC, False, False) / sc
    sim = make_sim(lambda s: ac_base_scaled(s), dt, "linear-aero-no-induced-drag-no-Cmq")
    return ac_ref_scaled, sim, f_np, b_np


def ac_trim(p=AC, V=70.0):
    """Level-flight trim with the elevator; returns [V, alpha, q, theta, de]."""
    qbar = 0.5 * p["rho"] * V ** 2
    CL = p["m"] * G / (qbar * p["S"])
    al = CL / p["CLal"]
    de = -(p["Cm0"] + p["Cmal"] * al) / p["Cmde"]
    return np.array([V, al, 0.0, al, de])
