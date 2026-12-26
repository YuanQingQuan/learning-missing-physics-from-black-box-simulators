"""Black-box separation of a missing physical term from integrator truncation.

Derivation (any consistent base integrator)::

    D_h       = (Phi_h - S_h)/h                 = g + A h   + O(h^2)
    D_{h/2}^2 = (Phi_h - S_{h/2} o S_{h/2})/h   = g + A h/2 + O(h^2)

The physical increment ``g`` is the **zero-order** term: both propagators start
from the same state, so their first Taylor terms differ by exactly ``g``.  What
differs at next order is the curvature term ``(Df f)``, which is O(h) after the
division by h.  The truncation is therefore *first* order, not the O(h^5) local
error of RK4, and the ordinary Richardson pair is the right elimination::

    g = 2 D_{h/2}^2 - D_h + O(h^2)

Two earlier versions of this module were wrong, and both were caught by the
unit test rather than by reasoning:

1. assuming the leading error was the RK4 local error and using r = 1/16;
2. comparing a two-half-step defect over a 2h window with a one-step defect
   over an h window, which makes D2 approximately 2g (measured omega-coefficient
   -0.63 instead of -0.30).  Half steps must use the *same* [k, k+h] window:
   two steps of h/2 land exactly on the next stored sample.

Both defects are now evaluated on the same interval [x_k, x_{k+1}].
"""
from __future__ import annotations

import torch


@torch.no_grad()
def model_defect(sim, Xref, dt, mode="flow"):
    """D_k = (x_{k+1}^ref - S_h(x_k^ref)) / dt (flow) or the raw map defect."""
    s = sim.step(Xref[:, :-1])
    return (Xref[:, 1:] - s) / (dt if mode == "flow" else 1.0)


@torch.no_grad()
def model_defect_twohalf(sim_half, Xref, dt, mode="flow"):
    """Same interval [x_k, x_{k+1}], reached by two steps of h/2."""
    b = sim_half.step(sim_half.step(Xref[:, :-1]))
    return (Xref[:, 1:] - b) / (dt if mode == "flow" else 1.0)


@torch.no_grad()
def derivative_5point(Xref, dt, order=4):
    """O(dt^4) central-difference derivative of the REFERENCE trajectory.

    Why this beats the shipped ``D = (x_{k+1} - S(x_k))/dt``
    --------------------------------------------------------
    ``D`` is a backward difference over one step.  By the midpoint rule it
    approximates ``f(x(t_k + dt/2))``, but the symbolic library is evaluated at
    ``x(t_k)``, so there is an O(dt) time mismatch *and* an O(dt) truncation
    term.  Measured on Lorenz-Stenflo (dt=0.01, 6000 samples):

        D = (x_{k+1}-S(x_k))/dt        dx: a=-0.0023  s=1.49275   (0.49% on s)
        exact f at the midpoint        dx: a= 1.0000  s=1.50000   (0)
        5-point central diff of refs   dx: a= 0.99999985 s=1.49999999 (7e-8)

    The residual 0.49% was therefore never a regressor problem (Ridge
    shrinkage was measured at <1e-5, and cond([y-x, w]) = 2.45, so no
    collinearity either) -- it was the finite-difference stencil.  This matters
    because the whole symbolic-identification claim rests on coefficient
    accuracy, and the ANI paper reports 0.40% on the same coefficient.

    Requires the reference trajectory to be densely sampled and smooth, which
    it is: all benchmark references come from DOP853 at rtol=1e-11 or from a
    converged spectral solver.  The returned array is aligned with
    ``Xref[:, 2:-2]``: the window [k-2, k+2] centred on each sample.

    ``order=2`` gives the ordinary 3-point stencil; ``order=4`` the 5-point one.
    """
    h = float(dt)
    if order == 2:
        if Xref.shape[1] < 3:
            raise ValueError("need >= 3 samples for a 3-point stencil")
        return (Xref[:, 2:] - Xref[:, :-2]) / (2.0 * h)
    if Xref.shape[1] < 5:
        raise ValueError("need >= 5 samples for a 5-point stencil")
    return (-Xref[:, 4:] + 8.0 * Xref[:, 3:-1] - 8.0 * Xref[:, 1:-3]
            + Xref[:, :-4]) / (12.0 * h)


def derivative_centers(Xref, order=4):
    """States aligned with :func:`derivative_5point`'s output."""
    return Xref[:, 2:-2] if order == 4 else Xref[:, 1:-1]


@torch.no_grad()
def defect_regression_pairs(sim, Xref, dt, mode="flow", order=4):
    """(states, targets) for symbolic distillation, under one of two routes.

    ``order=None`` reproduces the shipped route: teacher-forced defect of the
    frozen simulator, ``D = (x_{k+1} - S(x_k))/dt``, states at ``x_k``.
    ``order in (2,4)`` uses the high-order derivative of the reference and
    states at the stencil centre.  The latter is the honest target when the
    goal is *the physical term*, because it is a much better approximation of
    the continuous derivative and removes the O(dt) time mismatch.
    """
    if order is None:
        D = model_defect(sim, Xref, dt, mode)
        return Xref[:, :-1].reshape(-1, Xref.shape[-1]), D.reshape(-1, D.shape[-1])
    D = derivative_5point(Xref, dt, order)
    Xc = derivative_centers(Xref, order)
    return Xc.reshape(-1, Xc.shape[-1]), D.reshape(-1, D.shape[-1])


def separate_defect(sim_h, sim_half, Xref, dt, order=1, mode="flow"):
    """Returns (g_phys, D_h, D_twohalf) on a common time window.

    ``order`` is the empirical order of the leading residual after division by
    h (1 for the curvature term).  Generic form: (2^p D2 - D1)/(2^p - 1).
    """
    D1 = model_defect(sim_h, Xref, dt, mode)
    D2 = model_defect_twohalf(sim_half, Xref, dt, mode)
    r = 2.0 ** (-order)
    return (D2 - r * D1) / (1.0 - r), D1, D2


def truncation_estimate(D_h, D_h2, order=1):
    """Higher-order residual still present in g_phys, for reporting."""
    r = 2.0 ** (-order)
    return (D_h - D_h2) / (1.0 - r)
