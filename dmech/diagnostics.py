"""Invariant / statistical diagnostics for chaotic dynamics."""
from __future__ import annotations

import numpy as np


def lyapunov_spectrum(f_np, x0, dt, nsteps, transient=2000, d=None, is_map=False):
    """Benettin algorithm with per-step column renormalisation + QR.

    ``is_map=True`` means f is already a one-step propagator x_{k+1}=f(x_k)
    (frozen simulator / corrected simulator); otherwise f is a vector field and
    an RK4 step of size dt is applied internally.
    """
    prop = (lambda f, x: f(x)) if is_map else (lambda f, x: _rk4(f, x, dt))
    jac = _map_jacobian if is_map else (lambda f, x, h: _jacobian(f, x, h))
    x = np.asarray(x0, float)
    d = len(x) if d is None else d
    Q = np.eye(d)
    for _ in range(transient):
        x = prop(f_np, x)
    ssum = np.zeros(d)
    for k in range(nsteps):
        xn = prop(f_np, x)
        J = jac(f_np, x, dt)
        M = J @ Q
        nrm = np.linalg.norm(M, axis=0)
        bad = ~np.isfinite(nrm) | (nrm < 1e-14)
        if bad.any():
            R = np.random.default_rng(k).standard_normal((d, d))
            M[:, bad] = R[:, bad]
            nrm = np.linalg.norm(M, axis=0)
        M = M / nrm
        Q, Rm = np.linalg.qr(M)
        diag = np.abs(np.diag(Rm))
        sign = np.sign(np.diag(Rm))
        sign[sign == 0] = 1
        Q = Q * sign
        ssum += np.log(np.maximum(diag, 1e-300)) + np.log(nrm)
        x = xn
        if not np.isfinite(x).all():
            return np.full(d, np.nan)
    return ssum / (nsteps * dt)


def _map_jacobian(f, x, h=None, eps=1e-7):
    d = len(x)
    J = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d); e[j] = eps
        J[:, j] = (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * eps)
    return J


def _rk4(f, x, h):
    k1 = f(x); k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _jacobian(f, x, h, eps=1e-6):
    d = len(x)
    J = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d); e[j] = eps
        J[:, j] = (_rk4(f, x + e, h) - _rk4(f, x - e, h)) / (2 * eps)
    return J


def correlation_dimension(X, n_ref=600, n_pairs=None, r_fracs=(0.02, 0.05, 0.1, 0.2)):
    """Grassberger-Procaccia estimate on log-log slope of C(r)."""
    X = np.asarray(X, float)
    if len(X) > n_ref:
        X = X[np.random.default_rng(0).choice(len(X), n_ref, replace=False)]
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    iu = np.triu_indices(len(X), 1)
    dist = D[iu]
    scale = np.percentile(dist, 50)
    rs = np.array(r_fracs) * scale
    C = np.array([(dist < r).mean() for r in rs])
    ok = C > 0
    if ok.sum() < 2:
        return float("nan")
    slope = np.polyfit(np.log(rs[ok]), np.log(C[ok]), 1)[0]
    return float(slope)


def approximate_entropy(x, m=2, r_frac=0.2):
    x = np.asarray(x, float)
    n = len(x)
    r = r_frac * np.std(x)
    if r <= 0 or n < m + 2:
        return float("nan")

    def phi(mm):
        P = np.array([x[i:i + mm] for i in range(n - mm + 1)])
        C = np.zeros(len(P))
        for i in range(len(P)):
            C[i] = np.mean(np.max(np.abs(P - P[i]), axis=1) <= r)
        return np.mean(np.log(C + 1e-12))

    return float(phi(m) - phi(m + 1))


def is_fixed_point(X, tol=1e-3):
    tail = np.asarray(X)[-200:]
    return bool(np.std(tail, axis=0).max() < tol)
