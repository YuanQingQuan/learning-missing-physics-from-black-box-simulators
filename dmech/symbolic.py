"""Sparse symbolic distillation of a learned correction field.

Given a trained corrector g(x), sample it on the visited state distribution and
fit a sparse library expansion with sequential thresholded least squares
(STRidge).  Output is a compact expression per state component.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch


def poly_library(X, degree=2, names=None, extra=None):
    """Monomial library up to `degree`; `extra` adds callables (e.g. sin)."""
    n, d = X.shape
    cols, labels = [np.ones(n)], ["1"]
    names = names or [f"x{i}" for i in range(d)]
    for k in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(d), k):
            v = np.ones(n)
            for j in combo:
                v = v * X[:, j]
            cols.append(v)
            lab = "*".join(names[j] for j in combo)
            labels.append(lab)
    if extra:
        for lab, fn in extra.items():
            cols.append(fn(X))
            labels.append(lab)
    return np.stack(cols, 1), labels


def stridge(Theta, y, lam=0.05, tol=0.02, max_iter=30):
    """Sequential thresholded ridge regression."""
    w = np.linalg.lstsq(Theta, y, rcond=None)[0]
    for _ in range(max_iter):
        small = np.abs(w) < tol
        if small.all():
            break
        w[small] = 0.0
        big = ~small
        if not big.any():
            break
        A = Theta[:, big]
        w[big] = np.linalg.solve(A.T @ A + lam * np.eye(big.sum()), A.T @ y)
    return w


def expr(w, labels, tol=1e-3):
    terms = [f"{c:+.4f}*{l}" for c, l in zip(w, labels) if abs(c) > tol and l != "1"]
    if abs(w[0]) > tol:
        terms.insert(0, f"{w[0]:+.4f}")
    return " ".join(terms) if terms else "0"


def make_poly_fn(sym, degree=3, names=None):
    """Turn distilled coefficients back into a callable vector field.

    Re-injecting only one selected term (e.g. x*x*y) double-counts the part of
    the nonlinearity that the affine base already absorbed during fitting, so
    the honest test is to re-inject the *whole* distilled correction.
    """
    d = len(sym)
    names = names or [f"x{i}" for i in range(d)]
    idx = {l: k for k, l in enumerate(names)}

    def fn(s):
        s = torch.as_tensor(s)
        cols = [torch.ones_like(s[..., 0])]
        labels = ["1"]
        for k in range(1, degree + 1):
            for combo in itertools.combinations_with_replacement(range(d), k):
                v = torch.ones_like(s[..., 0])
                for j in combo:
                    v = v * s[..., j]
                cols.append(v)
                labels.append("*".join(names[j] for j in combo))
        Theta = torch.stack(cols, -1)
        out = []
        for j in range(d):
            w = torch.zeros(len(labels), dtype=Theta.dtype)
            for l, c in sym[j]["coeffs"].items():
                if l in labels:
                    w[labels.index(l)] = c
            out.append(Theta @ w)
        return torch.stack(out, -1)

    return fn


def distill_data(Xsamples, Y, degree=2, names=None, tol=0.02, lam=0.05,
                 max_terms=None, extra=None):
    """Sparse distillation from a (states, targets) pair.

    The target does not have to be a network's output: the teacher-forced model
    defect D = (x_{k+1} - S(x_k))/dt is the honest object to symbolically
    identify, because a trained corrector carries whatever rollout
    compensation the optimiser added on top of the physical term.
    """
    Xsamples = np.asarray(Xsamples)
    Y = np.asarray(Y)
    Theta, labels = poly_library(Xsamples, degree, names, extra)
    norms = np.linalg.norm(Theta, axis=0) / np.sqrt(len(Theta))
    norms[norms < 1e-12] = 1.0
    Tn = Theta / norms
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        best = None
        for t in np.geomspace(tol, max(tol * 40, 0.5), 12):
            w = stridge(Tn, y, lam=lam, tol=t)
            wn = w / norms
            pred = Theta @ wn
            rel = np.linalg.norm(pred - y) / max(np.linalg.norm(y), 1e-12)
            nterm = int((np.abs(wn) > 1e-4).sum())
            if rel < 0.10 and (max_terms is None or nterm <= max_terms):
                best = (wn, rel, nterm)
                break
            if best is None or rel < best[1]:
                best = (wn, rel, nterm)
        wn, rel, nterm = best
        out.append(dict(expr=expr(wn, labels), rel_fit=float(rel), n_terms=nterm,
                        coeffs={l: float(c) for c, l in zip(wn, labels) if abs(c) > 1e-4}))
    return out


def distill(corrector, Xsamples, degree=2, names=None, tol=0.02, lam=0.05,
            max_terms=None, extra=None):
    with torch.no_grad():
        G = corrector(torch.tensor(Xsamples)).numpy()
    return distill_data(Xsamples, G, degree=degree, names=names, tol=tol, lam=lam,
                        max_terms=max_terms, extra=extra)
