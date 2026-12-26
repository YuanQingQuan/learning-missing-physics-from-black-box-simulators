"""Order verification for the alternating multi-product family.

A high-order formula that is not actually high order is the most dangerous
kind of bug in this codebase: every rollout number would still be finite and
plausible, so nothing downstream would notice.  So the scheme is verified
against an analytically integrable problem BEFORE it is used on any benchmark.

Test problem: the frozen prior is the exact linear flow of

    A = [[0, 1], [-w^2, 0]]      (harmonic oscillator, w = 1)

i.e. P_tau = exp(tau*A), computed in closed form.  Phi is pinned to the
IDENTITY by zeroing the network, which makes the composition reduce to

    Psi_2(h) = P_{h/2} o P_{h/2} = P_h

for every branch.  Then Psi_2n(h) = P_h * sum_i c_i = P_h exactly, i.e. all
orders collapse to the exact flow and the observed error must be at round-off
for every n.  That checks linearity of the combination but NOT the order.

The order check therefore uses a non-trivial Phi: a residual field b such that
the true augmented flow is exp(h(A+B)) with B a fixed linear map.  Phi is the
exact flow of B (a second closed-form exponential), while Psi_2 uses the prior
substeps.  The reference is exp(h(A+B)) in closed form.  Then:

  * error vs h must show slope 2 for Psi_2, 4 for Psi_4, 6 for Psi_6;
  * if the coefficients had the wrong exponents (k_i^-p instead of k_i^-2p)
    Psi_4 would flatten at slope 2, and Psi_6 at slope 2 as well -- so this
    test distinguishes the two derivations numerically.

Both A and B are matrices, so all flows are exact matrix exponentials and the
only error present is the composition error being measured.

Run: python -m dmech.alternating
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import torch

from .alternating import vandermonde_coeffs

torch.set_default_dtype(torch.float64)


A = np.array([[0.0, 1.0], [-1.0, -0.05]])
B = np.array([[0.0, 0.0], [-0.6, -0.9]])


def expm(M, t):
    return sla.expm(M * float(t))


def apply(E, x):
    return torch.tensor(E @ x.numpy().T, dtype=torch.float64).T


class ExactPrior:
    """P_tau = exp(tau*A) -- an exact linear prior family."""

    def step(self, x, tau):
        return apply(expm(A, tau), x)


class ExactPhi:
    """Phi(tau) = exp(tau*B) -- the exact flow of the residual field."""

    def phi(self, x, tau):
        return apply(expm(B, tau), x)


def psi2(P, Phi, x, h):
    y = P.step(x, 0.5 * h)
    y = Phi.phi(y, h)
    return P.step(y, 0.5 * h)


def psi_2n(P, Phi, x, h, n):
    c = vandermonde_coeffs(n)
    if n == 1:
        return psi2(P, Phi, x, h)
    acc = torch.zeros_like(x)
    for i in range(1, n + 1):
        hi = h / i
        y = x
        for _ in range(i):
            y = psi2(P, Phi, y, hi)
        acc = acc + float(c[i - 1]) * y
    return acc


def wrong_coeffs(n):
    """The k_i^-p variant, kept so the test can prove it is wrong."""
    k = np.arange(1, n + 1, dtype=np.float64)
    M = np.stack([k ** (-p) for p in range(n)], 0)
    rhs = np.zeros(n)
    rhs[0] = 1.0
    return np.linalg.solve(M, rhs)


def main():
    print("Vandermonde coefficients (correct, even-power constraints)")
    for n in (1, 2, 3):
        print(f"  n={n}: {vandermonde_coeffs(n)}")
    print("\nFor comparison, the k^-p variant would give")
    for n in (2, 3):
        c = wrong_coeffs(n)
        resid = float(sum(c / np.arange(1, n + 1) ** 2))
        print(f"  n={n}: {c}   sum c_i/k_i^2 = {resid:+.4f}  (must be 0)")

    x0 = torch.tensor([[1.0, 0.3]])
    H = 2.0
    hs = 2.0 ** -np.arange(1, 8)          # 0.5 ... 0.0078125
    print(f"\nGlobal error over T={H} for the augmented flow exp(H(A+B)); "
          f"slope = log2(err(h)/err(h/2))")
    print(f"{'h':>10} " + " ".join(f"{'Psi'+str(2*n):>12}" for n in (1, 2, 3))
          + f" {'wrong4':>12}")
    errs = {1: [], 2: [], 3: [], "w4": []}
    for h in hs:
        n = int(round(H / h))
        ref = apply(expm(A + B, n * h), x0)
        row = []
        for m in (1, 2, 3):
            y = x0
            for _ in range(n):
                y = psi_2n(ExactPrior(), ExactPhi(), y, h, m)
            e = float(torch.linalg.norm(y - ref) / torch.linalg.norm(ref))
            errs[m].append(e)
            row.append(e)
        # wrong-coefficient Psi_4, same branch structure
        cw = wrong_coeffs(2)
        y = x0
        for _ in range(n):
            y = (float(cw[0]) * psi2(ExactPrior(), ExactPhi(), y, h)
                 + float(cw[1]) * psi2(ExactPrior(), ExactPhi(),
                                       psi2(ExactPrior(), ExactPhi(), y, h / 2), h / 2))
        ew = float(torch.linalg.norm(y - ref) / torch.linalg.norm(ref))
        errs["w4"].append(ew)
        print(f"{h:10.6f} " + " ".join(f"{v:12.3e}" for v in row) + f" {ew:12.3e}")

    def slope(seq):
        """Slope over the h range where the error is still above round-off.

        The smallest steps hit |error| ~ 1e-14, the double-precision floor.  A
        least-squares fit through the floor is dominated by round-off and
        reports a bogus slope (Psi_6 came out 4.5 before this cut-off, while
        its successive error RATIOS were 74, 67, 65 -- i.e. 2^6).  Points below
        1e-12 are therefore excluded; the printed table keeps them so the floor
        stays visible.
        """
        a = np.array(seq)
        hh = np.array(hs)
        keep = a > 1e-12
        if keep.sum() < 2:
            return float("nan")
        return float(np.polyfit(np.log(hh[keep]), np.log(a[keep]), 1)[0])

    print("\nObserved convergence slopes (least squares over all h)")
    ok = True
    for m, want in ((1, 2.0), (2, 4.0), (3, 6.0)):
        s = slope(errs[m])
        flag = "OK" if abs(s - want) < 0.35 else "MISMATCH"
        ok = ok and flag == "OK"
        print(f"  Psi_{2*m}: slope {s:+.3f}   expected {want:+.0f}   {flag}")
    sw = slope(errs["w4"])
    print(f"  Psi_4 with k^-p coefficients: slope {sw:+.3f}   "
          f"(must NOT be ~4; it is the wrong-order control)")

    print("\n[verdict] " + ("all orders verified" if ok else "ORDER MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
