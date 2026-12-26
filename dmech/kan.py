"""A small Kolmogorov-Arnold network (spline-free, B-spline-free Chebyshev variant).

Used to build the frozen black-box predictor in Exp 6 and the frozen propagator
in Exp 8.  Edge functions are learnable univariate expansions, node sums are
followed by a second layer of edge functions - the standard two-layer KAN
structure with Chebyshev basis instead of B-splines.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChebyshevKANLayer(nn.Module):
    def __init__(self, nin, nout, degree=5):
        super().__init__()
        self.nin, self.nout, self.degree = nin, nout, degree
        self.coef = nn.Parameter(torch.randn(nin, nout, degree + 1) * (1.0 / (degree + 1) ** 0.5) * 0.3)
        self.base = nn.Linear(nin, nout)
        self.norm = nn.LayerNorm(nin)

    def forward(self, x):
        z = torch.tanh(self.norm(x))                      # map to [-1, 1]
        T = [torch.ones_like(z), z]
        for k in range(2, self.degree + 1):
            T.append(2 * z * T[-1] - T[-2])
        Tk = torch.stack(T[: self.degree + 1], -1)        # [B, nin, deg+1]
        spline = torch.einsum("bid,iod->bo", Tk, self.coef)
        return spline + self.base(torch.nn.functional.silu(z))


class KAN(nn.Module):
    def __init__(self, dims, degree=5, out_scale=1.0):
        super().__init__()
        self.layers = nn.ModuleList([ChebyshevKANLayer(dims[i], dims[i + 1], degree)
                                     for i in range(len(dims) - 1)])
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale)))

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.nn.functional.silu(x)
        return self.out_scale * x

    @torch.no_grad()
    def rollout(self, x0, n):
        xs, x = [x0], x0
        for _ in range(n):
            x = x + self.forward(x)
            xs.append(x)
        return torch.stack(xs, 1)

    def rollout_grad(self, x0, n):
        xs, x = [x0], x0
        for _ in range(n):
            x = x + self.forward(x)
            xs.append(x)
        return torch.stack(xs, 1)
