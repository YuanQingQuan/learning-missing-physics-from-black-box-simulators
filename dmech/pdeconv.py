"""Convolutional correctors for PDE states (periodic padding).

The correction is a *local* operator: it sees a stencil of the coarse state and
outputs an increment of the same shape.  Locality + periodic padding keeps the
learned closure translation equivariant, which is what makes it transfer across
initial conditions and grid positions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _admissible(U, gamma, eps=1e-10):
    rho = U[..., 0]
    p = (gamma - 1) * (U[..., 2] - 0.5 * U[..., 1] ** 2 / rho.clamp_min(1e-12))
    return (rho > eps) & (p > eps) & torch.isfinite(p)


def _conserve_admissible(U, flux, gamma, niter=20):
    """Limit the interface fluxes so the update stays physically admissible.

    Componentwise FCT bounds do NOT preserve positivity of pressure: the set
    {rho>0, p>0} is convex in (rho, m, E) but is not a box.  A per-cell damping
    factor theta_i is found by bisection (convexity guarantees it exists), then
    each interface takes s_i = min(theta_i, theta_{i+1}).  Scaling fluxes rather
    than cell increments keeps the update in conservative telescoping form.
    A single global fallback covers the residual cases where the two-sided
    minimum is still not enough.
    """
    def cell_upd(th, f):
        return U + (torch.roll(f, 1, dims=-2) - f) * th

    # cells the base solver already broke are not the corrector's responsibility;
    # including them would drive every damping factor to zero and kill learning
    base_ok = _admissible(U, gamma)

    def ok_of(Un):
        return (_admissible(Un, gamma) | ~base_ok)

    out_full = torch.roll(flux, 1, dims=-2) - flux
    lo = torch.zeros_like(U[..., :1])
    hi = torch.ones_like(U[..., :1])
    for _ in range(niter):
        mid = 0.5 * (lo + hi)
        ok = ok_of(cell_upd(mid, flux))[..., None]
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    s = torch.minimum(lo, torch.roll(lo, -1, dims=-2))
    f = s * flux
    out = torch.roll(f, 1, dims=-2) - f
    if bool(ok_of(U + out).all()):
        return out

    def upd(g):
        ff = g * flux
        return U + (torch.roll(ff, 1, dims=-2) - ff)

    glo = torch.zeros_like(flux[..., :1])
    ghi = torch.ones_like(flux[..., :1])
    for _ in range(niter):
        mid = 0.5 * (glo + ghi)
        ok = ok_of(upd(mid)).all(dim=(-2, -1), keepdim=True)
        glo = torch.where(ok, mid, glo)
        ghi = torch.where(ok, ghi, mid)
    return upd(glo) - U


class PDECorrector(nn.Module):
    def __init__(self, channels=3, width=32, depth=3, out_scale=0.05, dim=1,
                 kernel=5, act="gelu"):
        super().__init__()
        Conv = nn.Conv1d if dim == 1 else nn.Conv2d
        pad = kernel // 2
        self.dim = dim
        act_fn = {"gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}[act]
        layers = []
        d = channels
        for i in range(depth):
            layers.append(Conv(d, width, kernel, padding=pad, padding_mode="circular"))
            layers.append(act_fn())
            d = width
        self.body = nn.Sequential(*layers)
        self.head = Conv(width, channels, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale)))

    def forward(self, x):
        # x: [B, n, C] (1-D) or [B, n, n, C] (2-D) -> channel-first
        if self.dim == 1:
            z = x.permute(0, 2, 1)
            y = self.head(self.body(z))
            return self.out_scale * y.permute(0, 2, 1)
        z = x.permute(0, 3, 1, 2)
        y = self.head(self.body(z))
        return self.out_scale * y.permute(0, 2, 3, 1)


class EulerCorrector(nn.Module):
    """Admissibility-preserving closure for the 1-D Euler system.

    The network proposes *relative* changes of density and total energy and an
    absolute momentum change; the amplitudes are capped so that the corrected
    state stays in the physical set (rho > 0, p > 0).  Without this projection a
    learned anti-diffusion term readily produces negative pressure at a shock
    and the rollout diverges.
    """

    def __init__(self, width=32, depth=3, gamma=1.4, rel=0.05, mom=0.02,
                 shock_tau=0.25, fct=False):
        super().__init__()
        self.net = PDECorrector(channels=3, width=width, depth=depth,
                                out_scale=1.0, dim=1, kernel=5)
        self.gamma = gamma
        self.rel = rel
        self.mom = mom
        self.shock_tau = shock_tau
        self.fct = fct

    def forward(self, U):
        d = torch.tanh(self.net(U))
        rho = U[..., 0]
        E = U[..., 2]
        drho = self.rel * rho * d[..., 0]
        dmom = self.mom * (rho.abs() + 1e-6) * d[..., 1]
        dE = self.rel * E * d[..., 2]
        out = torch.stack([drho, dmom, dE], -1)
        # shock sensor: the learned anti-diffusion is only trusted in smooth
        # regions (flux-corrected-transport idea).  Near a discontinuity the
        # gate closes and the TVD base solver is left in charge.
        r = rho
        d1 = r - torch.roll(r, 1, dims=-2)
        d2 = torch.roll(r, -1, dims=-2) - 2 * r + torch.roll(r, 1, dims=-2)
        sensor = d2.abs() / (d1.abs() + torch.roll(d1, -1, dims=-2).abs() + 1e-8)
        if self.shock_tau is None:
            gate = torch.ones_like(rho).unsqueeze(-1)
        else:
            gate = torch.exp(-(sensor / self.shock_tau) ** 2).unsqueeze(-1)
        out = out * gate
        if self.fct:
            # Discrete maximum principle (flux-corrected-transport bound).
            # The increment may move a cell towards its neighbours but never
            # beyond their envelope, so no new extremum -- and therefore no new
            # spurious oscillation -- can be created, even at a shock.  This is
            # what lets the anti-diffusion act *at* the discontinuity instead of
            # being switched off there.
            up = torch.roll(U, -1, dims=-2)
            dn = torch.roll(U, 1, dims=-2)
            lo = torch.minimum(torch.minimum(up, dn), U)
            hi = torch.maximum(torch.maximum(up, dn), U)
            out = torch.minimum(torch.maximum(out, lo - U), hi - U)
        Un = U + out
        rho_n = Un[..., 0]
        p_n = (self.gamma - 1) * (Un[..., 2] - 0.5 * Un[..., 1] ** 2 / rho_n.clamp_min(1e-9))
        bad = (rho_n < 1e-6) | (p_n < 1e-6) | ~torch.isfinite(p_n)
        # hard admissibility fallback: where the increment would leave the
        # physical set, drop it entirely and let the TVD solver advance.
        out = torch.where(bad[..., None], torch.zeros_like(out), out)
        return out


class EulerFluxCorrector(nn.Module):
    """Conservative learned anti-diffusion with a Zalesak flux limiter.

    A state-space additive correction is *not* conservative: it changes the
    cell totals and therefore violates Rankine-Hugoniot, which shows up as a
    drifting shock position and a large L2 error even when the profile looks
    sharper.  Here the network instead proposes an interface flux A_{i+1/2} and
    the update is the telescoping difference -(A_{i+1/2} - A_{i-1/2}), so mass,
    momentum and energy are conserved exactly.

    The fluxes are then bounded by Zalesak's flux-corrected-transport limiter so
    that no cell leaves the envelope of its neighbours.  The result is a learned
    anti-diffusion that may act *at* a discontinuity -- exactly where the TVD
    base loses accuracy -- while creating no new extremum, hence no spurious
    oscillation.
    """

    def __init__(self, width=32, depth=4, gamma=1.4, rel=0.05, kernel=5,
                 shock_tau=None):
        super().__init__()
        self.net = PDECorrector(channels=3, width=width, depth=depth,
                                out_scale=1.0, dim=1, kernel=kernel)
        self.gamma = gamma
        self.rel = rel
        self.n_fallback = 0
        # Sensor-gated hybrid (exp7 rel/TV tension).  Total variation is
        # concentrated at shocks; smooth regions carry almost none.  A free-sign
        # flux improves rel-L2 by correcting smooth-region diffusion but, applied
        # at shocks, smears them and drops TV (1.78 vs ref 2.53).  Gating the
        # free-sign flux OFF at shocks (Jameson sensor) lets it fix the smooth
        # field -- where the rel error lives -- while the TVD base keeps the
        # discontinuities sharp, so rel and TV improve together instead of
        # trading off.
        self.shock_tau = shock_tau

    def forward(self, U):
        eps = 1e-12
        Up = torch.roll(U, -1, dims=-2)
        Um = torch.roll(U, 1, dims=-2)
        scale = 0.5 * (U.abs() + Up.abs()) + 1e-6
        A = self.rel * scale * torch.tanh(self.net(U))     # flux at (i, i+1)
        if self.shock_tau is not None:
            r = U[..., 0]
            d1 = r - torch.roll(r, 1, dims=-2)
            d2 = torch.roll(r, -1, dims=-2) - 2 * r + torch.roll(r, 1, dims=-2)
            sensor = d2.abs() / (d1.abs() + torch.roll(d1, -1, dims=-2).abs() + 1e-8)
            gate = torch.exp(-(sensor / self.shock_tau) ** 2).unsqueeze(-1)
            A = A * gate
        Am = torch.roll(A, 1, dims=-2)                     # flux at (i-1, i)

        lo = torch.minimum(torch.minimum(Um, Up), U)
        hi = torch.maximum(torch.maximum(Um, Up), U)
        Qp = (hi - U).clamp_min(0.0)
        Qm = (lo - U).clamp_max(0.0)
        Pp = Am.clamp_min(0.0) + (-A).clamp_min(0.0)
        Pm = Am.clamp_max(0.0) + (-A).clamp_max(0.0)
        Rp = torch.minimum(torch.ones_like(Qp), Qp / (Pp + eps))
        Rm = torch.minimum(torch.ones_like(Qm), Qm / (Pm - eps))
        Rp_n, Rm_n = torch.roll(Rp, -1, dims=-2), torch.roll(Rm, -1, dims=-2)
        C = torch.where(A >= 0, torch.minimum(Rm, Rp_n), torch.minimum(Rp, Rm_n))
        CA = C * A
        return _conserve_admissible(U, CA, self.gamma)


class EulerLimiterCorrector(nn.Module):
    """Learned *limiter* for a TVD base solver, written as an external
    conservative correction.

    A generic CNN on the raw state has to rediscover what a limiter already
    knows: that the amount of anti-diffusion allowed at an interface depends on
    the local smoothness ratio r = upwind jump / downwind jump, and on the local
    CFL number.  Feeding those features instead of the raw state collapses the
    hypothesis space to a scalar function alpha(r, nu) in [0, 1] -- a learned
    replacement for minmod -- which is far easier to identify from a handful of
    Riemann problems and transfers across initial conditions.

    The anti-diffusive flux is the Lax-Wendroff excess over upwind,
        A_{i+1/2} = alpha * (1 - nu) / 2 * (U_{i+1} - U_i),
    applied in conservative telescoping form and then bounded by Zalesak's
    limiter, so the scheme creates no new extremum and conserves the totals.
    """

    def __init__(self, gamma=1.4, dx=1.0 / 128, dt=1e-3, width=32, depth=3,
                 nvar=3):
        super().__init__()
        self.gamma, self.dx, self.dt, self.nvar = gamma, dx, dt, nvar
        # per-interface features: smoothness ratio of each variable (+ its
        # inverse), the local CFL number, and the local compression indicator
        nfeat = 2 * nvar + 2
        layers = []
        d = nfeat
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers += [nn.Linear(width, nvar)]
        self.mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, -2.0)   # start near alpha ~ 0.12
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, U):
        eps = 1e-10
        Up = torch.roll(U, -1, dims=-2)
        Um = torch.roll(U, 1, dims=-2)
        down = Up - U
        up = U - Um
        r = up / (down + torch.sign(down + eps) * eps)
        r = r.clamp(-4.0, 4.0)
        rinv = (down / (up + torch.sign(up + eps) * eps)).clamp(-4.0, 4.0)
        rho = U[..., 0].clamp_min(1e-8)
        mom = U[..., 1]
        E = U[..., 2]
        p = ((self.gamma - 1) * (E - 0.5 * mom ** 2 / rho)).clamp_min(1e-8)
        u = mom / rho
        c = torch.sqrt(self.gamma * p / rho)
        speed = (u.abs() + c)
        nu = (0.5 * (speed + torch.roll(speed, -1, dims=-2)) * self.dt / self.dx).clamp(0, 1)
        comp = -(torch.roll(u, -1, dims=-2) - u)          # compression > 0
        feat = torch.cat([r, rinv, nu.unsqueeze(-1), comp.unsqueeze(-1)], -1)
        alpha = torch.sigmoid(self.gain * self.mlp(feat))
        A = alpha * (0.5 * (1 - nu)).unsqueeze(-1) * down

        Am = torch.roll(A, 1, dims=-2)
        lo = torch.minimum(torch.minimum(Um, Up), U)
        hi = torch.maximum(torch.maximum(Um, Up), U)
        Qp = (hi - U).clamp_min(0.0)
        Qm = (lo - U).clamp_max(0.0)
        Pp = Am.clamp_min(0.0) + (-A).clamp_min(0.0)
        Pm = Am.clamp_max(0.0) + (-A).clamp_max(0.0)
        Rp = torch.minimum(torch.ones_like(Qp), Qp / (Pp + eps))
        Rm = torch.minimum(torch.ones_like(Qm), Qm / (Pm - eps))
        Rp_n, Rm_n = torch.roll(Rp, -1, dims=-2), torch.roll(Rm, -1, dims=-2)
        C = torch.where(A >= 0, torch.minimum(Rm, Rp_n), torch.minimum(Rp, Rm_n))
        CA = C * A
        return _conserve_admissible(U, CA, self.gamma)


class EulerAntiDiffCorrector(nn.Module):
    """Sign-definite anti-diffusion: the closure can only sharpen, never smooth.

    Diagnosis of the free-sign EulerFluxCorrector on exp7: tv_ours 1.78 vs
    tv_base 2.31 vs tv_ref 2.53 -- rel-L2 rewards smoothing, so a free-sign
    flux learns net *diffusion* and a soft TV penalty cannot outweigh that
    incentive.  Here the interface flux is constrained by its form:

        A_{i+1/2} = alpha * 0.5 * nu * (1 - nu) * (U_{i+1} - U_i),
        alpha = sigmoid(MLP(r, 1/r, nu, compression)) in (0, 1),

    i.e. a nonnegative fraction of the Lax-Wendroff anti-diffusive excess over
    upwind (nu = |lambda| dt/dx is the local CFL number; v1's
    EulerLimiterCorrector omitted the nu factor, over-antidiffusing ~3-5x).
    A is a nonnegative multiple of the downwind jump, so the correction can
    only steepen existing structure -- the TV budget is enforced by the
    operator, not by a penalty.  Zalesak limiting forbids new extrema and
    _conserve_admissible keeps rho, p positive while conserving the totals.
    """

    def __init__(self, gamma=1.4, dx=1.0 / 128, dt=1e-3, width=32, depth=3,
                 nvar=3, tv_neutral=True, base_step=None):
        super().__init__()
        self.gamma, self.dx, self.dt, self.nvar = gamma, dx, dt, nvar
        self.tv_neutral = tv_neutral
        # When the frozen step is supplied, the TV budget is imposed on the
        # *combined* update S(U)+g(U) against the pre-step state U: the scheme
        # as a whole may not create variation.  The TVD base loses too much TV
        # (2.31 vs ref 2.53); the correction may restore it up to that ceiling.
        # Without base_step the budget applies to g alone (TV-neutral g).
        self.base_step = base_step
        nfeat = 2 * nvar + 2
        layers = []
        d = nfeat
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers += [nn.Linear(width, nvar)]
        self.mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)          # start at alpha = 0.5
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, U):
        eps = 1e-10
        if self.base_step is not None:
            with torch.no_grad():
                Ub = self.base_step(U)
            tv_budget = U[..., 0]
        else:
            Ub = U
            tv_budget = U[..., 0]
        Up = torch.roll(Ub, -1, dims=-2)
        Um = torch.roll(Ub, 1, dims=-2)
        down = Up - Ub
        up = Ub - Um
        r = (up / (down + torch.sign(down + eps) * eps)).clamp(-4.0, 4.0)
        rinv = (down / (up + torch.sign(up + eps) * eps)).clamp(-4.0, 4.0)
        rho = Ub[..., 0].clamp_min(1e-8)
        mom = Ub[..., 1]
        E = Ub[..., 2]
        p = ((self.gamma - 1) * (E - 0.5 * mom ** 2 / rho)).clamp_min(1e-8)
        u = mom / rho
        c = torch.sqrt(self.gamma * p / rho)
        speed = u.abs() + c
        nu = (0.5 * (speed + torch.roll(speed, -1, dims=-2)) * self.dt / self.dx).clamp(0, 1)
        comp = -(torch.roll(u, -1, dims=-2) - u)
        feat = torch.cat([r, rinv, nu.unsqueeze(-1), comp.unsqueeze(-1)], -1)
        alpha = torch.sigmoid(self.gain * self.mlp(feat))
        A = alpha * (0.5 * nu * (1 - nu)).unsqueeze(-1) * down

        Am = torch.roll(A, 1, dims=-2)
        lo = torch.minimum(torch.minimum(Um, Up), Ub)
        hi = torch.maximum(torch.maximum(Um, Up), Ub)
        Qp = (hi - Ub).clamp_min(0.0)
        Qm = (lo - Ub).clamp_max(0.0)
        Pp = Am.clamp_min(0.0) + (-A).clamp_min(0.0)
        Pm = Am.clamp_max(0.0) + (-A).clamp_max(0.0)
        Rp = torch.minimum(torch.ones_like(Qp), Qp / (Pp + eps))
        Rm = torch.minimum(torch.ones_like(Qm), Qm / (Pm - eps))
        Rp_n, Rm_n = torch.roll(Rp, -1, dims=-2), torch.roll(Rm, -1, dims=-2)
        C = torch.where(A >= 0, torch.minimum(Rm, Rp_n), torch.minimum(Rp, Rm_n))
        CA = C * A
        if self.tv_neutral:
            # TV budget projection.  Per-step anti-diffusion compounds over a
            # 573-step rollout: the sign-definite variant alone overshot TV to
            # 3.18/3.33 (ref 2.53/2.59).  TV_rho(base + s*incr) is convex in the
            # scalar s, so {s : TV(s) <= budget} is an interval containing 0
            # (the TVD base is TV-non-increasing) and bisection finds its right
            # end.  The correction may REDISTRIBUTE variation (steepen a shock,
            # flatten elsewhere) but the combined scheme never creates it --
            # the same operator-form invariant as the skew-adjoint transport
            # closure in exp9, here for total variation.
            tb = (tv_budget[..., 1:] - tv_budget[..., :-1]).abs().sum(-1, keepdim=True)
            def tv_of(s_):
                f_ = s_ * CA
                Un = Ub + torch.roll(f_, 1, dims=-2) - f_
                r = Un[..., 0]
                return (r[..., 1:] - r[..., :-1]).abs().sum(-1, keepdim=True)
            lo = torch.zeros_like(CA[..., :1])
            hi = torch.ones_like(CA[..., :1])
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                ok = (tv_of(mid) <= tb + 1e-9).unsqueeze(-1)
                lo = torch.where(ok, mid, lo)
                hi = torch.where(ok, hi, mid)
            CA = lo * CA
        return _conserve_admissible(Ub, CA, self.gamma)


class TransportCorrector(nn.Module):
    """Learned *divergence-free transport* closure for 2-D vorticity.

    Instead of letting a CNN emit an arbitrary tendency, the network emits a
    streamfunction psi_theta and the correction is the transport operator

        g(w) = -div( u_theta w ),   u_theta = (d_y psi_theta, -d_x psi_theta).

    u_theta is divergence-free by construction, so the operator is skew-adjoint:
    <w, g(w)> = 0 and mean(g) = 0.  It therefore *redistributes* enstrophy across
    scales without creating or destroying it -- which is exactly what the
    missing advection does -- and leaves dissipation to the base solver's
    viscous term acting on the small scales the transport generates.

    This is different from bolting an invariant projection onto a free-form
    CNN output: that only rescales the field globally and was measured to make
    things worse.  Here the invariant is a property of the operator's form.
    """

    def __init__(self, n, width=24, depth=3, out_scale=0.05, L=2 * np.pi,
                 skew=True):
        super().__init__()
        self.n = n
        self.skew = skew
        self.net = PDECorrector(channels=2, width=width, depth=depth,
                                out_scale=1.0, dim=2, kernel=5)
        m = n // 2 + 1
        dt_ = torch.get_default_dtype()
        kx = torch.tensor(np.fft.fftfreq(n, d=1.0 / n)[:, None].repeat(m, 1), dtype=dt_)
        ky = torch.tensor(np.fft.rfftfreq(n, d=1.0 / n)[None, :].repeat(n, 0), dtype=dt_)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        k2 = (kx ** 2 + ky ** 2).clamp_min(1.0)
        self.register_buffer("k2", k2)
        kmax = n / 3
        self.register_buffer("mask", ((kx.abs() < kmax) & (ky.abs() < kmax)).to(dt_))
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale)))

    def _ir(self, h):
        return torch.fft.irfft2(h, s=(self.n, self.n))

    def forward(self, w):
        n = self.n
        w_hat = torch.fft.rfft2(w) * self.mask
        # every field entering a product must live in the *same* retained band,
        # otherwise Galerkin skew-adjointness is broken by the truncation
        wm = self._ir(w_hat)
        psi_ref = self._ir(w_hat / self.k2)
        sw = wm.detach().std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        sp = psi_ref.detach().std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        inp = torch.stack([wm / sw, psi_ref / sp], -1)
        psi = self.out_scale * sp * self.net(inp)[..., 0]
        psi_hat = torch.fft.rfft2(psi) * self.mask
        u = self._ir(1j * self.ky * psi_hat)
        v = self._ir(-1j * self.kx * psi_hat)
        div = self._ir((1j * self.kx * torch.fft.rfft2(u * wm)
                        + 1j * self.ky * torch.fft.rfft2(v * wm)) * self.mask)
        if self.skew:
            # skew-symmetric split: identical to -div(u w) in the continuum for
            # divergence-free u, but exactly skew-adjoint under Galerkin
            # truncation, so <w, g> = 0 to round-off
            adv = self._ir(1j * self.kx * w_hat) * u + self._ir(1j * self.ky * w_hat) * v
            adv_hat = torch.fft.rfft2(adv) * self.mask
            return -0.5 * (div + self._ir(adv_hat))
        return -div


class SpectralCorrector(nn.Module):
    """Fourier-space closure for 2-D vorticity: learns a subgrid tendency.

    Operates on the truncated wavenumber set of the coarse grid, so it cannot
    invent resolved-scale content; a low-pass envelope keeps the correction in
    the unresolved band, mimicking an eddy-viscosity / backscatter split.
    """

    def __init__(self, n, width=24, depth=3, out_scale=0.02, modes=None,
                 band="high", conserve=False):
        super().__init__()
        self.n = n
        self.net = PDECorrector(channels=2, width=width, depth=depth,
                                out_scale=out_scale, dim=2, kernel=5)
        kx = torch.fft.fftfreq(n) * n
        ky = torch.fft.rfftfreq(n) * n
        kk = torch.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
        kmax = n / 2
        env = (kk / kmax) ** 2 if band == "high" else torch.ones_like(kk)
        self.register_buffer("env", env.clamp(0, 1))
        self.register_buffer("k2", (kk ** 2).clamp_min(1.0))
        self.conserve = conserve

    def forward(self, w):
        # w: [B, n, n] real vorticity; use w and its streamfunction as channels
        n = self.n
        w_hat = torch.fft.rfft2(w) / (n * n)
        psi_hat = w_hat / self.k2
        psi = torch.fft.irfft2(psi_hat, s=(n, n))
        scale_w = w.detach().std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        scale_p = psi.detach().std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        inp = torch.stack([w / scale_w, psi / scale_p], -1)
        out = self.net(inp)[..., 0] * scale_w
        # emphasise the unresolved band
        o_hat = torch.fft.rfft2(out) * self.env
        out = torch.fft.irfft2(o_hat, s=(n, n))
        if self.conserve:
            # Structure-preserving projection.  In 2-D the missing advection
            # term -u.grad(w) conserves mean vorticity and enstrophy.  A linear
            # projection onto the complement of w only kills the first-order
            # term and leaves +|g|^2/2, which *pumps* enstrophy; the exact
            # rescaling below preserves it to machine precision instead.
            out = out - out.mean(dim=(-2, -1), keepdim=True)
            wn = w + out
            e0 = (w * w).sum(dim=(-2, -1), keepdim=True)
            e1 = (wn * wn).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            out = wn * torch.sqrt(e0 / e1) - w
        return out


class SpectralBackscatter(nn.Module):
    """Non-negative, per-band enstrophy production -- the missing half of an
    SGS closure for a coarse vorticity solve.

    Diagnostic that motivated it: with the skew-adjoint transport closure alone
    the enstrophy came out at 0.0706 against a 0.1265 reference, i.e. *more*
    dissipative than the frozen prior, and a learned eddy viscosity makes that
    worse by construction (nu >= 0 can only remove enstrophy).  A coarse solve
    over-dissipates because the unresolved scales that should return enstrophy
    to the resolved band are simply absent.  Adding a per-band coefficient
    a(k) >= 0 with

        g_hat = a(k) env(k) w_hat

    produces enstrophy at rate 2 a |w_hat|^2 >= 0 by construction, so the
    *sign* of the correction cannot be wrong; only its magnitude is learned.
    The band index is log2 of the wavenumber and the envelope switches the
    component off below kmin_frac * n, keeping it out of the energy-containing
    range where the frozen prior is already correct.
    """

    def __init__(self, n, nband=10, a_max=0.5, kmin_frac=0.15, init_logit=-1.4):
        super().__init__()
        self.n, self.nband = n, nband
        self.a_max = float(a_max)
        dt_ = torch.get_default_dtype()
        kx = torch.tensor(np.fft.fftfreq(n, d=1.0 / n)[:, None].repeat(n // 2 + 1, 1),
                          dtype=dt_)
        ky = torch.tensor(np.fft.rfftfreq(n, d=1.0 / n)[None, :].repeat(n, 0), dtype=dt_)
        kk = torch.sqrt(kx ** 2 + ky ** 2)
        kmax = n / 3.0
        self.register_buffer("mask", ((kx.abs() < kmax) & (ky.abs() < kmax)).to(dt_))
        band = torch.floor(torch.log2(kk.clamp_min(1.0))).long().clamp(0, nband - 1)
        self.register_buffer("band", band)
        self.register_buffer("env", (kk >= kmin_frac * n).to(dt_))
        self.log_a = nn.Parameter(torch.full((nband,), float(init_logit)))

    def forward(self, w):
        n = self.n
        # NOTE (bug fix): rfft2/irfft2 already carry the 1/n^2 normalisation pair,
        # so applying `gain` to the raw rfft2(w) is the correct per-mode scaling.
        # The earlier `/(n*n)` here suppressed the operator by another 1/n^2
        # (measured ||g||/||w|| = 1.5e-7 against a nominal a~4e-3, i.e. 128^4 =
        # 2.7e8 times too weak).  Consequence: the "backscatter" half was
        # numerically dead in exp9/exp10 -- its band gains never moved from
        # initialisation and the trajectories were bit-comparable to the
        # single-component closure.  That is a data-affecting bug, not a
        # modelling choice.
        w_hat = torch.fft.rfft2(w) * self.mask
        a = self.a_max * torch.sigmoid(self.log_a)
        gain = (a[self.band] * self.env) * self.mask
        return torch.fft.irfft2(gain * w_hat, s=(n, n))

    @torch.no_grad()
    def band_gains(self):
        return (self.a_max * torch.sigmoid(self.log_a)).tolist()


class TransportBackscatter(nn.Module):
    """Two-component closure: skew transport + non-negative backscatter.

    Component 1 (``TransportCorrector``) redistributes enstrophy without creating
    it -- measured <w, g> / |w|^2 = -3.0e-11 -- and represents the missing
    advection.  Component 2 (``SpectralBackscatter``) restores enstrophy that a
    coarse solve over-dissipates.  Either one alone was measured to lose:
    transport alone cannot replenish (0.0706 vs 0.1265), and a free-form
    corrector with an invariant projection either pumps (+|g|^2/2) or over-
    smooths.
    """

    def __init__(self, n, width=24, depth=3, out_scale=0.05, nband=10, a_max=0.5,
                 kmin_frac=0.15, init_logit=-1.4):
        super().__init__()
        self.transport = TransportCorrector(n, width=width, depth=depth,
                                            out_scale=out_scale)
        self.scatter = SpectralBackscatter(n, nband=nband, a_max=a_max,
                                           kmin_frac=kmin_frac, init_logit=init_logit)

    def forward(self, w):
        return self.transport(w) + self.scatter(w)


def enstrophy_loss(pred, tgt):
    """Relative enstrophy mismatch, to be passed as TrainConfig.aux_loss.

    State rel-L2 on a turbulent field rewards over-smoothing (that is how exp7
    lost its fine structure and how exp9 lost its enstrophy), so the invariant
    that actually controls the long-time statistics is matched directly.
    """
    z = pred.pow(2).mean(dim=(-2, -1))
    zt = tgt.pow(2).mean(dim=(-2, -1))
    return (((z - zt) / zt.mean().clamp_min(1e-12)) ** 2).mean()


class TwoPart(nn.Module):
    """Additive composition of two closures.

    ``TransportBackscatter`` bundles a learned transport term with the
    backscatter.  The transport half is a streamfunction net with a
    per-sample standard-deviation normalisation; on exp9's spectral solver
    that combination went non-finite during training even at a = 0.006
    (measured: rel_l2_ours = nan with the quick config).  The frozen solver's
    existing closure is already a SpectralCorrector, so the correct ablation
    is "v1 closure + backscatter", not "new transport + backscatter".
    """

    def __init__(self, first, second):
        super().__init__()
        self.first = first
        self.second = second

    def forward(self, w):
        return self.first(w) + self.second(w)

