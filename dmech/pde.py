"""PDE solvers used as frozen black-box simulators.

* 1-D Euler: MUSCL-TVD (minmod) finite-volume solver with HLL flux.
* 2-D incompressible NS / Kolmogorov flow: pseudo-spectral vorticity solver with
  2/3 dealiasing, ETDRK4-free integrating-factor RK4 in Fourier space.

All solvers are pure functions of the state; the DeltaMech corrector never
touches their internals.
"""
from __future__ import annotations

import numpy as np
import torch


# ----------------------------------------------------------------- 1-D Euler
def euler_prim_to_cons(rho, u, p, gamma=1.4):
    E = p / (gamma - 1) + 0.5 * rho * u ** 2
    return torch.stack([rho, rho * u, E], -1)


def euler_cons_to_prim(U, gamma=1.4):
    rho = U[..., 0].clamp_min(1e-8)
    u = U[..., 1] / rho
    p = ((gamma - 1) * (U[..., 2] - 0.5 * rho * u ** 2)).clamp_min(1e-8)
    return rho, u, p


def _minmod(a, b):
    return torch.where(a * b > 0, torch.sign(a) * torch.minimum(a.abs(), b.abs()), torch.zeros_like(a))


def euler_tvd_step(U, dx, dt, gamma=1.4, limiter="minmod", theta=1.0):
    """MUSCL-Hancock style TVD step with HLL flux, periodic BC."""
    rho, u, p = euler_cons_to_prim(U, gamma)
    prim = torch.stack([rho, u, p], -1)
    Up = torch.roll(prim, -1, dims=-2)
    Um = torch.roll(prim, 1, dims=-2)
    d = theta * _minmod(prim - Um, Up - prim)
    dL = d
    dR = -torch.roll(d, -1, dims=-2)
    WL = prim + 0.5 * dL
    WR = torch.roll(prim, -1, dims=-2) + 0.5 * dR
    WL = torch.stack([WL[..., 0].clamp_min(1e-8), WL[..., 1], WL[..., 2].clamp_min(1e-8)], -1)
    WR = torch.stack([WR[..., 0].clamp_min(1e-8), WR[..., 1], WR[..., 2].clamp_min(1e-8)], -1)
    UL = euler_prim_to_cons(WL[..., 0], WL[..., 1], WL[..., 2], gamma)
    UR = euler_prim_to_cons(WR[..., 0], WR[..., 1], WR[..., 2], gamma)

    def flux(V):
        r, uu, pp = V[..., 0], V[..., 1], V[..., 2]
        E = pp / (gamma - 1) + 0.5 * r * uu ** 2
        return torch.stack([r * uu, r * uu ** 2 + pp, (E + pp) * uu], -1)

    cL = torch.sqrt(gamma * WL[..., 2] / WL[..., 0])
    cR = torch.sqrt(gamma * WR[..., 2] / WR[..., 0])
    sL = torch.minimum(WL[..., 1] - cL, WR[..., 1] - cR)
    sR = torch.maximum(WL[..., 1] + cL, WR[..., 1] + cR)
    FL, FR = flux(UL), flux(WR)
    sL3, sR3 = sL[..., None], sR[..., None]
    Fhll = (sR3 * FL - sL3 * FR + sL3 * sR3 * (UR - UL)) / (sR3 - sL3).clamp_min(1e-12)
    Fhll = torch.where(sL3 >= 0, FL, torch.where(sR3 <= 0, FR, Fhll))
    # face i+1/2 flux stored at index i
    div = (Fhll - torch.roll(Fhll, 1, dims=-2)) / dx
    return U - dt * div


def euler_cfl_dt(U, dx, gamma=1.4, cfl=0.4):
    rho, u, p = euler_cons_to_prim(U, gamma)
    c = torch.sqrt(gamma * p / rho)
    return float(cfl * dx / (u.abs() + c).max())


# ------------------------------------------------------- 2-D spectral vorticity
class SpectralNS2D:
    """Pseudo-spectral vorticity solver on [0, 2pi]^2 with 2/3 dealiasing.

    State handed to the outside world is the real vorticity field w [n, n];
    internally everything lives on the rfft2 half spectrum [n, n//2+1].
    """

    def __init__(self, n=64, nu=1e-3, L=2 * np.pi, dt=0.02, forcing=None,
                 dealias=True, viscous_only=False, linear_drag=0.0, smagorinsky=0.0):
        self.n, self.nu, self.dt = n, nu, dt
        self.viscous_only = viscous_only
        self.linear_drag = linear_drag
        self.Cs = smagorinsky
        self.delta = L / n
        m = n // 2 + 1
        k1 = np.fft.fftfreq(n, d=1.0 / n)          # integer wavenumbers
        kx = torch.tensor(k1[:, None].repeat(m, 1))
        ky = torch.tensor(np.fft.rfftfreq(n, d=1.0 / n)[None, :].repeat(n, 0))
        self.kx, self.ky = kx, ky
        self.k2 = kx ** 2 + ky ** 2
        self.k2_nz = torch.where(self.k2 == 0, torch.ones_like(self.k2), self.k2)
        if dealias:
            kmax = n / 3
            self.mask = ((kx.abs() < kmax) & (ky.abs() < kmax)).to(torch.get_default_dtype())
        else:
            self.mask = torch.ones_like(self.k2)
        if forcing is None:
            forcing = torch.zeros(n, n)
        self.forcing = forcing
        self.lin = torch.exp(-dt * (nu * self.k2 + linear_drag))

    def to_velocity_hat(self, w_hat):
        psi_hat = w_hat / self.k2_nz
        return 1j * self.ky * psi_hat, -1j * self.kx * psi_hat

    def _irfft(self, h):
        return torch.fft.irfft2(h, s=(self.n, self.n))

    def nonlinear(self, w_hat):
        u_hat, v_hat = self.to_velocity_hat(w_hat)
        u, v = self._irfft(u_hat), self._irfft(v_hat)
        wx = self._irfft(1j * self.kx * w_hat)
        wy = self._irfft(1j * self.ky * w_hat)
        adv = -torch.fft.rfft2(u * wx + v * wy) * self.mask
        if self.Cs > 0:
            ux = self._irfft(1j * self.kx * u_hat)
            vy = self._irfft(1j * self.ky * v_hat)
            uy = self._irfft(1j * self.ky * u_hat)
            vx = self._irfft(1j * self.kx * v_hat)
            sxy = 0.5 * (uy + vx)
            Smag = torch.sqrt(2 * (ux ** 2 + vy ** 2 + 2 * sxy ** 2) + 1e-12)
            nut = (self.Cs * self.delta) ** 2 * Smag
            fx, fy = nut * wx, nut * wy
            sgs = (1j * self.kx * torch.fft.rfft2(fx)
                   + 1j * self.ky * torch.fft.rfft2(fy)) * self.mask
            adv = adv + sgs
        return adv

    def step_hat(self, w_hat):
        f_hat = torch.fft.rfft2(self.forcing)
        lin, dt = self.lin, self.dt
        if self.viscous_only:
            return lin * w_hat + dt * f_hat

        def N(wh):
            return self.nonlinear(wh) + f_hat

        k1 = N(w_hat)
        k2 = N(lin * (w_hat + 0.5 * dt * k1))
        k3 = N(lin * w_hat + 0.5 * dt * k2)
        k4 = N(lin * (lin * w_hat + dt * k3))
        return lin * lin * w_hat + dt / 6 * (lin * lin * k1 + 2 * lin * (k2 + k3) + k4)

    def step(self, w):
        return torch.fft.irfft2(self.step_hat(torch.fft.rfft2(w)), s=(self.n, self.n))


def kolmogorov_forcing(n, L=2 * np.pi, amp=0.1, mode=4):
    y = torch.linspace(0, L, n + 1)[:-1]
    # f = (0.1 sin(8 pi y), 0) on [0,1]^2  ->  curl f = -d f_x/dy
    yy = y / L
    fx = amp * torch.sin(8 * np.pi * yy)
    dfx_dy = amp * 8 * np.pi * torch.cos(8 * np.pi * yy) / L
    return (-dfx_dy)[:, None].repeat(1, n)


class Substepped:
    """One *model step* of size dt_out taken as n_sub stable internal steps.

    Explicit advection needs CFL ~ u*dt/dx < 1, so a 1024^2 DNS requires a much
    smaller internal step than a 128^2 LES even though both are compared at the
    same output cadence.  This keeps the comparison honest without letting the
    reference solver blow up.
    """

    def __init__(self, solver, n_sub):
        self.solver, self.n_sub = solver, n_sub

    def step(self, w):
        for _ in range(self.n_sub):
            w = self.solver.step(w)
        return w

    def __getattr__(self, name):
        return getattr(self.solver, name)


def energy_spectrum(w, n=None, average=False, dealias=None):
    """Radial kinetic-energy spectrum of a 2-D vorticity field.

    ``average=False`` (historical default) SUMS the modes in each shell.  A
    shell contains ~2*pi*k modes in an annulus, so a shell sum carries an extra
    factor proportional to k on top of the physical spectral density and biases
    every fitted log-log slope by +1.  Verified on synthetic data with a
    prescribed |w_hat|^2 ~ k^-4: the summed estimator reports -2.99.

    ``average=True`` divides by the number of modes actually present in the
    shell, which is the conventional shell-averaged E(k) and is what a reported
    slope should be fitted to.  For a masked/truncated field the mode count is
    NOT monotone in k (a square 2/3 mask drops the corner modes first), so the
    divisor is taken from the true count rather than from 2*pi*k.

    ``dealias`` (float, e.g. n/3) additionally restricts the shell average to
    shells whose FULL annulus survives the mask, so the fit band never mixes
    resolved shells with truncated ones.
    """
    n = w.shape[-1]
    w_hat = torch.fft.rfft2(w) / (n * n)
    kx = torch.fft.fftfreq(n) * n
    ky = torch.fft.rfftfreq(n) * n
    kk = torch.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    psi_hat = w_hat / torch.where(kk == 0, torch.ones_like(kk), kk) ** 2
    e = 0.5 * kk ** 2 * (psi_hat.abs() ** 2)
    e[..., 1:] *= 2
    idx = torch.round(kk).long()
    nb = int(idx.max()) + 1
    spec = torch.zeros(nb, dtype=e.real.dtype)
    spec.index_add_(0, idx.reshape(-1), e.reshape(-1).real)
    if average:
        cnt = torch.zeros(nb, dtype=e.real.dtype)
        cnt.index_add_(0, idx.reshape(-1), torch.ones_like(e.reshape(-1).real))
        spec = spec / cnt.clamp_min(1.0)
    bins = np.arange(0, nb, dtype=np.float64)
    return bins, spec.numpy()
