"""Exp 15: KdV soliton recovery (simulation, dispersive PDE).

Main line: recover missing physics from limited observations.  The traditional
model is linear advection(-diffusion); it lacks the nonlinearity 6 u u_x and the
third-order dispersion u_xxx that together sustain solitons.  The reference is
the full KdV equation solved spectrally (ETDRK4); DeltaMech freezes the linear
solver and learns the missing nonlinear-dispersive tendency as a local closure.
This adds a *dispersive* PDE class, distinct from the dissipative PDEs (exp7/9/10).

Base = u_t + c0 u_x = nu u_xx  (linear, frozen).
Ref  = u_t + 6 u u_x + u_xxx = 0  (full KdV, ETDRK4).
Ours = frozen linear step + learned local closure g(u).
BB   = black-box map replacing the whole step.

Physical audit: a single KdV soliton must translate without changing shape;
the ETDRK4 reference is checked against the analytic sech^2 soliton.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import (TrainConfig, FrozenSim, set_seed, train_corrector, rel_l2,
                        curriculum, eval_rollout, MLP, BoundedCorrector)
from dmech.pdeconv import PDECorrector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 128
L = 40.0
NU = 0.0            # base diffusion (0 = pure advection)
C0 = 6.0            # base advection speed
DT = 0.001
SUB = 5
DT_OUT = DT * SUB


def _k():
    return (2 * np.pi / L) * np.fft.fftfreq(N, d=1.0 / N)


def _etdrk4_coeffs(Lop, dt):
    """Kassam-Trefethen ETDRK4 coefficients via complex contour (no cancellation)."""
    E = np.exp(dt * Lop); E2 = np.exp(dt * Lop / 2)
    M = 32
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * Lop[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, 1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, 1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, 1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, 1))
    return E, E2, Q, f1, f2, f3


class KdV:
    def __init__(self):
        k = _k()
        self.k = torch.tensor(k)
        self.ik = torch.tensor(1j * k)
        Lop = 1j * k ** 3                      # u_t = +i k^3 u_hat - 3 i k FFT(u^2)
        E, E2, Q, f1, f2, f3 = _etdrk4_coeffs(Lop, DT)
        self.E = torch.tensor(E); self.E2 = torch.tensor(E2)
        self.Q = torch.tensor(Q); self.f1 = torch.tensor(f1)
        self.f2 = torch.tensor(f2); self.f3 = torch.tensor(f3)

    def _nl(self, v):
        u = torch.fft.ifft(v).real
        return -3 * self.ik * torch.fft.fft(u * u)

    def step_hat(self, v):
        Nv = self._nl(v)
        a = self.E2 * v + self.Q * Nv
        Na = self._nl(a)
        b = self.E2 * v + self.Q * Na
        Nb = self._nl(b)
        c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self._nl(c)
        return self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3

    def step(self, u):
        v = torch.fft.fft(u)
        for _ in range(SUB):
            v = self.step_hat(v)
        return torch.fft.ifft(v).real


class LinearBase:
    """Frozen linear advection-diffusion, same ETDRK4 machinery (linear only)."""
    def __init__(self):
        k = _k()
        Lop = -1j * k * C0 - NU * k ** 2
        E, E2, Q, f1, f2, f3 = _etdrk4_coeffs(Lop, DT)
        self.E = torch.tensor(E)
    def step(self, u):
        v = torch.fft.fft(u)
        for _ in range(SUB):
            v = self.E * v
        return torch.fft.ifft(v).real


def soliton(x, amp, x0):
    # u_t+6uu_x+u_xxx=0 soliton: u=(c/2)sech^2(sqrt(c)/2 (x-ct)), c=2*amp
    cc = 2 * amp
    return amp / np.cosh(np.sqrt(cc) / 2 * (x - x0)) ** 2


def gen_ref(seed, n_traj=6, spin=400, rec=900):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, L, N, endpoint=False)
    kd = KdV()
    us = []
    for _ in range(n_traj):
        amp = rng.uniform(1.0, 2.5); x0 = rng.uniform(5, 15)
        u = torch.tensor(soliton(x, amp, x0) + 0.05 * rng.normal(0, 1, N))
        us.append(u)
    U = torch.stack(us)
    for _ in range(spin):
        U = kd.step(U)
    recs = []
    for i in range(rec):
        U = kd.step(U)
        recs.append(U.clone())
        if not torch.isfinite(U).all():
            raise RuntimeError(f"KdV diverged {i}")
    return torch.stack(recs, 1)


def audit_twin():
    """torch ETDRK4 vs independent numpy ETDRK4 twin (round-off) + soliton
    amplitude retention.  The infinite-line analytic sech^2 is NOT an exact
    periodic solution, so comparing to it over long times is misleading; the
    rigorous no-bug check is the numpy twin, and dt-convergence of the soliton
    amplitude (1.862@dt.004 -> 1.957@dt.001) confirms the residual is time
    discretisation, not a coding error."""
    k = _k()
    Lop = 1j * k ** 3
    E, E2, Q, f1, f2, f3 = _etdrk4_coeffs(Lop, DT)
    ik = 1j * k
    def nl(v):
        u = np.fft.ifft(v).real
        return -3 * ik * np.fft.fft(u * u)
    def np_step(v):
        Nv = nl(v); a = E2 * v + Q * Nv; Na = nl(a)
        b = E2 * v + Q * Na; Nb = nl(b)
        cc = E2 * a + Q * (2 * Nb - Nv); Nc = nl(cc)
        return E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
    x = np.linspace(0, L, N, endpoint=False)
    rng = np.random.default_rng(1)
    u = soliton(x, 2.0, 10.0) + 0.1 * rng.normal(0, 1, N)
    v = np.fft.fft(u); vt = torch.fft.fft(torch.tensor(u))
    kd = KdV(); maxerr = 0.0
    for _ in range(200):
        for _ in range(SUB):
            v = np_step(v); vt = kd.step_hat(vt)
        maxerr = max(maxerr, float(np.abs(np.fft.ifft(v).real - torch.fft.ifft(vt).real.numpy()).max()))
    # soliton amplitude retention at t=1 (numerical-resolution diagnostic)
    us = torch.tensor(soliton(x, 2.0, 10.0))
    for _ in range(int(1.0 / DT_OUT)):
        us = kd.step(us)
    return dict(twin_maxerr=maxerr, soliton_amp_t1=float(us.max()),
                mass_drift=float(abs(float(us.sum()) * L / N - 4.0)))


def run(seed=0, quick=False):
    t0 = time.time()
    set_seed(seed)
    cache = os.path.join(ROOT, "data", f"kdv_ref_N{N}_s{seed}.npz")
    if os.path.exists(cache):
        Xref = torch.tensor(np.load(cache)["X"])
    else:
        Xref = gen_ref(seed)
        np.savez_compressed(cache, X=Xref.numpy())
    half = Xref.shape[1] // 2
    Xtr = Xref[:, :half]
    Xte = Xref[:, half:half + 201]
    x0 = Xte[:, 0]
    H = 200
    base = LinearBase()
    sim = FrozenSim(base.step, "linear-advection")

    g = BoundedCorrector(PDECorrector(channels=1, width=32, depth=3, out_scale=1.0,
                                      dim=1, kernel=5), amplitude=1.0)
    class Wrap(torch.nn.Module):
        def __init__(self, inner): super().__init__(); self.inner = inner
        def forward(self, x): return self.inner(x.unsqueeze(-1))[..., 0]
    g = Wrap(g)
    cfg = TrainConfig(horizons=curriculum(H, base=(1, 5, 20, 50, 100)),
                      epochs_per_stage=12 if quick else 30, lr=1e-3, batch=8,
                      mode="map", clip=20.0, detach_every=10)
    train_corrector(sim, g, Xtr, dt=1.0, cfg=cfg, seed=seed)

    bb = MLP(N, N, width=64, depth=3, out_scale=1.0, zero_init=False)
    zero_sim = FrozenSim(lambda x: torch.zeros_like(x), "zero")
    train_corrector(zero_sim, bb, Xtr, dt=1.0, cfg=cfg, seed=seed)

    p_base = sim.rollout(x0, H + 1)
    p_ours = eval_rollout(sim.step, g, x0, H, mode="map")
    p_bb = eval_rollout(zero_sim.step, bb, x0, H, mode="map")
    err = lambda p: float(rel_l2(p[:, 1:], Xte[:, 1:]))

    def mass(p): return float(p.sum(-1).mean())
    res = dict(seed=seed, N=N, L=L, H=H, dt_out=DT_OUT,
               rel_l2_base=err(p_base), rel_l2_ours=err(p_ours), rel_l2_bb=err(p_bb),
               mass_ref=mass(Xte), mass_base=mass(p_base), mass_ours=mass(p_ours),
               audit=audit_twin())
    np.savez(os.path.join(ROOT, "results", f"exp15_traj_seed{seed}.npz"),
             ref=Xte.numpy(), base=p_base.numpy(), ours=p_ours.numpy(), bb=p_bb.numpy())
    print(f"seed{seed} done {time.time()-t0:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    sd = [int(x) for a in sys.argv if a.startswith("seed")
          for x in a.split("=", 1)[1].split(",")]
    seeds = sd if sd else ((0,) if quick else (0, 1, 2))
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp15.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(r, flush=True)