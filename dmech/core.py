"""DeltaMech: mechanism completion around a frozen black-box simulator.

Contract
--------
1. The incomplete model is accessed only through ``FrozenSim.step(x) -> x_next``.
   Its parameters are frozen and its implementation is never modified.
2. The correction g(x) is an additive increment applied outside the simulator:
       flow mode: x_{k+1} = S(x_k) + dt * g(x_k)
       map  mode: x_{k+1} = S(x_k) + g(x_k)
3. Training is rollout-consistent (multi-step loss) with a horizon curriculum.
4. ``grad_through=False`` treats S as a non-differentiable oracle: gradients flow
   only through g. S stays frozen in both settings.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, nin, nout, width=64, depth=2, out_scale=1.0,
                 act="silu", zero_init=True, in_scale=None):
        super().__init__()
        act_fn = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}[act]
        layers, d = [], nin
        for _ in range(depth):
            layers += [nn.Linear(d, width), act_fn()]
            d = width
        layers.append(nn.Linear(d, nout))
        self.net = nn.Sequential(*layers)
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale)))
        if zero_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        if in_scale is None:
            self.in_scale = None
        else:
            self.register_buffer("in_scale", torch.as_tensor(in_scale, dtype=torch.get_default_dtype()))

    def forward(self, x):
        if self.in_scale is not None:
            x = x / self.in_scale
        return self.out_scale * self.net(x)


class BoundedCorrector(nn.Module):
    """Per-channel amplitude cap on the learned mechanism: g = A * tanh(f(x)).

    For stiff systems an unbounded increment can flip the qualitative regime
    (e.g. trigger or suppress a spike).  Capping the increment at a physically
    scaled amplitude keeps the correction a perturbation of the frozen model
    rather than a replacement of it.
    """

    def __init__(self, inner, amplitude):
        super().__init__()
        self.inner = inner
        self.register_buffer("amp", torch.as_tensor(amplitude, dtype=torch.get_default_dtype()))

    def forward(self, x):
        return self.amp * torch.tanh(self.inner(x))


class TrustRegionGate(nn.Module):
    """Wraps a corrector with a smooth data-support gate.

    The learned mechanism is trusted only inside the region of state space that
    the reference data actually visited; outside it the correction decays
    smoothly to zero and the frozen physics takes over.  This keeps long
    rollouts from being driven by unconstrained extrapolation.
    """

    def __init__(self, inner, Xdata, margin=0.25, sharpness=4.0):
        super().__init__()
        self.inner = inner
        flat = Xdata.reshape(-1, Xdata.shape[-1])
        lo, hi = flat.min(0).values, flat.max(0).values
        span = (hi - lo).clamp_min(1e-6)
        self.register_buffer("lo", lo - margin * span)
        self.register_buffer("hi", hi + margin * span)
        self.register_buffer("span", span)
        self.sharpness = sharpness

    def forward(self, x):
        d = torch.maximum(self.lo - x, x - self.hi) / self.span
        d = d.clamp_min(0.0)
        gate = torch.exp(-self.sharpness * (d ** 2).sum(-1, keepdim=True))
        return gate * self.inner(x)


class PositiveProjector(nn.Module):
    """Feasible-set projection for states that must stay positive.

    Population densities and concentrations live in the positive orthant.  A
    learned increment that would push a component below `floor` is projected
    back onto the boundary of the feasible set instead of being applied, which
    removes the spurious extinctions a raw additive corrector can create.
    """

    def __init__(self, inner, floor=1e-4):
        super().__init__()
        self.inner = inner
        self.floor = floor

    def forward(self, x):
        d = self.inner(x)
        return torch.maximum(d, self.floor - x)


class PostStep(nn.Module):
    """Hands the corrector the state it is actually applied to.

    The contract is x_next = S(x) + g(x), so a corrector called with x sees the
    *pre*-step state while its increment lands on S(x).  For a flux limiter that
    is wrong: the monotonicity bounds and the admissibility test must be taken
    on S(x).  This wrapper evaluates the frozen oracle one extra time (no grad,
    no parameter access, implementation untouched) and passes S(x) inward.
    """

    def __init__(self, inner, sim_step):
        super().__init__()
        self.inner = inner
        self._sim_step = sim_step

    def forward(self, x):
        with torch.no_grad():
            xb = self._sim_step(x)
        return self.inner(xb)


class FrozenSim:
    """Black-box wrapper exposing only step / rollout."""

    def __init__(self, step_fn, name="frozen"):
        self._step_fn = step_fn
        self.name = name

    def step(self, x):
        return self._step_fn(x)

    @torch.no_grad()
    def rollout(self, x0, n):
        xs = [x0]
        for _ in range(n - 1):
            xs.append(self.step(xs[-1]))
        return torch.stack(xs, 1)


def rollout_corrected(sim_step, corrector, x0, nsteps, dt=1.0, mode="flow", grad_through=False,
                      detach_every=0, noise=0.0, checkpoint_corrector=False):
    """Integrate S + g.  ``detach_every`` truncates backpropagation through time
    (pushforward-style training) which is essential for stiff systems where the
    full-horizon gradient explodes; ``noise`` injects state perturbations during
    training so the correction learns to damp its own error accumulation."""
    xs, x = [x0], x0
    for i in range(nsteps):
        if grad_through:
            xb = sim_step(x)
        else:
            with torch.no_grad():
                xb = sim_step(x)
        if checkpoint_corrector and torch.is_grad_enabled():
            inc = checkpoint(corrector, x, use_reentrant=False)
        else:
            inc = corrector(x)
        x = xb + (inc * dt if mode == "flow" else inc)
        if noise > 0:
            x = x + noise * torch.randn_like(x) * x.detach().abs().clamp_min(1e-3)
        if detach_every and (i + 1) % detach_every == 0 and i + 1 < nsteps:
            x = x.detach()
        xs.append(x)
    return torch.stack(xs, 1)


def _flat(x):
    return x if x.dim() <= 3 else x.reshape(x.shape[0], x.shape[1], -1)


def rel_l2(pred, ref):
    pred, ref = _flat(pred), _flat(ref)
    err = (pred - ref).pow(2).sum(-1)
    tgt = ref.pow(2).sum(-1)
    return (err.mean() / tgt.mean().clamp_min(1e-12)).sqrt()


def curriculum(H, base=(1, 5, 10, 20, 40, 80)):
    """Horizon curriculum that always reaches the evaluation horizon H.

    Training only on short windows leaves the correction unconstrained on the
    state distribution reached at step H, which is the main cause of long-rollout
    blow-up; the curriculum therefore terminates at H itself.
    """
    hs = [h for h in base if h < H]
    mid = H // 2
    if mid > (hs[-1] if hs else 0) and mid < H:
        hs.append(mid)
    hs.append(H)
    return tuple(hs)


@dataclass
class TrainConfig:
    horizons: tuple = (1, 5, 10, 20, 40, 80)
    epochs_per_stage: int = 60
    lr: float = 3e-3
    batch: int = 64
    mode: str = "flow"
    grad_through: bool = False
    weight_decay: float = 0.0
    log_every: int = 0
    aux_weight: float = 0.0
    aux_loss: object = None
    clip: float = 1e3
    detach_every: int = 0
    noise: float = 0.0
    l2_correction: float = 0.0
    checkpoint_corrector: bool = False


def _windows(Xref, horizon, batch):
    N, T = Xref.shape[0], Xref.shape[1]
    h = min(horizon, T - 1)
    idx = torch.randint(0, N, (min(batch, N * 8),))
    t0 = torch.randint(0, max(T - h, 1), (idx.shape[0],))
    x0 = Xref[idx, t0]
    tgt = torch.stack([Xref[idx, t0 + j] for j in range(1, h + 1)], 1)
    return x0, tgt


def train_corrector(sim, corrector, Xref, dt=1.0, cfg=None, seed=0):
    cfg = cfg or TrainConfig()
    set_seed(seed)
    opt = torch.optim.Adam(corrector.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = max(1, len(cfg.horizons) * cfg.epochs_per_stage)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    hist = []
    best, best_loss = None, float("inf")
    snapshots = []
    skipped = 0
    for horizon in cfg.horizons:
        # Best-epoch selection is PER STAGE, and the final model is chosen by
        # comparing stage snapshots on the EVALUATION-horizon objective.  A
        # global best across the curriculum is horizon-mismatched: the 1-step
        # loss is inherently far below the 400-step loss, so the snapshot always
        # came from the first stage and long-horizon training was discarded
        # (exp10 0.1382->0.2202, exp8 0.0544->0.1400, exp9 aux-insensitive).
        # Always taking the last stage is also wrong: on exp4 an earlier stage
        # generalized better at H=200 (0.005 vs 0.12).  Selecting snapshots by
        # final-horizon training loss is the consistent criterion.
        best, best_loss = None, float("inf")
        for ep in range(cfg.epochs_per_stage):
            x0, tgt = _windows(Xref, horizon, cfg.batch)
            pred = rollout_corrected(sim.step, corrector, x0, tgt.shape[1], dt, cfg.mode,
                                     cfg.grad_through, cfg.detach_every, cfg.noise,
                                     cfg.checkpoint_corrector)
            loss = rel_l2(pred[:, 1:], tgt)
            if cfg.l2_correction > 0:
                loss = loss + cfg.l2_correction * corrector(x0).pow(2).mean()
            if cfg.aux_loss is not None and cfg.aux_weight > 0:
                loss = loss + cfg.aux_weight * cfg.aux_loss(pred[:, 1:], tgt)
            opt.zero_grad()
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(corrector.parameters(), cfg.clip)
            if any(not torch.isfinite(p).all() for p in corrector.parameters()):
                skipped += 1
                continue
            opt.step()
            sched.step()
            if float(loss) < best_loss:
                best_loss = float(loss)
                best = [p.detach().clone() for p in corrector.parameters()]
            hist.append((int(horizon), float(loss.detach())))
            if cfg.log_every and ep % cfg.log_every == 0:
                print(f"  h={horizon:4d} ep={ep:3d} loss={float(loss):.5f}", flush=True)
        if best is not None:
            snapshots.append((int(horizon), best))
    if skipped:
        print(f"  [rollout] skipped {skipped} non-finite steps", flush=True)
    _select_snapshot(corrector, snapshots, Xref, cfg,
                     lambda xv, hh: rollout_corrected(sim.step, corrector, xv, hh, dt,
                                                      cfg.mode, False, 0, 0.0), dt)
    return hist


def train_defect_regression(sim, corrector, Xref, dt=1.0, epochs=3000, lr=2e-3,
                            batch=1024, seed=0, mode="flow"):
    """Teacher-forced identification of the one-step model defect.

    Target: D_k = x_{k+1}^ref - S(x_k^ref)  (divided by dt in flow mode).
    This is the well-posed objective when the missing term is a *local*
    truncation/closure error; targets are normalised per channel so that small
    but dynamically important components are not drowned out.
    """
    set_seed(seed)
    with torch.no_grad():
        base = sim.step(Xref[:, :-1])
        D = (Xref[:, 1:] - base) / (dt if mode == "flow" else 1.0)
    S = Xref[:, :-1].reshape(-1, *Xref.shape[2:])
    D = D.reshape(-1, *Xref.shape[2:])
    # a few coarse states produced by restricting a random Riemann problem are
    # themselves non-physical (p<0), and their defect target is NaN/inf.  A
    # single such sample poisons the whole parameter set within a few steps.
    ok = (torch.isfinite(D).flatten(1).all(1)
          & torch.isfinite(S).flatten(1).all(1))
    S, D = S[ok], D[ok]
    scale = D.reshape(-1, D.shape[-1]).std(0).clamp_min(1e-8)
    opt = torch.optim.Adam(corrector.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist, skipped = [], 0
    best, best_loss = None, float("inf")
    for ep in range(epochs):
        idx = torch.randint(0, len(D), (min(batch, len(D)),))
        pred = corrector(S[idx])
        loss = ((pred - D[idx]) ** 2 / scale ** 2).mean()
        if not torch.isfinite(loss):
            skipped += 1
            opt.zero_grad(); continue
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(corrector.parameters(), 20.0)
        if any(not torch.isfinite(p).all() for p in corrector.parameters()):
            skipped += 1
            continue
        opt.step(); sch.step()
        if float(loss.detach()) < best_loss:
            best_loss = float(loss.detach())
            best = [p.detach().clone() for p in corrector.parameters()]
        if ep % max(1, epochs // 5) == 0:
            hist.append((ep, float(loss.detach())))
    if skipped:
        print(f"  [defect-reg] skipped {skipped}/{epochs} non-finite steps", flush=True)
    if best is not None:
        with torch.no_grad():
            for p, b in zip(corrector.parameters(), best):
                p.copy_(b)
    return hist


@torch.no_grad()
def eval_rollout(sim_step, corrector, x0, nsteps, dt=1.0, mode="flow"):
    return rollout_corrected(sim_step, corrector, x0, nsteps, dt, mode, False)


@torch.no_grad()
def eval_base(sim, x0, nsteps):
    return sim.rollout(x0, nsteps + 1)


# --------------------------------------------------------------------------
# matched purely data-driven baseline: RK6-style residual network
# --------------------------------------------------------------------------
class NeuralRK6(nn.Module):
    """Six-stage learnable Runge-Kutta-like propagator with matched capacity.

    ``amp`` (optional, per channel) caps each stage increment at a physically
    scaled amplitude.  Without it a long free-running rollout of the learned
    propagator can enter a positive-feedback regime and diverge (exp5 reached
    1.9e57); with it the baseline stays a fair, stable comparison instead of a
    straw man.
    """

    def __init__(self, dim, width=64, dt=1.0, in_scale=None, amp=None):
        super().__init__()
        self.dt = dt
        mk = lambda: MLP(dim, dim, width=width, depth=2, zero_init=False, in_scale=in_scale)
        self.fs = nn.ModuleList([mk() if amp is None
                                 else BoundedCorrector(mk(), amp) for _ in range(6)])
        a = torch.tensor([0.0, 0.25, 0.25, 0.5, 0.5, 0.75])
        self.register_buffer("a", a)
        self.b = nn.Parameter(torch.ones(6) / 6)

    def step(self, x):
        ks = []
        for i, f in enumerate(self.fs):
            xi = x + self.dt * self.a[i] * (ks[-1] if ks else torch.zeros_like(x))
            ks.append(f(xi))
        k = torch.stack(ks, 0)
        return x + self.dt * (self.b[:, None, None] * k).sum(0)

    def rollout(self, x0, n, detach_every=0):
        xs, x = [x0], x0
        for i in range(n):
            x = self.step(x)
            if detach_every and (i + 1) % detach_every == 0 and i + 1 < n:
                x = x.detach()
            xs.append(x)
        return torch.stack(xs, 1)


@torch.no_grad()
def bb_rollout(model, x0, n):
    """Evaluation-time rollout of a black-box model (no graph retained)."""
    return model.rollout(x0, n)


def _select_snapshot(model, snapshots, Xref, cfg, rollout_fn, dt):
    """Choose a curriculum snapshot by the EVALUATION-horizon objective.

    Shared by ``train_corrector`` and ``train_blackbox``.  Both must use the
    same rule, otherwise a "ours vs baseline" column compares two different
    model-selection policies rather than two methods: ``train_blackbox``
    originally rolled back to a single global minimum across the whole
    curriculum, and because the 1-step loss is inherently far below the
    200-step loss that minimum always came from stage 1.  Measured on exp1
    with an identical initialisation, that cost the baseline a factor 3.9 in
    final 200-step rel-L2.  Selection has to be protocol, not method.
    """
    if not snapshots:
        return
    H = int(cfg.horizons[-1])
    gsel = torch.Generator(device=Xref.device).manual_seed(12345)
    N, T = Xref.shape[0], Xref.shape[1]
    hh = min(H, T - 1)
    idx = torch.randint(0, N, (min(8, N),), generator=gsel)
    t0 = torch.randint(0, max(T - hh, 1), (len(idx),), generator=gsel)
    xv = Xref[idx, t0]
    tv = torch.stack([Xref[i, t:t + hh + 1] for i, t in zip(idx, t0)])
    scores = []
    for hz, snap in snapshots:
        with torch.no_grad():
            for p, b in zip(model.parameters(), snap):
                p.copy_(b)
            pv = rollout_fn(xv, hh)
            s = float(rel_l2(pv[:, 1:], tv[:, 1:]))
        scores.append(s if torch.isfinite(torch.tensor(s)) else float("inf"))
    k = int(np.argmin(scores))
    print(f"  [select] stage horizons {[h for h,_ in snapshots]} "
          f"final-horizon losses {[round(s,4) for s in scores]} -> {snapshots[k][0]}",
          flush=True)
    with torch.no_grad():
        for p, b in zip(model.parameters(), snapshots[k][1]):
            p.copy_(b)


def train_blackbox(model, Xref, dt=1.0, cfg=None, seed=0):
    cfg = cfg or TrainConfig()
    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = max(1, len(cfg.horizons) * cfg.epochs_per_stage)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    hist, skipped = [], 0
    snapshots = []
    for horizon in cfg.horizons:
        # PER-STAGE best snapshot, then final-horizon selection -- the same
        # protocol as train_corrector.  See _select_snapshot.
        best, best_loss = None, float("inf")
        for ep in range(cfg.epochs_per_stage):
            x0, tgt = _windows(Xref, horizon, cfg.batch)
            pred = model.rollout(x0, tgt.shape[1], cfg.detach_every)
            loss = rel_l2(pred[:, 1:], tgt)
            opt.zero_grad()
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                skipped += 1
                continue
            opt.step()
            sched.step()
            if float(loss) < best_loss:
                best_loss = float(loss)
                best = [p.detach().clone() for p in model.parameters()]
            hist.append((int(horizon), float(loss.detach())))
            if cfg.log_every and ep % cfg.log_every == 0:
                print(f"  bb h={horizon:4d} ep={ep:3d} loss={float(loss):.5f}", flush=True)
        if best is not None:
            snapshots.append((int(horizon), best))
    if skipped:
        print(f"  [blackbox] skipped {skipped} non-finite steps", flush=True)
    _select_snapshot(model, snapshots, Xref, cfg,
                     lambda xv, hh: model.rollout(xv, hh, cfg.detach_every), dt)
    return hist
