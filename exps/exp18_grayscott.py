"""Exp 18: Gray-Scott reaction-diffusion PATTERN FORMATION (new PDE class).

ANI's PDE suite covers hyperbolic (1D Euler) and dissipative (2D NS / LES)
dynamics only.  Pattern-forming reaction-diffusion is a different class: the
missing mechanism is a POINTWISE nonlinear reaction whose interplay with
diffusion creates structure (Turing-type spots/worms) that the linear prior
can never produce - it relaxes to the uniform state (u,v)=(1,0).

Truth : u_t = Du lap(u) - u v^2 + F (1-u)
        v_t = Dv lap(v) + u v^2 - (F+k) v
        Du=0.16, Dv=0.08, F=0.035, k=0.065, 128^2 periodic, dx=1 (grid units)
Prior : SAME discretization WITHOUT the reaction term (linear diffusion+feed),
        explicit Euler, 2 substeps of dt=1.0 per output step (dt_out=2).
Ref   : explicit Euler, 8 substeps of dt=0.25 per output step, full reaction.
H=1000 output steps -> t=2000 (patterns fully developed).

Corrector: pointwise MLP(2->2) on (u,v) - the reaction is a local algebraic
term, so class-B teacher-forced defect regression is the well-posed protocol
(no rollout curriculum).  Baseline: capacity-matched 3x3 conv net trained
teacher-forced to predict the FULL next frame (a learned local scheme that
replaces the solver; it gets strictly more input information than our
pointwise corrector).

Audits: torch/numpy twin of both steppers; u in [0,1] and v>=0 certificates;
discrete mass balance sum(u+v) vs feed/decay integral; dt-convergence of
pattern statistics (dt=0.125 reference, seed 0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import MLP, set_seed, rel_l2
from dmech.device import maybe_gpu_from_argv
from dmech.pdeconv import PDECorrector

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
N, DU, DV, F, K = 128, 0.16, 0.08, 0.035, 0.065
H = 1000
SEEDS = [0, 1, 2]


def lap(x):
    # x is a 2-D field (..., N, N): spatial axes are -2, -1 (channel already
    # sliced off by x[..., 0]).  Matches the numpy twin's axes 0/1.
    return (torch.roll(x, 1, -2) + torch.roll(x, -1, -2)
            + torch.roll(x, 1, -1) + torch.roll(x, -1, -1) - 4 * x)


def gs_sub(x, dt, reaction=True):
    u, v = x[..., 0], x[..., 1]
    lu, lv = lap(u), lap(v)
    r = u * v * v if reaction else torch.zeros_like(u)
    un = u + dt * (DU * lu - r + F * (1 - u))
    vn = v + dt * (DV * lv + r - (F + K) * v)
    return torch.stack([un, vn], -1)


def prior_step(x):
    return gs_sub(gs_sub(x, 1.0, False), 1.0, False)


def ref_step(x, sub=8, dt=0.25):
    for _ in range(sub):
        x = gs_sub(x, dt, True)
    return x


def init_field(seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((N, N, 2))
    x[..., 0] = 1.0
    c = N // 2
    x[c - 10:c + 10, c - 10:c + 10, 0] = 0.5
    x[c - 10:c + 10, c - 10:c + 10, 1] = 0.25
    x += 0.01 * rng.standard_normal(x.shape)
    return torch.tensor(x)


def gen_ref(x0, sub=8, dt=0.25, href=None):
    href = H if href is None else href
    xs = [x0]
    with torch.no_grad():
        for _ in range(href):
            xs.append(ref_step(xs[-1], sub, dt))
    return torch.stack(xs)


class Pointwise(nn.Module):
    """MLP applied per pixel; state layout (B,H,W,2)."""
    def __init__(self, width=32, depth=3, in_scale=None):
        super().__init__()
        self.net = MLP(2, 2, width=width, depth=depth, in_scale=in_scale)

    def forward(self, x):
        return self.net(x)


def train_pointwise(Xref, epochs=3000, batch=4096, lr=2e-3, seed=0):
    set_seed(seed)
    with torch.no_grad():
        S = prior_step(Xref[:-1])
        D = Xref[1:] - S
    Sp = Xref[:-1].reshape(-1, 2)
    Dp = D.reshape(-1, 2)
    sel = torch.arange(0, len(Sp), 8)  # stratified subsample ~2M pixels
    Sp, Dp = Sp[sel], Dp[sel]
    scale = Dp.std(0).clamp_min(1e-8)
    in_scale = Sp.std(0).clamp_min(1e-6)
    net = Pointwise(width=32, depth=3, in_scale=in_scale)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_loss = None, float("inf")
    for ep in range(epochs):
        idx = torch.randint(0, len(Sp), (batch,))
        pred = net(Sp[idx])
        loss = ((pred - Dp[idx]) ** 2 / scale ** 2).mean()
        opt.zero_grad()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 20.0)
        opt.step()
        sch.step()
        if float(loss) < best_loss:
            best_loss = float(loss)
            best = [p.detach().clone() for p in net.parameters()]
        if ep % 600 == 0:
            print(f"  [pw] ep={ep} loss={float(loss):.5f}", flush=True)
    with torch.no_grad():
        for p, b in zip(net.parameters(), best):
            p.copy_(b)
    return net


def train_bb_fullstep(Xref, epochs=1500, batch=8, lr=2e-3, seed=0):
    """Learned local scheme replacing the solver: 3x3 conv, target = next frame."""
    set_seed(seed)
    net = PDECorrector(channels=2, width=32, depth=3, out_scale=1.0, dim=2, kernel=3)
    # out_scale=1 and zero-init head would start at 0; the full map must start
    # near identity, so add the input back (residual form of the same capacity).
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    S, T = Xref[:-1], Xref[1:]
    scale = (T - S).reshape(-1, 2).std(0).clamp_min(1e-8)
    best, best_loss = None, float("inf")
    for ep in range(epochs):
        idx = torch.randint(0, len(S), (batch,))
        pred = S[idx] + net(S[idx])
        loss = ((pred - T[idx]) ** 2 / scale ** 2).mean()
        opt.zero_grad()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 20.0)
        opt.step()
        sch.step()
        if float(loss) < best_loss:
            best_loss = float(loss)
            best = [p.detach().clone() for p in net.parameters()]
        if ep % 300 == 0:
            print(f"  [bb] ep={ep} loss={float(loss):.5f}", flush=True)
    with torch.no_grad():
        for p, b in zip(net.parameters(), best):
            p.copy_(b)

    def step(x):
        return x + net(x)
    return step


@torch.no_grad()
def rollout(step, x0, n):
    xs = [x0]
    for _ in range(n):
        xs.append(step(xs[-1]))
    return torch.stack(xs)


def pattern_stats(x):
    v = x[..., 1]
    vh = (v - v.mean()).numpy()
    P = np.abs(np.fft.fft2(vh)) ** 2
    ky = np.fft.fftfreq(N) * N
    kx = np.fft.fftfreq(N) * N
    kk = np.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2)
    bins = np.arange(0, 46)
    prof = np.array([P[(kk >= b) & (kk < b + 1)].mean() if ((kk >= b) & (kk < b + 1)).any()
                     else 0.0 for b in bins])
    kpeak = int(np.argmax(prof[2:]) + 2)
    return dict(v_mean=float(v.mean()), v_std=float(v.std()),
                k_peak=kpeak, wavelength=float(N / max(kpeak, 1)),
                u_min=float(x[..., 0].min()), u_max=float(x[..., 0].max()),
                v_min=float(v.min()))


def audits(x0, Xref):
    # twin: numpy replica of one reference substep and one prior step
    rng = np.random.default_rng(7)
    z = rng.uniform(0, 1, size=(N, N, 2))
    def lap_np(a):
        return (np.roll(a, 1, 0) + np.roll(a, -1, 0)
                + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)
    def sub_np(x, dt, reaction):
        u, v = x[..., 0], x[..., 1]
        r = u * v * v if reaction else 0.0
        return np.stack([u + dt * (DU * lap_np(u) - r + F * (1 - u)),
                         v + dt * (DV * lap_np(v) + r - (F + K) * v)], -1)
    a = sub_np(z, 0.25, True)
    b = gs_sub(torch.tensor(z), 0.25, True).numpy()
    twin_ref = float(np.abs(a - b).max())
    a2 = sub_np(sub_np(z, 1.0, False), 1.0, False)
    b2 = prior_step(torch.tensor(z)).numpy()
    twin_prior = float(np.abs(a2 - b2).max())
    # certificates along the reference
    u_min = float(Xref[..., 0].min()); u_max = float(Xref[..., 0].max())
    v_min = float(Xref[..., 1].min())
    # discrete mass balance on reference substeps (periodic diffusion sums to 0)
    x = Xref[100]
    nxt = ref_step(x)
    lhs = float(nxt.sum() - x.sum())
    # integrate feed/decay over the 8 substeps
    acc, xx = 0.0, x
    for _ in range(8):
        acc += 0.25 * float((F * (1 - xx[..., 0]) - (F + K) * xx[..., 1]).sum())
        xx = gs_sub(xx, 0.25, True)
    mass_res = abs(lhs - acc) / max(abs(lhs), 1e-9)
    return dict(twin_ref=twin_ref, twin_prior=twin_prior,
                ref_u_min=u_min, ref_u_max=u_max, ref_v_min=v_min,
                mass_balance_relres=mass_res)


def run_seed(seed, quick=False):
    t0 = time.time()
    x0 = init_field(seed)
    href = H if not quick else 300
    cache = os.path.join(DATA, f"gs_ref_N{N}_s{seed}_H{href}.npz")
    if os.path.exists(cache):
        Xref = torch.tensor(np.load(cache)["X"])
    else:
        Xref = gen_ref(x0, href=href)
        np.savez_compressed(cache, X=Xref.numpy())
    aud = audits(x0, Xref)
    print(f"[exp18 s{seed}] audits {json.dumps(aud)}", flush=True)
    net = train_pointwise(Xref, epochs=3000 if not quick else 600, seed=seed)
    bb_step = train_bb_fullstep(Xref, epochs=1500 if not quick else 300, seed=seed)

    with torch.no_grad():
        p_ours = rollout(lambda x: prior_step(x) + net(x), x0, href)
        p_base = rollout(prior_step, x0, href)
        p_bb = rollout(bb_step, x0, href)
    rel = lambda p: float(rel_l2(p[1:], Xref[1:]))
    curve = [float(rel_l2(p_ours[i:i+1], Xref[i:i+1])) for i in range(0, href + 1, href // 10)]
    r = dict(seed=seed, H=href, n=N, F=F, k=K,
             rel_base=rel(p_base), rel_ours=rel(p_ours), rel_bb=rel(p_bb),
             curve_ours=curve,
             stats_ref=pattern_stats(Xref[-1]), stats_ours=pattern_stats(p_ours[-1]),
             stats_base=pattern_stats(p_base[-1]), stats_bb=pattern_stats(p_bb[-1]),
             audits=aud, secs=round(time.time() - t0, 1))
    np.savez_compressed(os.path.join(RES, f"exp18_final_s{seed}.npz"),
                        ref=Xref[-1].numpy(), ours=p_ours[-1].numpy(),
                        base=p_base[-1].numpy(), bb=p_bb[-1].numpy())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    maybe_gpu_from_argv()
    rows = []
    for seed in (SEEDS if not args.quick else [0]):
        r = run_seed(seed, args.quick)
        rows.append(r)
        print("[exp18]", json.dumps({k: v for k, v in r.items()
                                     if k not in ("curve_ours",)}), flush=True)
    # dt-convergence of pattern statistics (seed 0, half dt reference)
    if not args.quick:
        x0 = init_field(0)
        Xf = gen_ref(x0, sub=16, dt=0.125)
        s_fine = pattern_stats(Xf[-1])
        rows[0]["dt_convergence"] = dict(stats_dt0125=s_fine,
                                         stats_dt025=rows[0]["stats_ref"])
        print("[exp18] dt-convergence", json.dumps(s_fine), flush=True)
    out = os.path.join(RES, "exp18.json" if not args.quick else "exp18_quick.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
