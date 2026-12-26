"""Exp 17 v3: mechanism recovery under HIDDEN-STATE / output-only observation.

ANI (Nat Commun 17:7877) trains every task on full-state supervision pairs.
Here only a subset of channels is ever observed:

  A) Lorenz-Stenflo: observe (x, y); z, w hidden.
  B) damped pendulum: observe theta; omega hidden.

OBSERVE-THEN-CORRECT architecture (certainty-equivalence nonlinear observer +
mechanism corrector).  State = observation delay window (+ a carried hidden
component, see below); hidden state is reconstructed, never supplied:

  * LEARNED hidden channels: h_hat = h_alg(window) + MLP_res(window), zero-init
    residual so training starts at the algebraic observer.  h_alg inverts the
    PRIOR'S OWN observation equations (the prior is known, the missing mechanism
    is not):
      pend : theta' = omega  ->  omega by 2nd-order one-sided difference.
      LS   : w-forcing s*w is the MISSING term, so w is not invertible from the
             prior -> learned only (h_alg = 0).
  * CARRIED hidden channels (LS z): the prior already contains the exact
    z-equation z' = x y - b z, driven by the OBSERVED x, y.  So z is propagated
    by the prior itself from an algebraic IC (windowed least-squares inversion
    of y' = c x - y - x z), instead of being re-inverted noisily every step.
    This is a Luenberger-style split: known physics carries what it can,
    the learned observer estimates only what the prior cannot.
  * The frozen prior integrates its known physics on the reconstructed state
    s_hat; the mechanism corrector g(s_hat, window) adds the missing dynamics
    (dt-scaled, zero-init).  g sees a reconstructed FULL state, so its job is as
    well-posed as in the full-observation experiments.

Honest initialisation = burn-in of W true observed frames; carried IC comes
from the algebraic observer on that window.  NO hidden labels anywhere; the
training loss is masked to observed channels.

Baselines: capacity-matched WindowAR (no prior, same obs-window state, same
protocol); frozen prior from zero hidden IC; full-observation upper bound
(W=1, all channels).  Ablation: no algebraic warm start (use_alg=False) at W=4.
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
from dmech.core import (MLP, FrozenSim, TrainConfig, set_seed, rel_l2,
                        curriculum, rollout_corrected)
from dmech.systems import (LS, make_lorenz_stenflo, make_pendulum,
                           reference_trajectory)
from dmech.protocol import arm_seed

RES = os.path.join(ROOT, "results")
SEEDS = [0, 1, 2]
WS = [2, 4, 8]
NTR, NTE, TTR, H = 24, 16, 600, 200


def make_setup(name):
    if name == "ls":
        dt = 0.01
        _, sim, f_np = make_lorenz_stenflo(dt)
        obs, carry = [0, 1], []           # z,w both observer-estimated (v2);
        # carrying z via prior physics (v3) was tested and gave no gain (0.773
        # vs 0.727): the bottleneck is w-estimation amplified by chaos, not z.
        lo, hi = [-8, -8, 5, -3], [8, 8, 25, 3]
        return sim, f_np, dt, obs, carry, lo, hi, 4
    dt = 0.05
    _, sim, f_np = make_pendulum(dt)
    obs, carry = [0], []                  # omega learned (algebraic warm start)
    lo, hi = [-2.5, -3.0], [2.5, 3.0]
    return sim, f_np, dt, obs, carry, lo, hi, 2


def build_windows(X, obs, W):
    dobs = len(obs)
    frames = []
    for j in range(W):
        idx = torch.clamp(torch.arange(X.shape[1]) - j, min=0)
        frames.append(X[:, idx][..., obs])
    return torch.cat(frames, -1)


def alg_hidden(name, win, W, dobs, dt):
    """Algebraic estimate over ALL hidden channels, using ONLY prior equations.
    Returns (..., n_hidden) in the order [z, w] for LS, [omega] for pend."""
    if name == "pend":
        th = [win[..., j] for j in range(min(W, 3))]
        om = (3 * th[0] - 4 * th[1] + th[2]) / (2 * dt) if W >= 3 \
            else (th[0] - th[1]) / dt
        return om.unsqueeze(-1)
    num = torch.zeros_like(win[..., 0])
    den = torch.zeros_like(win[..., 0])
    for j in range(W - 1):
        xj = win[..., j * dobs]
        yj = win[..., j * dobs + 1]
        dy = (yj - win[..., (j + 1) * dobs + 1]) / dt
        num = num + xj * (LS["c"] * xj - yj - dy)
        den = den + xj * xj
    z = num / den.clamp_min(1e-2)
    w = torch.zeros_like(z)
    return torch.stack([z, w], -1)


class ObserverMech(nn.Module):
    def __init__(self, sim_step, name, obs, hide, carry, W, d, dt,
                 win_scale, state_scale, use_alg=True, width=64, depth=2):
        super().__init__()
        self.sim_step = sim_step
        self.name, self.obs, self.hide, self.carry = name, obs, hide, carry
        self.learn = [i for i in hide if i not in carry]
        self.W, self.d, self.dt = W, d, dt
        self.dobs = len(obs)
        self.nlearn = len(self.learn)
        self.use_alg = use_alg
        self.win_dim = W * self.dobs
        self.state_dim = self.win_dim + len(carry)
        self.carry_pos = [hide.index(c) for c in carry]
        self.learn_pos = [hide.index(c) for c in self.learn]
        if self.nlearn:
            self.obs_head = MLP(self.win_dim, self.nlearn, width=width, depth=depth,
                                zero_init=True, in_scale=win_scale)
        self.mech = MLP(d + self.win_dim, self.dobs, width=width, depth=depth,
                        zero_init=True, in_scale=torch.cat([state_scale, win_scale]))

    def learn_of(self, win):
        if not self.nlearn:
            return win[..., :0]
        h = self.obs_head(win)
        if self.use_alg:
            ah = alg_hidden(self.name, win, self.W, self.dobs, self.dt)
            h = h + ah[..., self.learn_pos]
        return h

    def hidden_full(self, v):
        """Reconstruct all hidden channels (in hide order) from a state v."""
        win = v[..., :self.win_dim]
        out = torch.zeros_like(v[..., :len(self.hide)])
        if self.carry:
            out[..., self.carry_pos] = v[..., self.win_dim:]
        if self.nlearn:
            out[..., self.learn_pos] = self.learn_of(win)
        return out

    def step(self, v):
        win = v[..., :self.win_dim]
        cur = win[..., :self.dobs]
        s_hat = torch.zeros_like(v[..., :self.d])
        s_hat[..., self.obs] = cur
        if self.carry:
            s_hat[..., self.carry] = v[..., self.win_dim:]
        if self.nlearn:
            s_hat[..., self.learn] = self.learn_of(win)
        p = self.sim_step(s_hat)
        inc = self.mech(torch.cat([s_hat, win], -1))
        nxt = p[..., self.obs] + self.dt * inc
        parts = [nxt]
        if self.W > 1:
            parts.append(win[..., :(self.W - 1) * self.dobs])
        if self.carry:
            parts.append(p[..., self.carry])
        return torch.cat(parts, -1)

    def forward(self, v):
        return self.step(v)


def build_state(X, name, obs, hide, carry, W, dt):
    win = build_windows(X, obs, W)
    if carry:
        ah = alg_hidden(name, win, W, len(obs), dt)
        carried = ah[..., [hide.index(c) for c in carry]]
        return torch.cat([win, carried], -1)
    return win


class WindowAR(nn.Module):
    def __init__(self, dobs, W, width=64, depth=2, in_scale=None):
        super().__init__()
        self.dobs, self.W = dobs, W
        self.net = MLP(W * dobs, dobs, width=width, depth=depth,
                       zero_init=False, in_scale=in_scale)

    def step(self, v):
        nxt = self.net(v)
        return torch.cat([nxt, v[..., :(self.W - 1) * self.dobs]], -1) if self.W > 1 else nxt

    def forward(self, v):
        return self.step(v)

    def rollout(self, v0, n):
        vs, v = [v0], v0
        for _ in range(n):
            v = self.step(v)
            vs.append(v)
        return torch.stack(vs, 1)


def train_masked(sim, corrector, Uref, cfg, seed, loss_fn):
    set_seed(seed)
    opt = torch.optim.Adam(corrector.parameters(), lr=cfg.lr)
    total = max(1, len(cfg.horizons) * cfg.epochs_per_stage)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    snapshots, skipped = [], 0
    N, T = Uref.shape[0], Uref.shape[1]
    for horizon in cfg.horizons:
        best, best_loss = None, float("inf")
        h = min(horizon, T - 1)
        for ep in range(cfg.epochs_per_stage):
            idx = torch.randint(0, N, (min(cfg.batch, N * 8),))
            t0 = torch.randint(0, max(T - h, 1), (len(idx),))
            x0 = Uref[idx, t0]
            tgt = torch.stack([Uref[i, t0j + j] for i, t0j in zip(idx, t0)
                               for j in range(1, h + 1)], 0).reshape(len(idx), h, -1)
            pred = rollout_corrected(sim.step, corrector, x0, h, 1.0, "map", False)
            loss = loss_fn(pred[:, 1:], tgt)
            opt.zero_grad()
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(corrector.parameters(), 1e3)
            if any(not torch.isfinite(p).all() for p in corrector.parameters()):
                skipped += 1
                continue
            opt.step()
            sched.step()
            if float(loss.detach()) < best_loss:
                best_loss = float(loss.detach())
                best = [p.detach().clone() for p in corrector.parameters()]
        if best is not None:
            snapshots.append((int(horizon), best))
    if snapshots:
        Hf = min(int(cfg.horizons[-1]), T - 1)
        gsel = torch.Generator(device=Uref.device).manual_seed(12345)
        idx = torch.randint(0, N, (min(8, N),), generator=gsel)
        t0 = torch.randint(0, max(T - Hf, 1), (len(idx),), generator=gsel)
        xv = Uref[idx, t0]
        tv = torch.stack([Uref[i, t:t + Hf + 1] for i, t in zip(idx, t0)])
        scores = []
        for hz, snap in snapshots:
            with torch.no_grad():
                for p, b in zip(corrector.parameters(), snap):
                    p.copy_(b)
                pv = rollout_corrected(sim.step, corrector, xv, Hf, 1.0, "map", False)
                s = float(loss_fn(pv[:, 1:], tv[:, 1:]))
            scores.append(s if np.isfinite(s) else float("inf"))
        k = int(np.argmin(scores))
        print(f"  [select] {[h for h,_ in snapshots]} "
              f"{[round(s,4) for s in scores]} -> {snapshots[k][0]}", flush=True)
        with torch.no_grad():
            for p, b in zip(corrector.parameters(), snapshots[k][1]):
                p.copy_(b)
    if skipped:
        print(f"  [masked] skipped {skipped}", flush=True)


ZERO = FrozenSim(lambda v: torch.zeros_like(v), "zero")


def run_variant(name, W, seed, full_obs=False, use_alg=True, bb_cache=None):
    sim, f_np, dt, obs0, carry0, lo, hi, d = make_setup(name)
    obs = list(range(d)) if full_obs else obs0
    carry = [] if full_obs else carry0
    hide = [i for i in range(d) if i not in obs]
    Wv = 1 if full_obs else W
    dobs = len(obs)
    rng = np.random.default_rng(seed)
    Xtr = reference_trajectory(f_np, rng.uniform(lo, hi, size=(NTR, d)), dt, TTR)
    Xte = reference_trajectory(f_np, rng.uniform(lo, hi, size=(NTE, d)), dt, H + Wv)
    Utr = build_state(Xtr, name, obs, hide, carry, Wv, dt)
    Vtr = build_windows(Xtr, obs, Wv)

    win_scale = Vtr.reshape(-1, Wv * dobs).std(0).clamp_min(1e-6)
    state_scale = Xtr.reshape(-1, d).std(0).clamp_min(1e-6)
    variant_key = f"exp17-{name}-W{Wv}-full{int(full_obs)}"
    # Construction must be seeded before the first weight is drawn.  The key
    # deliberately excludes use_alg so the warm-start ablation is paired on an
    # identical initial network rather than being confounded by a fresh draw.
    set_seed(arm_seed(seed, variant_key))
    model = ObserverMech(sim.step, name, obs, hide, carry, Wv, d, dt,
                         win_scale, state_scale, use_alg=use_alg)
    cfg = TrainConfig(horizons=curriculum(H), epochs_per_stage=60, lr=3e-3,
                      batch=64, mode="map")
    t0 = time.time()
    loss_fn = lambda p, t: rel_l2(p[..., :dobs], t[..., :dobs])
    train_masked(ZERO, model, Utr, cfg, arm_seed(seed, variant_key + "-train"), loss_fn)

    v0 = build_state(Xte, name, obs, hide, carry, Wv, dt)[:, Wv - 1]
    tgt = Xte[:, Wv - 1:Wv + H]
    with torch.no_grad():
        pred = rollout_corrected(ZERO.step, model, v0, H, 1.0, "map", False)
    rel_obs = float(rel_l2(pred[:, 1:, :dobs], tgt[:, 1:][..., obs]))
    rel_obs_late = float(rel_l2(pred[:, 51:, :dobs], tgt[:, 51:][..., obs]))
    rel_hidden = None
    if hide:
        with torch.no_grad():
            h_pred = model.hidden_full(pred)
        rel_hidden = float(rel_l2(h_pred[:, 1:], tgt[:, 1:][..., hide]))

    s0 = torch.zeros(NTE, d)
    s0[:, obs] = Xte[:, 0][:, obs]
    with torch.no_grad():
        base = sim.rollout(s0, H + Wv)
    rel_base = float(rel_l2(base[:, Wv:Wv + H][:, :, obs], tgt[:, 1:][..., obs]))

    key = (name, Wv, seed, full_obs)
    if bb_cache is not None and key in bb_cache:
        rel_bb = bb_cache[key]
    else:
        bb_key = variant_key + "-windowar"
        set_seed(arm_seed(seed, bb_key))
        bb = WindowAR(dobs, Wv, width=64, depth=2, in_scale=win_scale)
        train_masked(ZERO, bb, Vtr, cfg, arm_seed(seed, bb_key + "-train"), loss_fn)
        with torch.no_grad():
            pv = bb.rollout(v0[:, :Wv * dobs], H)
        rel_bb = float(rel_l2(pv[:, 1:, :dobs], tgt[:, 1:][..., obs]))
        if bb_cache is not None:
            bb_cache[key] = rel_bb
    return dict(system=name, W=Wv, full_obs=full_obs, use_alg=use_alg, seed=seed,
                rel_obs=rel_obs, rel_obs_late=rel_obs_late, rel_hidden=rel_hidden,
                rel_base=rel_base, rel_bb=rel_bb, secs=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows = []
    seeds = SEEDS if not args.quick else [0]
    ws = WS if not args.quick else [4]
    bb_cache = {}
    for name in ["ls", "pend"]:
        for seed in seeds:
            for W in ws:
                r = run_variant(name, W, seed, bb_cache=bb_cache)
                rows.append(r)
                print("[exp17]", json.dumps(r), flush=True)
            r = run_variant(name, 1, seed, full_obs=True, bb_cache=bb_cache)
            rows.append(r)
            print("[exp17]", json.dumps(r), flush=True)
            if not args.quick:
                r = run_variant(name, 4, seed, use_alg=False, bb_cache=bb_cache)
                rows.append(r)
                print("[exp17]", json.dumps(r), flush=True)
    out = os.path.join(RES, "exp17.json" if not args.quick else "exp17_quick.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()