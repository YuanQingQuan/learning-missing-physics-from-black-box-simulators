"""Exp 8 (v3): FitzHugh-Nagumo parameter shift as a 2x2 factorial.

Why this rewrite
----------------
v2 compared two arms whose forward pass was byte-identical:

    ParamAwareCorrector:  dt*(f(x;eps,a,b) - f(x;eps0,a0,b0)) + net(x)
    AdditiveGreyBox:      dt*(f(x;eps,a,b) - f(x;eps0,a0,b0)) + net(x)

The only differences were the training horizon (curriculum to 200 vs 1 step).
Measured on four grid points with a matched initialisation: adding a
trust-region gate changed nothing (0.2129 -> 0.2129), while the long curriculum
accounted for the entire gap (0.2129 -> 0.0624, bit-identical to "ours").  So
the v2 headline "greybox 0.2441 -> ours 0.1400" was measuring curriculum
length, not the coupling rule the comparison was meant to isolate.

This version crosses the two factors explicitly:

    curriculum : short (1 step)  x  long (curriculum to 200)
    coupling   : additive        x  alternating (Strang block P_{h/2} Phi P_{h/2})

Alternating coupling is what the ANI paper's Fig. 5 tests.  Cost is reported
per arm because the alternating block needs two prior evaluations per step.

Setting of an arm is applied as an increment on top of the frozen prior, so it
plugs into the same ``x_{k+1} = S(x_k) + g(x_k)`` machinery as every other
experiment:
    additive    : g(x) = residual(x)
    alternating : g(x) = P_{h/2}(Phi(P_{h/2}(x))) - P_h(x)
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
from dmech.core import (MLP, TrainConfig, FrozenSim, set_seed, train_corrector,
                        eval_rollout, rel_l2, curriculum)
from dmech.kan import KAN
from dmech.systems import fhn_rhs, reference_trajectory
from dmech.protocol import dump, arm_seed

RES = os.path.join(ROOT, "results")
DT = 0.2
P_TRAIN = (5.0, 0.75, 0.75)
ARMS = ("add_short", "add_long", "alt_short", "alt_long")


def fhn_np(y, eps, a, b):
    return fhn_rhs(torch.tensor(y), eps, a, b).numpy()


def make_data(eps, a, b, n_ic, T, seed):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-2.0, -0.5], [2.0, 1.5], size=(n_ic, 2))
    return reference_trajectory(lambda y: fhn_np(y, eps, a, b), x0, DT, T)


def train_kan_prop(kan, X, epochs=120, lr=3e-3, seed=0):
    set_seed(seed)
    opt = torch.optim.Adam(kan.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * 6)
    for h in (1, 5, 20, 50, 100, 200):
        for _ in range(epochs):
            N, T = X.shape[0], X.shape[1]
            hh = min(h, T - 1)
            idx = torch.randint(0, N, (48,))
            t0 = torch.randint(0, max(T - hh, 1), (48,))
            x0 = X[idx, t0]
            tgt = torch.stack([X[idx, t0 + j] for j in range(1, hh + 1)], 1)
            loss = rel_l2(kan.rollout_grad(x0, hh)[:, 1:], tgt)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(kan.parameters(), 20.0)
            opt.step(); sch.step()
    return kan


class ParamResidual(nn.Module):
    """The ingredient BOTH coupling rules share.

    ``dt*(f(x; deploy) - f(x; train)) + net(x)``: the analytically known
    parameter-discrepancy drift plus a learned residual.  Identical in every
    arm -- only the coupling rule and the training horizon differ.
    """

    def __init__(self, p_deploy, p_train, net, dt=DT):
        super().__init__()
        self.net, self.dt, self.pd, self.pt = net, dt, p_deploy, p_train

    def forward(self, x):
        e, a, b = self.pd
        e0, a0, b0 = self.pt
        known = fhn_rhs(x, e, a, b) - fhn_rhs(x, e0, a0, b0)
        return self.dt * known + self.net(x)


class AdditiveArm(nn.Module):
    """x_{k+1} = S(x_k) + residual(x_k)  -- 1 prior call, 1 residual call."""

    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        self.prior_calls, self.residual_calls = 1, 1

    def forward(self, x):
        return self.residual(x)


class AlternatingArm(nn.Module):
    """x_{k+1} = P_{h/2}( Phi_h( P_{h/2}(x_k) ) ), expressed as an increment.

    The frozen prior here is a discrete KAN propagator, so a literal h/2 step
    of the same map is not available.  The half increment is taken as 0.5*kan(x)
    -- a consistent first-order split of the frozen map -- which makes the block
    a genuine Strang composition of the *frozen* propagator.  Cost: 2 prior
    evaluations + 1 residual per target step (the paper's ANI-2 count).
    """

    def __init__(self, kan, residual):
        super().__init__()
        self.kan, self.residual = kan, residual
        self.prior_calls, self.residual_calls = 2, 1

    def _half(self, x):
        # no ``torch.no_grad`` here: the KAN's parameters already have
        # requires_grad=False, so no gradient reaches the frozen prior, but the
        # graph must stay intact for the residual term to receive gradients.
        return x + 0.5 * self.kan(x)

    def forward(self, x):
        a = self._half(x)
        b = a + self.residual(a)
        c = self._half(b)
        # convert the block output into an increment on top of the frozen full
        # step, which is what rollout_corrected adds: x_{k+1} = S(x_k) + g(x_k)
        full = x + self.kan(x)
        return c - full


def build_arm(arm, eps, a, b, kan, seed):
    set_seed(arm_seed(seed, arm))          # seed BEFORE construction
    net = MLP(2, 2, width=64, depth=2, in_scale=torch.tensor([2.0, 1.5]))
    res = ParamResidual((eps, a, b), P_TRAIN, net)
    return AlternatingArm(kan, res) if arm.startswith("alt") else AdditiveArm(res)


def run_arm(eps, a, b, arm, kan, sim, seed, quick=False, epochs=None):
    Xtr = make_data(eps, a, b, 12, 200, seed + 100)
    Xte = make_data(eps, a, b, 4, 200, seed + 200)
    g = build_arm(arm, eps, a, b, kan, seed)
    long_cur = arm.endswith("long")
    cfg = TrainConfig(horizons=curriculum(200) if long_cur else (1,),
                      epochs_per_stage=epochs or (25 if quick else 70),
                      lr=2e-3, batch=48, mode="map", clip=20.0)
    t0 = time.time()
    train_corrector(sim, g, Xtr, dt=DT, cfg=cfg, seed=arm_seed(seed, arm))
    p = eval_rollout(sim.step, g, Xte[:, 0], 200, DT, mode="map")
    return dict(eps=eps, a=a, b=b, arm=arm, seed=seed,
                rel_l2=float(rel_l2(p[:, 1:], Xte[:, 1:])),
                prior_calls=g.prior_calls, residual_calls=g.residual_calls,
                secs=round(time.time() - t0, 1))


def get_kan(seed, quick=False):
    """Frozen KAN prior, cached to disk so parallel cells share one pretrain."""
    cache = os.path.join(ROOT, "data", f"fhn_kan_s{seed}_{'q' if quick else 'f'}.pt")
    kan = KAN([2, 12, 12, 2], degree=5, out_scale=0.05)
    if os.path.exists(cache):
        kan.load_state_dict(torch.load(cache, weights_only=True))
    else:
        set_seed(seed)
        Xpre = make_data(*P_TRAIN, 24, 200, seed)
        train_kan_prop(kan, Xpre, epochs=40 if quick else 120, seed=seed)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        torch.save(kan.state_dict(), cache)
        print(f"  [kan] trained and cached -> {os.path.basename(cache)}", flush=True)
    for p_ in kan.parameters():
        p_.requires_grad_(False)
    return kan


GRIDS = [(float(e), 0.75, 0.75) for e in np.linspace(4, 6, 5)]
for _a in np.linspace(0.6, 0.8, 3):
    for _b in np.linspace(0.7, 0.9, 3):
        GRIDS.append((5.5, float(_a), float(_b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cell", default="", help="i:arm  -- run one grid cell only")
    args = ap.parse_args()
    from dmech.device import maybe_gpu_from_argv
    maybe_gpu_from_argv()
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = args.arms.split(",")

    grids = GRIDS[:3] if args.quick else GRIDS
    records = []
    for seed in seeds:
        if args.cell:
            # parallel mode: KAN comes from the shared cache, one cell per process
            kan = get_kan(seed, args.quick)
            sim = FrozenSim(lambda x: x + kan(x), "frozen-FHN")
            i, arm = args.cell.split(":")
            eps, a, b = grids[int(i)]
            r = run_arm(eps, a, b, arm, kan, sim, seed, args.quick, args.epochs or None)
            records.append(r)
            print(f"  s{seed} eps={eps:.2f} a={a:.2f} b={b:.2f} {arm:10s} "
                  f"rel={r['rel_l2']:.4f} ({r['secs']:.0f}s)", flush=True)
            tag = args.tag or f"cell_s{seed}_i{i}_{arm}"
            out = os.path.join(RES, "exp8cells", f"{tag}.json")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=1)
            return
        kan = get_kan(seed, args.quick)
        sim = FrozenSim(lambda x: x + kan(x), "frozen-FHN")
        for gi, (eps, a, b) in enumerate(grids):
            for arm in arms:
                r = run_arm(eps, a, b, arm, kan, sim, seed, args.quick, args.epochs or None)
                r["grid"] = gi
                records.append(r)
                print(f"  s{seed} eps={eps:.2f} a={a:.2f} b={b:.2f} {arm:10s} "
                      f"rel={r['rel_l2']:.4f} ({r['secs']:.0f}s)", flush=True)
    tag = args.tag or ("quick" if args.quick else "factorial")
    out = os.path.join(RES, f"exp8_{tag}.json")
    dump(out, records, summary_keys=("rel_l2",), group="arm")
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
