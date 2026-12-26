"""Exp 20: does the alternating multi-product family actually beat additive?

Why this experiment exists
--------------------------
This is the one core-technology item where we still lost to ANI.  Our shipped
corrector is

    x_{k+1} = S(x_k) + dt*g(x_k)

which is ADDITIVE and first-order-consistent in the coupling.  ANI builds every
scheme from a Strang block and Richardson-extrapolates it,

    Psi_2(h)  = P_{h/2} o Phi(h) o P_{h/2}
    Psi_2n(h) = sum_i c_i [Psi_2(h/i)]^i,   c from even-order Vandermonde

and claims the higher order buys accuracy per unit of prior budget.  Rather
than assert either way, this experiment holds EVERYTHING else fixed --

    same frozen prior, same network width/depth/init distribution,
    same one-step objective (ANI's), same optimiser, same steps, same seed

-- and varies only the composition.  Reported for each scheme:

    cost        prior calls / network calls per reference stride
    one-step    relative L2 of the predicted increment on held-out windows
    rollout     relative L2 at horizon 200 (the quantity we report everywhere)
    nsub sweep  the scheme run at h/2, h/4 inside each reference interval,
                i.e. spending the extra prior calls on SMALLER STEPS instead
                of on extrapolation -- the honest competing use of the budget

The nsub column matters because a 4th-order scheme triples the prior budget;
if plain substepping of the additive scheme at the same budget matches it,
the alternating composition is not earning its cost.

Anticipated failure mode, stated in advance
-------------------------------------------
Richardson extrapolation assumes a smooth error expansion.  On chaotic
systems (Lorenz-Stenflo) and on stiff ones (Morris-Lecar) the h^4 term may not
dominate at the available h, and the negative weight -1/3 can then AMPLIFY
error instead of cancelling it.  If Psi_4 loses there, that is a real finding
about the scheme's domain of validity, and it is reported rather than tuned
away.

Run: python exps/exp20_alternating.py [exp1,exp2,...] [--quick]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

from dmech.alternating import (AdditiveFirstOrder, MultiProduct, PriorFamily,
                               eval_rollout, train_one_step)
from dmech.core import rel_l2, set_seed
from dmech.systems import (make_double_pendulum, make_glycolysis,
                           make_lorenz_stenflo, make_pendulum,
                           reference_trajectory)

torch.set_num_threads(8)

RES = os.path.join(ROOT, "results")
H = 200


def build(exp, dt, ntr=24, nte=16, T=400, fine=12, seed=0):
    """Same systems as exp1-exp4, sampled on a grid dt/fine.

    Sampling finer than dt is not a convenience.  A scheme that deploys at
    h = dt/nsub must be trained on increments that actually span h; feeding it
    dt-spanning pairs while it can only advance h is an inconsistency that made
    the budget-matched additive baselines fail to learn at all (one-step error
    ~1.0, i.e. no better than predicting zero).  The reference solver can be
    sampled anywhere, so each arm trains on its own stride and every arm is
    scored after subsampling back to dt -- same physical trajectory, same test
    horizon.

    exp3's frozen prior is not analytic: it is an affine SINDy model fitted to
    the training windows.  The prior FAMILY for a multi-product scheme needs
    P_tau for tau != dt, so the same affine field is integrated with RK4 at the
    requested tau.  That is the honest analogue of "the legacy solver's
    step-size knob" for a data-fitted prior.
    """
    set_seed(seed)
    if exp == "exp1":
        _, sim0, f_np = make_pendulum(dt)
        lo, hi, scale = [-2.5, -3.0], [2.5, 3.0], [2.0, 4.0]
        mk = lambda d: make_pendulum(d)[1]
    elif exp == "exp2":
        _, sim0, f_np = make_lorenz_stenflo(dt)
        lo, hi, scale = [-10, -10, 10, -5], [10, 10, 40, 5], [10.0, 10.0, 20.0, 5.0]
        mk = lambda d: make_lorenz_stenflo(d)[1]
    elif exp == "exp3":
        from dmech.core import FrozenSim
        from dmech.systems import rk4_step
        from exps.exp3_glycolysis import fit_affine_sindy
        f_np = make_glycolysis(dt)[2]
        lo, hi, scale = [0.2, 0.3], [2.0, 2.5], [3.0, 2.6]
        rng = np.random.default_rng(seed)
        _x0 = rng.uniform(lo, hi, size=(ntr, len(lo)))
        _Xtr = reference_trajectory(f_np, _x0, dt, T)
        A, c = fit_affine_sindy(_Xtr.numpy(), dt)
        At, ct = torch.tensor(A), torch.tensor(c)

        def mk(d):
            def base_f(s):
                return s @ At.T + ct
            return FrozenSim(lambda x: rk4_step(base_f, x, d), "sindy-affine")
        sim0 = mk(dt)
    elif exp == "exp4":
        _, sim0, f_np = make_double_pendulum(dt)
        lo, hi, scale = [-1.2, -1.2, -2.0, -2.0], [1.2, 1.2, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0]
        mk = lambda d: make_double_pendulum(d)[1]
    else:
        raise ValueError(exp)
    if exp != "exp3":
        rng = np.random.default_rng(seed)
    df = dt / fine
    x0 = rng.uniform(lo, hi, size=(ntr, len(lo)))
    Xtr = reference_trajectory(f_np, x0, df, T * fine)
    x0te = rng.uniform(lo, hi, size=(nte, len(lo)))
    Xte = reference_trajectory(f_np, x0te, df, H * fine)
    return sim0, mk, scale, Xtr, Xte, fine


SCHEMES = [
    # name,        order, phi_mode, substeps s per reference interval
    #
    # Every multi-product row has an ADDITIVE row with the SAME prior-call
    # budget, so the question is never "is 4th order better than 1st order"
    # (it should be) but "is extrapolation a better use of the extra prior
    # calls than simply taking smaller steps".  Costs per reference interval:
    #
    #   additive-B1    1 prior /  1 net      Psi2  2 / 1   (vs additive-B2 2/2)
    #   additive-B6    6 prior /  6 net      Psi4  6 / 3
    #   additive-B12  12 prior / 12 net      Psi6 12 / 6
    ("additive-B1",  0, "flow",  1),
    ("Psi2",         2, "flow",  1),
    ("additive-B2",  0, "flow",  2),
    ("Psi4",         4, "flow",  1),
    ("additive-B6",  0, "flow",  6),
    ("Psi6",         6, "flow",  1),
    ("additive-B12", 0, "flow", 12),
    ("Psi4-field",   4, "field", 1),
]


def cost_of(order, nsub, mode="flow"):
    """(prior calls, net calls) per REFERENCE interval dt."""
    if order == 0:
        return nsub * 1, nsub * 1
    n = order // 2
    per_phi = 1 if mode == "flow" else 4          # field mode = RK4 per phi
    # Psi_2n evaluates the branch [Psi_2(h/i)]^i, so the number of Phi (net)
    # calls per reference interval is 1+2+...+n, not n.  The old `n` under-
    # reported Psi4 (3 -> 2) and Psi6 (6 -> 3), while the additive controls
    # kept all nsub net calls.
    return (nsub * sum(2 * i for i in range(1, n + 1)),
            nsub * per_phi * sum(i for i in range(1, n + 1)))


def make_model(order, phi_mode, dim, scale):
    """out_scale is a PHYSICAL amplitude, never the step size.

    The factor h is applied by the scheme itself (``x + h*net(x)``).  Setting
    out_scale=h as well squared the step and stalled training: at h=dt/6 the
    effective learning rate on the increment fell by another factor 36 and the
    additive baseline never left its initialisation (one-step error 4.66, i.e.
    ~500% -- a broken control, not a slow one).
    """
    if order == 0:
        return AdditiveFirstOrder(dim, width=64, depth=2, in_scale=scale,
                                  out_scale=1.0)
    return MultiProduct(dim, width=64, depth=2, order=order, phi_mode=phi_mode,
                        in_scale=scale, out_scale=1.0)


def coarse_idx(T, stride_f):
    """Fine-grid indices that an arm deploying at stride_f*df actually lands on."""
    n = (T - 1) // stride_f
    return torch.arange(n + 1) * stride_f


@torch.no_grad()
def one_step_score(model, prior, Xte, h, stride_f):
    """Held-out error of ONE stride h, on the arm's own grid.

    ``stride_f`` converts the arm's stride into fine-grid samples, so this
    measures the increment the arm is trained on and nothing else.
    """
    idx = coarse_idx(Xte.shape[1], stride_f)
    X = Xte[:, idx[:-1]].reshape(-1, Xte.shape[-1])
    Y = Xte[:, idx[1:]].reshape(-1, Xte.shape[-1])
    pred = model.step(X, h, prior) - X
    inc = Y - X
    num = (pred - inc).pow(2).sum(1).sqrt()
    den = inc.pow(2).sum(1).sqrt().clamp_min(1e-12)
    return float((num / den).mean())


@torch.no_grad()
def eval_stride(model, prior, Xte, h, stride_f):
    """Free-running rollout at stride h, scored at the arm's own grid points.

    This replaces the nsub trick: instead of asking every arm to step h/nsub
    inside a fixed interval (which silently scores arms at different physical
    rates), each arm advances at ITS OWN h and the reference is subsampled to
    the same instants.  Every arm therefore covers the same physical horizon
    and is compared with the same trajectory.
    """
    idx = coarse_idx(Xte.shape[1], stride_f)
    x = Xte[:, 0]
    xs = [x]
    for _ in range(len(idx) - 1):
        x = model.step(x, h, prior)
        xs.append(x)
    pred = torch.stack(xs, 1)
    ref = Xte[:, idx]
    num = (pred[:, 1:] - ref[:, 1:]).pow(2).sum(-1).sqrt()
    den = ref[:, 1:].pow(2).sum(-1).sqrt().clamp_min(1e-12)
    return float((num / den).mean())


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    exps = args[0].split(",") if args else ["exp1", "exp2", "exp3", "exp4"]
    quick = "--quick" in sys.argv
    steps = 1000 if quick else 3000
    batch = 256

    rows = []
    for exp in exps:
        dt = {"exp1": 0.05, "exp2": 0.01, "exp3": 0.05, "exp4": 0.02}[exp]
        sim0, mk, scale, Xtr, Xte, fine = build(exp, dt)
        scale_t = torch.tensor(scale)
        # every substep size the schemes can request is dt/i, i <= 12
        prior = PriorFamily(mk, taus=sorted({dt / i for i in range(1, 13)}))
        dim = len(scale)
        print(f"\n=== {exp}  dt={dt}  fine=1/{fine}  train={tuple(Xtr.shape)}  "
              f"test={tuple(Xte.shape)}", flush=True)
        print(f"{'scheme':13s} {'prior/net':>9s} {'1step':>10s} {'rollout':>11s} "
              f"{'vs add':>7s} {'sec':>6s}", flush=True)

        recs = []
        for name, order, mode, nsub in SCHEMES:
            t0 = time.time()
            set_seed(1000 + order * 10 + (1 if mode == "field" else 0) + nsub)
            model = make_model(order, mode, dim, scale_t)
            h = dt / nsub                      # the stride this arm deploys at
            stride_f = fine // nsub            # ... expressed on the fine grid
            # Train at the RATE the scheme will actually deploy at.  Feeding a
            # dt-spanning target to a scheme that can only advance dt/nsub is an
            # inconsistency that made the budget-matched additive controls fail
            # to learn at all (one-step error ~1.0 = no better than predicting
            # zero).  The fine reference grid removes it: every arm trains and is
            # scored on its own stride, then both are subsampled to the same
            # physical instants for the rollout comparison.
            train_one_step(model, prior, Xtr, h, steps=steps, lr=2e-3,
                           batch=batch, seed=7, stride=stride_f)
            os_ = one_step_score(model, prior, Xte, h, stride_f)
            r1 = eval_stride(model, prior, Xte, h, stride_f)
            pc, nc = cost_of(order, nsub, mode)
            recs.append(dict(exp=exp, scheme=name, order=order, nsub=nsub,
                             h=h, stride_fine=stride_f, prior_calls=pc,
                             net_calls=nc, total_calls=pc + nc,
                             one_step=os_, rollout=r1,
                             seconds=time.time() - t0))

        # Matching is by PRIOR calls only.  The additive control with the same
        # prior budget does more network work (additive-B6: 6 net calls vs
        # Psi4: 3), so the ratio is a prior-call-matched comparison, not a
        # total-compute-matched one.  Both names are written so old summaries
        # still load, but new text must use the explicit name.
        add_by_cost = {r["prior_calls"]: r["rollout"] for r in recs if r["order"] == 0}
        for r in recs:
            base = add_by_cost.get(r["prior_calls"])
            ratio = None if base is None or r["order"] == 0 else r["rollout"] / base
            r["ratio_vs_prior_call_matched_additive"] = ratio
            r["ratio_vs_budget_matched_additive"] = ratio
        rows.extend(recs)
        for r in recs:
            ratio = r["ratio_vs_prior_call_matched_additive"]
            rs = "   --  " if ratio is None else f"{ratio:6.2f}"
            print(f"{r['scheme']:13s} {r['prior_calls']:4d}/{r['net_calls']:<4d} "
                  f"{r['one_step']:10.3e} {r['rollout']:11.3e} {rs} "
                  f"{r['seconds']:6.1f}", flush=True)
        # Frozen prior alone, at its NATIVE step dt.  The old code stepped the
        # dt-solver H*fine times and then subsampled by `fine`, i.e. it actually
        # integrated 12x past the reference horizon.  The native-dt rollout and
        # the coarse subsample of Xte have the same physical time stamps.
        p = sim0.rollout(Xte[:, 0], H + 1)
        ref = Xte[:, ::fine]
        fp = float(rel_l2(p[:, 1:], ref[:, 1:]))
        print(f"{'frozen prior':13s} {1:4d}/{0:<4d} {'':>10s} {fp:11.3e}",
              flush=True)
        for r in recs:
            r["frozen_prior_rollout"] = fp

    out = os.path.join(RES, "exp20_alternating.json")
    # MERGE, do not overwrite: each system is run separately so an interruption
    # loses at most the system in flight.  Overwriting meant a re-run of one
    # system silently deleted the others' records.
    old = []
    if os.path.exists(out):
        try:
            with open(out, encoding="utf-8") as f:
                old = json.load(f)
        except (json.JSONDecodeError, OSError):
            old = []
    keep = [r for r in old if r.get("exp") not in {x["exp"] for x in rows}]
    merged = keep + rows
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    print("\n[done]", out, f"({len(merged)} records)")


if __name__ == "__main__":
    main()
