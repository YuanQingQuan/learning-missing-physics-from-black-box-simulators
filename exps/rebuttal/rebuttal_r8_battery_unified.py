"""Rebuttal Exp R8: Unified 5-Seed NASA Battery Benchmark with Exact exp11_battery Hyperparameters.

Eliminates the 3-seed vs 5-seed hyperparameter discrepancy caught in Round-2 review:
runs seeds 0..4 under the EXACT exp11_battery._train_mlp protocol
(float64, lr=3e-3, bs=2048, epochs=6000, CosineAnnealingLR) on GPU for speed,
comparing:
  - Unmodified 2-RC ECM prior
  - 4D Pure-data MLP
  - Same-prior static neural residual (no drift decomposition)
  - DeltaMech (validation-selected deg-5 structural drift + residual MLP)
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

from dmech.battery import build_dataset
from dmech.core import MLP, set_seed
import exp11_battery as e11
from exp11_battery import feat_full, feat_bb, DATA
from exp11_basis import TR, TE, fit_per_cycle, make_interp, structural_pred, norm_basis

OUT = os.path.join(ROOT, "results", "rebuttal_r8_battery_unified.json")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_mlp_exact_f64(net, X, T, epochs=6000, lr=3e-3, bs=2048):
    """Bit-faithful float64 hyperparameters matching exp11_battery._train_mlp."""
    net = net.double().to(DEV)
    Xt = X.double().to(DEV)
    Tt = T.double().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Tt)
    b = min(bs, n)
    for _ in range(epochs):
        idx = torch.randint(0, n, (b,), device=DEV)
        loss = ((net(Xt[idx])[:, 0] - Tt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.cpu().double()


def main():
    rated, _ = build_dataset(DATA, n=200, convention="rated")
    p = e11.fit_ecm([rated[i] for i in TR])
    Xf, Xb, Y, V = e11.build_X(rated, TR, p)
    xsc_f = torch.tensor([0.05, 4.0, 1.0, 30.0, 2.0, 1.0], dtype=torch.float64)
    xsc_b = torch.tensor([1.0, 30.0, 2.0, 1.0], dtype=torch.float64)

    g150 = rated[150]
    vb150, _ = e11.simulate_vb(g150, p)
    prior_c150 = float(np.mean((vb150 - g150["V"]) ** 2))
    prior_18 = float(np.mean([np.sqrt(np.mean((e11.simulate_vb(rated[i], p)[0] - rated[i]["V"]) ** 2)) for i in TE]))

    C = fit_per_cycle(rated, p, 5)
    interp, xs = make_interp(C)
    spred, coal = structural_pred(rated, p, 5, interp, xs)
    resid = Y.clone()
    off = 0
    for i in TR:
        gi = rated[i]
        n_i = len(gi["soc"])
        vb, _ = e11.simulate_vb(gi, p)
        resid[off:off + n_i] -= torch.tensor(norm_basis(vb, 5) @ coal(i), dtype=torch.float64)
        off += n_i

    bb_c150, bb_18 = [], []
    st_c150, st_18 = [], []
    dm_c150, dm_18, dm_t = [], [], []

    for seed in range(5):
        # 1. 4D Pure-data MLP
        set_seed(seed)
        net_b = MLP(4, 1, width=128, depth=3, in_scale=xsc_b, out_scale=1.0, zero_init=False)
        net_b = train_mlp_exact_f64(net_b, Xb, V)
        def eval_b(i):
            F = torch.tensor(feat_bb(rated[i], i), dtype=torch.float64)
            with torch.no_grad(): return net_b(F)[:, 0].numpy()
        bb_c150.append(float(np.mean((eval_b(150) - g150["V"]) ** 2)))
        bb_18.append(float(np.mean([np.sqrt(np.mean((eval_b(i) - rated[i]["V"]) ** 2)) for i in TE])))

        # 2. Same-prior static neural residual
        set_seed(seed)
        net_s = MLP(6, 1, width=128, depth=3, in_scale=xsc_f, out_scale=1.0)
        net_s = train_mlp_exact_f64(net_s, Xf, Y)
        def eval_s(i):
            g = rated[i]; vb, vrc = e11.simulate_vb(g, p)
            F = torch.tensor(feat_full(g, i, vrc, vb), dtype=torch.float64)
            with torch.no_grad(): return vb + net_s(F)[:, 0].numpy()
        st_c150.append(float(np.mean((eval_s(150) - g150["V"]) ** 2)))
        st_18.append(float(np.mean([np.sqrt(np.mean((eval_s(i) - rated[i]["V"]) ** 2)) for i in TE])))

        # 3. DeltaMech (deg-5 + MLP)
        t0 = time.perf_counter()
        set_seed(seed)
        net_d = MLP(6, 1, width=128, depth=3, in_scale=xsc_f, out_scale=1.0)
        net_d = train_mlp_exact_f64(net_d, Xf, resid)
        dm_t.append(time.perf_counter() - t0)
        def eval_d(i):
            g = rated[i]; vb, vrc = e11.simulate_vb(g, p)
            F = torch.tensor(feat_full(g, i, vrc, vb), dtype=torch.float64)
            with torch.no_grad(): return spred(i) + net_d(F)[:, 0].numpy()
        dm_c150.append(float(np.mean((eval_d(150) - g150["V"]) ** 2)))
        dm_18.append(float(np.mean([np.sqrt(np.mean((eval_d(i) - rated[i]["V"]) ** 2)) for i in TE])))
        print(f"[Seed {seed}] bb={bb_c150[-1]:.3e} | static={st_c150[-1]:.3e} | dm={dm_c150[-1]:.3e} (18cyc={dm_18[-1]:.4f}, {dm_t[-1]:.1f}s)", flush=True)

    res = dict(
        protocol="float64, lr=3e-3, bs=2048, epochs=6000, CosineAnnealingLR (identical to exp11_battery._train_mlp)",
        prior_c150=prior_c150, prior_18=prior_18,
        pure_bb_c150_all=bb_c150, pure_bb_c150_med=float(np.median(bb_c150)), pure_bb_18_med=float(np.median(bb_18)),
        static_c150_all=st_c150, static_c150_med=float(np.median(st_c150)), static_18_med=float(np.median(st_18)),
        dm_c150_all=dm_c150, dm_c150_med=float(np.median(dm_c150)),
        dm_c150_mean=float(np.mean(dm_c150)), dm_c150_std=float(np.std(dm_c150)),
        dm_18_all=dm_18, dm_18_med=float(np.median(dm_18)),
        dm_train_s_med=float(np.median(dm_t)),
    )
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
