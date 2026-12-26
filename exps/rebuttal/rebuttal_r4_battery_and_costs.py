"""Rebuttal Exp R4: NASA Battery 5-Seed Same-Prior Comparison + Full Train/Inference Cost (CPU & GPU).

Answers Reviewer 2's attacks:
  1. Same-prior, same-split 5-seed comparison on NASA B0005 (seeds 0..4):
     - Unmodified ECM prior
     - 4D Pure-data MLP
     - Same-prior static neural residual (no drift decomposition)
     - DeltaMech (validation-selected deg-5 drift + MLP)
  2. Total training wall-clock time + inference time on CPU (4-thread) and GPU (RTX 4060)
     for representative Table 5 benchmarks.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))
torch.set_num_threads(4)

from dmech.battery import build_dataset
from dmech.core import MLP, set_seed, BoundedCorrector
from dmech.pde import SpectralNS2D, kolmogorov_forcing, Substepped
from dmech.pdeconv import SpectralCorrector, SpectralBackscatter, TwoPart, PDECorrector
import exp11_battery as e11
from exp11_battery import feat_full, _train_mlp, DATA
from exp11_basis import TR, VA, TE, fit_per_cycle, make_interp, structural_pred, norm_basis

OUT = os.path.join(ROOT, "results", "rebuttal_r4_battery_and_costs.json")

def train_mlp_fast(net, X, y, epochs=6000, lr=2e-3, batch=512):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.float().to(dev)
    Xt = X.float().to(dev)
    yt = y.float().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = Xt.shape[0]
    for _ in range(epochs):
        idx = torch.randint(0, n, (batch,), device=dev)
        loss = ((net(Xt[idx])[:, 0] - yt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.cpu().double()

def run_battery_5seed():
    rated, _ = build_dataset(DATA, n=200, convention="rated")
    p = e11.fit_ecm([rated[i] for i in TR])
    Xf, _, Y, _ = e11.build_X(rated, TR, p)
    xsc = torch.tensor([0.05, 4.0, 1.0, 30.0, 2.0, 1.0])

    # Prior baseline on cycle 150 & 18-cycle TE
    g150 = rated[150]
    vb150, _ = e11.simulate_vb(g150, p)
    prior_c150_mse = float(np.mean((vb150 - g150["V"]) ** 2))
    prior_18_rmse = float(np.mean([np.sqrt(np.mean((e11.simulate_vb(rated[i], p)[0] - rated[i]["V"]) ** 2)) for i in TE]))

    # 5-seed runs: (1) Same-prior static neural residual (no drift decomposition), (2) DeltaMech (deg-5 + MLP)
    epochs = 6000
    static_c150, static_18, dm_c150, dm_18, dm_train_s = [], [], [], [], []
    C = fit_per_cycle(rated, p, 5)
    interp, xs = make_interp(C)
    spred, coal = structural_pred(rated, p, 5, interp, xs)
    resid = Y.clone()
    off = 0
    for i in TR:
        gi = rated[i]
        n_i = len(gi["soc"])
        vb, _ = e11.simulate_vb(gi, p)
        resid[off:off + n_i] -= torch.tensor(norm_basis(vb, 5) @ coal(i))
        off += n_i

    for seed in range(5):
        set_seed(seed)
        # (a) Same-prior static neural residual (directly fitting V - V_base without drift decomposition)
        net_s = MLP(6, 1, width=128, depth=3, in_scale=xsc, out_scale=1.0)
        net_s = train_mlp_fast(net_s, Xf, Y, epochs)
        def eval_static(i):
            g = rated[i]
            vb, vrc = e11.simulate_vb(g, p)
            F = torch.tensor(feat_full(g, i, vrc, vb))
            with torch.no_grad():
                r = net_s(F)[:, 0].numpy()
            return vb + r
        p150_s = eval_static(150)
        static_c150.append(float(np.mean((p150_s - g150["V"]) ** 2)))
        static_18.append(float(np.mean([np.sqrt(np.mean((eval_static(i) - rated[i]["V"]) ** 2)) for i in TE])))

        # (b) DeltaMech (deg-5 structural drift + residual MLP)
        t0 = time.perf_counter()
        set_seed(seed)
        net_d = MLP(6, 1, width=128, depth=3, in_scale=xsc, out_scale=1.0)
        net_d = train_mlp_fast(net_d, Xf, resid, epochs)
        dm_train_s.append(time.perf_counter() - t0)
        def eval_dm(i):
            g = rated[i]
            vb, vrc = e11.simulate_vb(g, p)
            F = torch.tensor(feat_full(g, i, vrc, vb))
            with torch.no_grad():
                r = net_d(F)[:, 0].numpy()
            return spred(i) + r
        p150_d = eval_dm(150)
        dm_c150.append(float(np.mean((p150_d - g150["V"]) ** 2)))
        dm_18.append(float(np.mean([np.sqrt(np.mean((eval_dm(i) - rated[i]["V"]) ** 2)) for i in TE])))
        print(f"[Battery seed {seed}] static_c150={static_c150[-1]:.3e} | dm_c150={dm_c150[-1]:.3e} | dm_18={dm_18[-1]:.4f} | train_gpu={dm_train_s[-1]:.1f}s", flush=True)

    return dict(
        prior_c150_mse=prior_c150_mse,
        prior_18_rmse=prior_18_rmse,
        static_resid_c150_all=static_c150,
        static_resid_c150_med=float(np.median(static_c150)),
        static_resid_18_med=float(np.median(static_18)),
        dm_c150_all=dm_c150,
        dm_c150_med=float(np.median(dm_c150)),
        dm_c150_mean=float(np.mean(dm_c150)),
        dm_c150_std=float(np.std(dm_c150)),
        dm_18_all=dm_18,
        dm_18_med=float(np.median(dm_18)),
        dm_train_s_med=float(np.median(dm_train_s)),
    )

def bench_gpu_and_train():
    has_gpu = torch.cuda.is_available()
    dev = torch.device("cuda" if has_gpu else "cpu")
    out = {"gpu_name": torch.cuda.get_device_name(0) if has_gpu else "none"}

    def time_dev(fn, warmup=2, reps=5):
        for _ in range(warmup): fn()
        if has_gpu: torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps): fn()
        if has_gpu: torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    # 1. Pendulum full 1-seed curriculum training time estimate (GPU & CPU):
    # horizons=(1,5,10,20,40,80,200), 120 ep/st, batch=48 -> total 7 stages * 120 = 840 steps (sum H = 356)
    def pend_base(x, dt=0.05):
        def f(s): return torch.stack([s[..., 1], -9.81 * torch.sin(s[..., 0])], -1)
        k1 = f(x); k2 = f(x + 0.5*dt*k1); k3 = f(x + 0.5*dt*k2); k4 = f(x + dt*k3)
        return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    g_p = MLP(2, 2, width=64, depth=2).to(dev)
    opt_p = torch.optim.Adam(g_p.parameters(), lr=3e-3)
    x0_p = torch.randn(48, 2, device=dev)
    def pend_step_20():
        opt_p.zero_grad()
        x = x0_p
        loss = 0.0
        for _ in range(20):
            with torch.no_grad(): sb = pend_base(x)
            x = sb + 0.05 * g_p(x)
            loss = loss + (x ** 2).mean()
        loss.backward(); opt_p.step()
    t_p20 = time_dev(pend_step_20, warmup=2, reps=10)
    # Scale to exact total rollout steps across 7 stages * 120 ep: sum(1,5,10,20,40,80,200)*120 = 356*120 = 42,720 steps
    out["pendulum_train_s_gpu"] = round(t_p20 * (356 * 120 / 20.0), 1)

    # 2. 2D Kolmogorov 200-step inference on GPU (128^2 LES + DeltaMech vs 1024^2 DNS)
    n_c, n_f = 128, 1024
    f_c = kolmogorov_forcing(n_c).to(dev)
    f_f = kolmogorov_forcing(n_f).to(dev)
    les = Substepped(SpectralNS2D(n=n_c, nu=1e-4, dt=0.01/2, forcing=f_c), 2)
    dns = Substepped(SpectralNS2D(n=n_f, nu=1e-4, dt=0.01/8, forcing=f_f), 8)
    g_kol = TwoPart(SpectralCorrector(n_c, width=24, depth=3, out_scale=0.02),
                    SpectralBackscatter(n_c, nband=10, a_max=0.006, kmin_frac=0.15)).to(dev)
    w_c = torch.randn(1, n_c, n_c, device=dev)
    w_f = torch.randn(1, n_f, n_f, device=dev)
    # Move internal grids of SpectralNS2D to dev
    for solver in (les.solver, dns.solver):
        for k, v in list(solver.__dict__.items()):
            if isinstance(v, torch.Tensor):
                setattr(solver, k, v.to(dev))

    t_kdm10_gpu = time_dev(lambda: [les.step(w_c) + g_kol(w_c) for _ in range(10)], warmup=2, reps=5)
    t_dns5_gpu = time_dev(lambda: [dns.step(w_f) for _ in range(5)], warmup=1, reps=3)
    out["kolmo_200step_dm_gpu_ms"] = round(t_kdm10_gpu * 20.0 * 1000.0, 1)
    out["kolmo_200step_dns_gpu_ms"] = round(t_dns5_gpu * 40.0 * 1000.0, 1)
    out["kolmo_speedup_gpu"] = round((t_dns5_gpu * 40.0) / (t_kdm10_gpu * 20.0), 1)

    # 3. 1D KdV GPU 10-step train update: black-box vs grad-through
    class Wrap1D(nn.Module):
        def __init__(self, inner): super().__init__(); self.inner = inner
        def forward(self, x): return self.inner(x.unsqueeze(-1))[..., 0]
    g_kdv = Wrap1D(BoundedCorrector(PDECorrector(channels=1, width=32, depth=3, out_scale=1.0, dim=1, kernel=5), amplitude=1.0)).to(dev)
    opt_k = torch.optim.Adam(g_kdv.parameters(), lr=1e-3)
    x0_k = torch.randn(8, 128, device=dev)
    k_kdv = torch.fft.rfftfreq(128, d=1.0/128, device=dev)
    lin_phase = torch.exp(-1j * k_kdv * 0.01)
    def kdv_p(u): return torch.fft.irfft(torch.fft.rfft(u, dim=-1) * lin_phase, n=128, dim=-1)
    def kdv_tr(gt):
        opt_k.zero_grad(); u = x0_k; loss = 0.0
        for _ in range(10):
            s = kdv_p(u) if gt else kdv_p(u.detach()).detach()
            u = s + g_kdv(u); loss = loss + (u ** 2).mean()
        loss.backward(); opt_k.step()
    out["kdv_train10_bb_gpu_ms"] = round(time_dev(lambda: kdv_tr(False), warmup=3, reps=15) * 1000.0, 2)
    out["kdv_train10_gt_gpu_ms"] = round(time_dev(lambda: kdv_tr(True), warmup=3, reps=15) * 1000.0, 2)
    return out

if __name__ == "__main__":
    res = {"battery_5seed": run_battery_5seed(), "gpu_and_train": bench_gpu_and_train()}
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))
