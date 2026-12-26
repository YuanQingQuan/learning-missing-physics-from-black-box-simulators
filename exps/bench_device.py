"""Honest CPU-vs-GPU timing for the actual workloads in this project.

Run:  python exps/bench_device.py
Reports per-step and per-training-epoch times on both devices so the GPU is
adopted where it pays, not everywhere by assumption.
"""
import os, sys, time
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))


def timeit(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def bench(device):
    torch.set_default_device(device)
    from dmech.pde import SpectralNS2D
    from dmech.pdeconv import SpectralCorrector, EulerFluxCorrector
    import exp7_euler1d as E
    out = {}
    for n in (64, 128):
        s = SpectralNS2D(n=n, nu=1e-2, dt=0.05, viscous_only=False)
        w = torch.randn(8, n, n)
        out[f"NS2D {n}^2 batch8 step"] = timeit(lambda: s.step(w), n=30)
        g = SpectralCorrector(n, width=24, depth=3, out_scale=0.05, band="high")
        out[f"SpectralCorrector {n}^2 batch8 fwd"] = timeit(lambda: g(w), n=30)
    n = 128
    dx, dt = 1.0 / n, 3.49e-4
    tvd = E.FixedDtTVD(n, dx, dt)
    U = torch.rand(64, n, 3) * 0.5 + torch.tensor([1.0, 0.0, 2.0])
    out["Euler TVD 128 batch64 step"] = timeit(lambda: tvd(U), n=30)
    g = EulerFluxCorrector(width=32, depth=4, rel=0.05)
    out["EulerFluxCorrector 128 batch64 fwd"] = timeit(lambda: g(U), n=30)
    torch.set_default_device("cpu")
    return out


if __name__ == "__main__":
    rows = {}
    rows["cpu"] = bench("cpu")
    if torch.cuda.is_available():
        from dmech.device import enable_gpu
        enable_gpu()
        rows["cuda"] = bench("cuda")
    keys = list(rows["cpu"])
    print(f"{'workload':40s} {'cpu ms':>10s} " + (f"{'cuda ms':>10s} {'speedup':>9s}" if "cuda" in rows else ""))
    for k in keys:
        c = rows["cpu"][k]
        if "cuda" in rows:
            d = rows["cuda"][k]
            print(f"{k:40s} {c:10.3f} {d:10.3f} {c/d:8.2f}x")
        else:
            print(f"{k:40s} {c:10.3f}")
