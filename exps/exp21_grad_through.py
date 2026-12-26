"""Exp 21: intrusive differentiable-solver upper bound vs black-box rollout learning.

Question
--------
The main method deliberately treats the frozen prior as a non-differentiable
oracle (``grad_through=False``).  Solver-in-the-loop and indirect-correction
methods assume the opposite: the prior propagator itself is differentiable.
This experiment isolates the value of that extra information by changing
*only* ``TrainConfig.grad_through`` while holding fixed:

    system, train/test trajectories, network architecture, initialisation,
    horizon curriculum, optimiser, batch sequence seed, evaluation horizon.

Systems
-------
* ODE: damped pendulum with the undamped pendulum as frozen prior (exp1 setup).
* PDE: KdV soliton with the linear advection solver as frozen prior (exp15 setup).

Important interpretation note: the KdV arm retains the published method's
``detach_every=10`` truncation in BOTH arms.  It is therefore a matched
intrusive-gradient control, not an untruncated full-backpropagation oracle;
the untruncated 200-step spectral rollout is not a cheap control and is not
claimed here.

Run as driver:
    python exps/exp21_grad_through.py --seeds 0,1,2 --workers 6

Resume-safe: each (system, seed, grad_through) cell is written independently.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

RES = os.path.join(ROOT, "results")
CELLS = os.path.join(RES, "exp21cells")
PY = sys.executable


def cell_name(system, seed, grad_through):
    return f"{system}_s{seed}_{'grad' if grad_through else 'blackbox'}"


def run_pendulum(seed, grad_through, quick=False):
    torch.set_num_threads(1)
    from dmech.core import (MLP, TrainConfig, eval_base, eval_rollout, rel_l2,
                            set_seed, train_corrector, curriculum)
    from dmech.protocol import arm_seed
    from dmech.systems import make_pendulum, reference_trajectory

    dt = 0.05
    _, sim, f_np = make_pendulum(dt)
    rng = np.random.default_rng(seed)
    x0 = rng.uniform([-2.5, -3.0], [2.5, 3.0], size=(24, 2))
    Xtr = reference_trajectory(f_np, x0, dt, 600)
    x0te = rng.uniform([-2.5, -3.0], [2.5, 3.0], size=(16, 2))
    Xte = reference_trajectory(f_np, x0te, dt, 200)

    # Same construction/training seed in both arms: the ONLY intended contrast
    # is whether the prior Jacobian participates in backpropagation.
    set_seed(arm_seed(seed, "exp21-pendulum"))
    g = MLP(2, 2, width=64, depth=2, in_scale=torch.tensor([2.0, 4.0]))
    cfg = TrainConfig(horizons=curriculum(200),
                      epochs_per_stage=40 if quick else 120,
                      lr=3e-3, batch=48, grad_through=grad_through)
    t0 = time.time()
    train_corrector(sim, g, Xtr, dt=dt, cfg=cfg,
                    seed=arm_seed(seed, "exp21-pendulum"))
    H = 200
    p_base = eval_base(sim, Xte[:, 0], H)
    p_ours = eval_rollout(sim.step, g, Xte[:, 0], H, dt)
    return dict(system="pendulum", seed=seed, grad_through=grad_through,
                H=H, rel_l2_base=float(rel_l2(p_base[:, 1:], Xte[:, 1:])),
                rel_l2=float(rel_l2(p_ours[:, 1:], Xte[:, 1:])),
                train_secs=round(time.time() - t0, 1),
                protocol="matched init/batches; only grad_through differs")


def _kdv_model():
    from dmech.core import BoundedCorrector
    from dmech.pdeconv import PDECorrector

    inner = BoundedCorrector(PDECorrector(channels=1, width=32, depth=3,
                                          out_scale=1.0, dim=1, kernel=5),
                             amplitude=1.0)

    class Wrap(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x.unsqueeze(-1))[..., 0]

    return Wrap(inner)


def run_kdv(seed, grad_through, quick=False):
    torch.set_num_threads(1)
    from dmech.core import (FrozenSim, TrainConfig, eval_rollout, rel_l2,
                            set_seed, train_corrector, curriculum)
    from dmech.protocol import arm_seed
    from exps.exp15_kdv import LinearBase, gen_ref, N

    cache = os.path.join(ROOT, "data", f"kdv_ref_N{N}_s{seed}.npz")
    if os.path.exists(cache):
        Xref = torch.tensor(np.load(cache)["X"])
    else:
        Xref = gen_ref(seed)
        np.savez_compressed(cache, X=Xref.detach().cpu().numpy())
    half = Xref.shape[1] // 2
    Xtr = Xref[:, :half]
    Xte = Xref[:, half:half + 201]
    x0 = Xte[:, 0]
    H = 200

    base = LinearBase()
    sim = FrozenSim(base.step, "linear-advection")
    set_seed(arm_seed(seed, "exp21-kdv"))
    g = _kdv_model()
    cfg = TrainConfig(horizons=curriculum(H, base=(1, 5, 20, 50, 100)),
                      epochs_per_stage=12 if quick else 30,
                      lr=1e-3, batch=8, mode="map", clip=20.0,
                      detach_every=10, grad_through=grad_through)
    t0 = time.time()
    train_corrector(sim, g, Xtr, dt=1.0, cfg=cfg,
                    seed=arm_seed(seed, "exp21-kdv"))
    p_base = sim.rollout(x0, H + 1)
    p_ours = eval_rollout(sim.step, g, x0, H, mode="map")
    return dict(system="kdv", seed=seed, grad_through=grad_through,
                H=H, rel_l2_base=float(rel_l2(p_base[:, 1:], Xte[:, 1:])),
                rel_l2=float(rel_l2(p_ours[:, 1:], Xte[:, 1:])),
                train_secs=round(time.time() - t0, 1),
                protocol="matched init/batches; detach_every=10 in both arms")


def worker(system, seed, grad_through, quick, gpu, out):
    if gpu:
        from dmech.device import enable_gpu
        enable_gpu(verbose=True)
    else:
        torch.set_num_threads(1)
    fn = run_pendulum if system == "pendulum" else run_kdv
    row = fn(seed, grad_through, quick)
    row["gpu"] = bool(gpu)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([row], f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    print("[exp21-worker] " + json.dumps(row, ensure_ascii=False), flush=True)


def launch(job, quick, gpu, timeout=7200):
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"
    name = cell_name(job["system"], job["seed"], job["grad"])
    out = os.path.join(CELLS, name + ".json")
    if os.path.exists(out):
        return dict(name=name, rc=0, secs=0.0, skipped=True)
    log = out.replace(".json", ".log")
    os.makedirs(CELLS, exist_ok=True)
    cmd = [PY, os.path.abspath(__file__), "--worker", job["system"], str(job["seed"]),
           "--out", out]
    if job["grad"]:
        cmd.append("--grad")
    if quick:
        cmd.append("--quick")
    if gpu:
        cmd.append("--gpu")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             env=env, cwd=ROOT, timeout=timeout)
    return dict(name=name, rc=rc, secs=round(time.time() - t0, 1), skipped=False)


def collect(seeds):
    rows = []
    missing = []
    for system in ("pendulum", "kdv"):
        for seed in seeds:
            for grad in (False, True):
                name = cell_name(system, seed, grad)
                p = os.path.join(CELLS, name + ".json")
                if not os.path.exists(p):
                    missing.append(name)
                    continue
                with open(p, encoding="utf-8") as f:
                    rows.extend(json.load(f))
    if missing:
        raise RuntimeError("missing exp21 cells: " + ", ".join(missing))
    out = os.path.join(RES, "exp21_grad_through.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[exp21] collected {len(rows)} rows -> {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("SYSTEM", "SEED"))
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.worker:
        if not args.out:
            raise ValueError("--worker requires --out")
        worker(args.worker[0], int(args.worker[1]), args.grad,
               args.quick, args.gpu, args.out)
        return

    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [dict(system=system, seed=seed, grad=grad)
            for system in ("pendulum", "kdv")
            for seed in seeds for grad in (False, True)]
    print(f"[exp21] {len(jobs)} cells, {args.workers} workers", flush=True)
    t0 = time.time()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(launch, job, args.quick, args.gpu): job for job in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r["rc"] != 0:
                failures.append(r)
            print(f"  [{i:>2}/{len(jobs)}] {r['name']} rc={r['rc']} "
                  f"{r['secs']:>5.0f}s" + (" (cached)" if r["skipped"] else ""), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} exp21 cells failed: {failures}")
    print(f"[exp21] all cells done in {(time.time() - t0) / 60:.1f} min", flush=True)
    collect(seeds)


if __name__ == "__main__":
    main()
