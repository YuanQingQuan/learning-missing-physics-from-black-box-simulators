"""Exp 11: NASA PCoE B0005 lithium-ion ageing.  (v2, see PLAN section 2.1)

Changes vs v1
-------------
* The "purely data-driven" baseline no longer receives Vb / Vrc.  v1 fed the
  frozen ECM's own output (Vb) and its RC branch voltage (Vrc) into the
  baseline, so the baseline was a grey box, not a black box -- it had exactly
  the same 6 inputs and the same MLP as the DeltaMech corrector and differed
  only in the regression target.  A leaky variant is kept as ``bb_leak`` so
  the size of that advantage can be reported instead of hidden.
* Frozen prior upgraded: monotone OCV (non-negative-slope hat basis, solved as
  a bounded LSQ) + 2-RC.  The monotone constraint is a physical certificate
  (OCV must increase with SoC), not a regulariser.
* R0 is *not* separately identifiable here: the discharge current is nearly
  constant, so R0*I is collinear with the OCV offset.  It is absorbed into the
  OCV constant and reported as such rather than quoted as a fitted value.

Frozen prior : Thevenin 2-RC equivalent circuit, calibrated on cycles 0-133 only.
Correction   : a state- and ageing-dependent voltage defect learned from the
               training cycles; the ageing coordinate is the cycle index (known
               a priori), NOT the measured capacity of the test cycle, so the
               test is a genuine extrapolation into later life.
Protocol     : train 0-133 / val 134-149 / test 150-167, recursive discharge
               simulation driven by the measured current profile.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
from scipy.optimize import lsq_linear

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import MLP, set_seed
from dmech.battery import build_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "B0005.mat")
N_CYCLE_TOTAL = 168
K_NODES = 20
R0_ABSORBED = 0.05          # reported, not fitted -- see module docstring


def _hat(s, K=K_NODES):
    """Piecewise-linear hat basis on the SoC interval; columns sum to one."""
    nodes = np.linspace(0.0, 1.0, K)
    i = np.clip(np.searchsorted(nodes, s, side="right") - 1, 0, K - 2)
    t = np.clip((s - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)
    B = np.zeros((len(s), K))
    ar = np.arange(len(s))
    B[ar, i] = 1.0 - t
    B[ar, i + 1] += t
    return B


def _ocv_nodes(soc, target, K=K_NODES):
    """Monotone OCV: c_j = c0 + sum_{i<j} d_i with d >= 0.

    OCV = sum_j B_j c_j = c0 + sum_i d_i * (sum_{j>i} B_j), so the whole model
    is linear in (c0, d) with d >= 0 and a bounded LSQ solves it exactly.
    """
    B = _hat(soc, K)
    C = np.stack([B[:, i + 1:].sum(1) for i in range(K - 1)], 1)
    A = np.concatenate([np.ones((len(soc), 1)), C], 1)
    # Physical bounds kill a gauge ill-conditioning: with d>=0 only, the tail-sum
    # columns of C become collinear where the training SoC coverage is thin, and
    # lsq_linear returns a vertex with c0 ~ -1e10 cancelled by huge d (train MSE
    # stays tiny because the cancellation holds on the training grid, but the
    # OCV explodes off-grid -- fatal for cross-cell transfer).  OCV of a Li-ion
    # cell lies in [0,5] V and the per-interval rise is bounded; these are
    # physical certificates, not regularisers tuned to data.
    lb = np.concatenate([[0.0], np.zeros(K - 1)])
    ub = np.concatenate([[5.0], np.full(K - 1, 1.0)])
    sol = lsq_linear(A, target, bounds=(lb, ub), tol=1e-12).x
    return sol[0] + np.concatenate([[0.0], np.cumsum(sol[1:])])


def ocv(soc, c, K=K_NODES):
    return _hat(soc, K) @ c


def simulate_2rc(g, R1, C1, R2, C2):
    Q, I = g["Q"], g["I"]
    tau1, tau2 = R1 * C1, R2 * C2
    v1 = np.zeros(len(Q)); v2 = np.zeros(len(Q))
    for k in range(1, len(Q)):
        dt = 3600.0 * (Q[k] - Q[k - 1]) / max(abs(I[k]), 1e-6)
        a1 = np.exp(-dt / tau1); a2 = np.exp(-dt / tau2)
        v1[k] = a1 * v1[k - 1] + (1 - a1) * (-I[k]) * R1
        v2[k] = a2 * v2[k - 1] + (1 - a2) * (-I[k]) * R2
    return v1 + v2


def _fit_for(train, R1, C1, R2, C2, K=K_NODES):
    vrc = np.concatenate([simulate_2rc(g, R1, C1, R2, C2) for g in train])
    SOC = np.concatenate([g["soc"] for g in train])
    V = np.concatenate([g["V"] for g in train])
    c = _ocv_nodes(SOC, V + vrc, K)
    mse = float(np.mean((ocv(SOC, c, K) - vrc - V) ** 2))
    return mse, c


def fit_ecm(train, K=K_NODES):
    # coarse screen on 40 cycles: screening on 15 under-fits the RC branch and
    # the full-set MSE came out an order of magnitude worse than the screen.
    coarse = train[:min(40, len(train))]
    best = None
    for R1 in (0.004, 0.01, 0.02, 0.04):
        for C1 in (150.0, 500.0, 1500.0, 4000.0):
            for R2 in (0.006, 0.02, 0.06):
                for C2 in (3000.0, 12000.0, 48000.0):
                    e, _ = _fit_for(coarse, R1, C1, R2, C2, K)
                    if best is None or e < best[0]:
                        best = (e, R1, C1, R2, C2)
    _, R1, C1, R2, C2 = best
    e_full, c = _fit_for(train, R1, C1, R2, C2, K)
    return dict(R1=R1, C1=C1, R2=R2, C2=C2, R0=R0_ABSORBED,
                train_mse=e_full, train_mse_coarse=best[0], ocv_nodes=c.tolist())


def simulate_vb(g, p, K=K_NODES):
    c = np.asarray(p["ocv_nodes"])
    vrc = simulate_2rc(g, p["R1"], p["C1"], p["R2"], p["C2"])
    return ocv(g["soc"], c, K) - vrc, vrc


def feat_full(g, idx, vrc, Vb):
    """DeltaMech corrector inputs: it may see the frozen prior's output."""
    n = len(g["soc"])
    return np.stack([vrc, Vb, g["soc"], g["T"], g["I"],
                     np.full(n, idx / N_CYCLE_TOTAL)], -1)


def feat_bb(g, idx):
    """True black-box baseline inputs: measurements + known cycle index only."""
    n = len(g["soc"])
    return np.stack([g["soc"], g["T"], g["I"],
                     np.full(n, idx / N_CYCLE_TOTAL)], -1)


def build_X(dataset, idxs, p):
    Xf, Xb, Y, V = [], [], [], []
    for i in idxs:
        g = dataset[i]
        vb, vrc = simulate_vb(g, p)
        Xf.append(feat_full(g, i, vrc, vb)); Xb.append(feat_bb(g, i))
        Y.append(g["V"] - vb); V.append(g["V"])
    return (torch.tensor(np.concatenate(Xf)), torch.tensor(np.concatenate(Xb)),
            torch.tensor(np.concatenate(Y)), torch.tensor(np.concatenate(V)))


def _train_mlp(net, X, T, epochs, lr=3e-3, bs=2048):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss = torch.tensor(0.0)
    for _ in range(epochs):
        idx = torch.randint(0, len(T), (min(bs, len(T)),))
        loss = ((net(X[idx])[:, 0] - T[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return float(loss.detach().sqrt())


def run(seed=0, n=200, quick=False):
    set_seed(seed)
    rated, q0 = build_dataset(DATA, n=n, convention="rated")
    tr_idx, va_idx, te_idx = list(range(0, 134)), list(range(134, 150)), list(range(150, 168))
    p = fit_ecm([rated[i] for i in tr_idx])
    print("ECM", {k: v for k, v in p.items() if k != "ocv_nodes"}, flush=True)

    Xf, Xb, Y, V = build_X(rated, tr_idx, p)
    xsc_f = torch.tensor([0.05, 4.0, 1.0, 30.0, 2.0, 1.0])
    xsc_b = torch.tensor([1.0, 30.0, 2.0, 1.0])
    epochs = 1500 if quick else 6000

    net = MLP(6, 1, width=128, depth=3, in_scale=xsc_f, out_scale=1.0)
    r_def = _train_mlp(net, Xf, Y, epochs)
    bb = MLP(4, 1, width=128, depth=3, in_scale=xsc_b, out_scale=1.0, zero_init=False)
    r_bb = _train_mlp(bb, Xb, V, epochs)
    bb_leak = MLP(6, 1, width=128, depth=3, in_scale=xsc_f, out_scale=1.0, zero_init=False)
    r_leak = _train_mlp(bb_leak, Xf, V, epochs)
    print(f"train rmse  defect={r_def:.4f} bb={r_bb:.4f} bb_leak={r_leak:.4f}"
          f"  (defect std {float(Y.std()):.4f})", flush=True)

    def predict(i):
        g = rated[i]
        vb, vrc = simulate_vb(g, p)
        F = torch.tensor(feat_full(g, i, vrc, vb))
        B = torch.tensor(feat_bb(g, i))
        with torch.no_grad():
            return vb, vb + net(F)[:, 0].numpy(), bb(B)[:, 0].numpy(), bb_leak(F)[:, 0].numpy()

    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    def table(idxs):
        rows = []
        for i in idxs:
            vb, vo, vd, vl = predict(i)
            rows.append(dict(cycle=i, base=rmse(vb, rated[i]["V"]), ours=rmse(vo, rated[i]["V"]),
                             bb=rmse(vd, rated[i]["V"]), bb_leak=rmse(vl, rated[i]["V"]),
                             ours_mae=float(np.mean(np.abs(vo[:199] - rated[i]["V"][:199])))))
        return rows

    rows, vrows = table(te_idx), table(va_idx)
    res = dict(seed=seed, n_cycles=len(rated), q0=float(q0), convention="rated",
               ecm={k: v for k, v in p.items() if k != "ocv_nodes"},
               protocol=dict(train=[tr_idx[0], tr_idx[-1]], val=[va_idx[0], va_idx[-1]],
                             test=[te_idx[0], te_idx[-1]],
                             bb_inputs=["soc", "T", "I", "cycle_fraction"],
                             bb_leak_inputs=["Vrc", "Vb", "soc", "T", "I", "cycle_fraction"],
                             r0_note="R0 collinear with OCV offset (constant current); absorbed"),
               mean_base=float(np.mean([r["base"] for r in rows])),
               mean_bb=float(np.mean([r["bb"] for r in rows])),
               mean_bb_leak=float(np.mean([r["bb_leak"] for r in rows])),
               mean_ours=float(np.mean([r["ours"] for r in rows])),
               mean_ours_mae=float(np.mean([r["ours_mae"] for r in rows])),
               val_mean_base=float(np.mean([r["base"] for r in vrows])),
               val_mean_bb=float(np.mean([r["bb"] for r in vrows])),
               val_mean_bb_leak=float(np.mean([r["bb_leak"] for r in vrows])),
               val_mean_ours=float(np.mean([r["ours"] for r in vrows])),
               wins=int(sum(r["ours"] < r["base"] for r in rows)),
               wins_vs_bb=int(sum(r["ours"] < r["bb"] for r in rows)),
               wins_vs_bb_leak=int(sum(r["ours"] < r["bb_leak"] for r in rows)),
               rows=rows, val_rows=vrows)

    # Diagnostic (NOT a method): if each test cycle got its own OCV curve fitted
    # on that cycle, how low could the ECM go?  This separates "the prior is
    # too rigid" from "the prior cannot follow ageing", and is labelled oracle
    # wherever it is reported.
    orc = []
    for i in te_idx:
        g = rated[i]
        vrc = simulate_2rc(g, p["R1"], p["C1"], p["R2"], p["C2"])
        c_i = _ocv_nodes(g["soc"], g["V"] + vrc, K_NODES)
        orc.append(float(np.sqrt(np.mean((ocv(g["soc"], c_i, K_NODES) - vrc - g["V"]) ** 2))))
    res["oracle_ocv_rmse"] = float(np.mean(orc))

    vb, vo, vd, vl = predict(150)
    res["cycle150_mse_rated"] = dict(base=float(np.mean((vb - rated[150]["V"]) ** 2)),
                                     bb=float(np.mean((vd - rated[150]["V"]) ** 2)),
                                     bb_leak=float(np.mean((vl - rated[150]["V"]) ** 2)),
                                     ours=float(np.mean((vo - rated[150]["V"]) ** 2)))
    np.savez(os.path.join(ROOT, "results", f"exp11_cycle150_s{seed}.npz"),
             soc=rated[150]["soc"], V=rated[150]["V"], base=vb, ours=vo, bb=vd, bb_leak=vl)
    # ageing hypothesis: how the learned defect depends on the ageing coordinate
    with torch.no_grad():
        grid, grid_bb = [], []
        for cf in np.linspace(0, 1, 11):
            g = rated[150]
            vb, vrc = simulate_vb(g, p)
            F = torch.tensor(feat_full(g, 150, vrc, vb)); F[:, 5] = float(cf)
            B = torch.tensor(feat_bb(g, 150)); B[:, 3] = float(cf)
            grid.append(float(net(F)[:, 0].mean())); grid_bb.append(float(bb(B)[:, 0].mean()))
    res["defect_vs_cycle_fraction"] = grid
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    sd = [int(a.split("=")[1]) for a in sys.argv if a.startswith("seed=")]
    seeds = sd if sd else ((0,) if quick else (0, 1))
    out = [run(seed=s, quick=quick) for s in seeds]
    tag = "_v2q" if quick else "_v2"
    with open(os.path.join(ROOT, "results", f"exp11{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print({k: v for k, v in r.items() if k not in ("rows", "val_rows")}, flush=True)
