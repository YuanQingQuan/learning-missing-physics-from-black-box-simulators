"""Exp 11-1RC: battery prior downgraded to Thevenin 1-RC for same-protocol
comparison with ANI (Nat Commun 17:7877), whose mechanistic prior is a 1RC
equivalent circuit on the SAME B0005 split (train 0-133 / val 134-149 /
test 150-167, rated-capacity SoC convention).

Everything except the RC order is identical to exp11_battery.py v2:
monotone OCV with physical bounds (c0 in [0,5] V, per-interval rise <= 1 V),
R0 absorbed into the OCV offset, 6-dim corrector features (Vrc, Vb, soc, T, I,
cycle_fraction), true 4-dim black-box baseline + leaky variant, oracle OCV
diagnostic, cycle-150 MSE under the rated convention.

Paper reference numbers (Supplementary Table 3, initial-capacity multicycle
protocol): prior 0.163 V, data-driven baseline 0.093 V, ANI-2 0.048 V,
ANI-4 0.039 V.  NOTE: our RMSE here is under the RATED convention; the
cycle-150 MSE block is the directly comparable rated-convention quantity
(paper Fig. 7: prior 2.7e-2, baseline 7.5e-3, ANI-2 1.3e-3, ANI-4 9.9e-4).
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))
from dmech.core import MLP, set_seed
from dmech.battery import build_dataset
from exp11_battery import (_hat, _ocv_nodes, ocv, feat_full, feat_bb,
                           _train_mlp, K_NODES, N_CYCLE_TOTAL, R0_ABSORBED, DATA)


def simulate_1rc(g, R1, C1):
    Q, I = g["Q"], g["I"]
    tau1 = R1 * C1
    v1 = np.zeros(len(Q))
    for k in range(1, len(Q)):
        dt = 3600.0 * (Q[k] - Q[k - 1]) / max(abs(I[k]), 1e-6)
        a1 = np.exp(-dt / tau1)
        v1[k] = a1 * v1[k - 1] + (1 - a1) * (-I[k]) * R1
    return v1


def _fit_for(train, R1, C1, K=K_NODES):
    vrc = np.concatenate([simulate_1rc(g, R1, C1) for g in train])
    SOC = np.concatenate([g["soc"] for g in train])
    V = np.concatenate([g["V"] for g in train])
    c = _ocv_nodes(SOC, V + vrc, K)
    mse = float(np.mean((ocv(SOC, c, K) - vrc - V) ** 2))
    return mse, c


def fit_ecm_1rc(train, K=K_NODES):
    coarse = train[:min(40, len(train))]
    best = None
    for R1 in (0.004, 0.01, 0.02, 0.04, 0.08):
        for C1 in (150.0, 500.0, 1500.0, 4000.0, 12000.0):
            e, _ = _fit_for(coarse, R1, C1, K)
            if best is None or e < best[0]:
                best = (e, R1, C1)
    _, R1, C1 = best
    e_full, c = _fit_for(train, R1, C1, K)
    return dict(R1=R1, C1=C1, R0=R0_ABSORBED,
                train_mse=e_full, train_mse_coarse=best[0], ocv_nodes=c.tolist())


def simulate_vb(g, p, K=K_NODES):
    c = np.asarray(p["ocv_nodes"])
    vrc = simulate_1rc(g, p["R1"], p["C1"])
    return ocv(g["soc"], c, K) - vrc, vrc


def build_X(dataset, idxs, p):
    Xf, Xb, Y, V = [], [], [], []
    for i in idxs:
        g = dataset[i]
        vb, vrc = simulate_vb(g, p)
        Xf.append(feat_full(g, i, vrc, vb)); Xb.append(feat_bb(g, i))
        Y.append(g["V"] - vb); V.append(g["V"])
    return (torch.tensor(np.concatenate(Xf)), torch.tensor(np.concatenate(Xb)),
            torch.tensor(np.concatenate(Y)), torch.tensor(np.concatenate(V)))


def run(seed=0, n=200, quick=False):
    set_seed(seed)
    rated, q0 = build_dataset(DATA, n=n, convention="rated")
    tr_idx, va_idx, te_idx = list(range(0, 134)), list(range(134, 150)), list(range(150, 168))
    p = fit_ecm_1rc([rated[i] for i in tr_idx])
    print("ECM-1RC", {k: v for k, v in p.items() if k != "ocv_nodes"}, flush=True)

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
                             bb=rmse(vd, rated[i]["V"]), bb_leak=rmse(vl, rated[i]["V"])))
        return rows

    rows, vrows = table(te_idx), table(va_idx)
    res = dict(seed=seed, n_cycles=len(rated), q0=float(q0), convention="rated",
               rc_order=1,
               ecm={k: v for k, v in p.items() if k != "ocv_nodes"},
               protocol=dict(train=[0, 133], val=[134, 149], test=[150, 167],
                             bb_inputs=["soc", "T", "I", "cycle_fraction"]),
               mean_base=float(np.mean([r["base"] for r in rows])),
               mean_bb=float(np.mean([r["bb"] for r in rows])),
               mean_bb_leak=float(np.mean([r["bb_leak"] for r in rows])),
               mean_ours=float(np.mean([r["ours"] for r in rows])),
               val_mean_ours=float(np.mean([r["ours"] for r in vrows])),
               wins=int(sum(r["ours"] < r["base"] for r in rows)),
               wins_vs_bb=int(sum(r["ours"] < r["bb"] for r in rows)),
               wins_vs_bb_leak=int(sum(r["ours"] < r["bb_leak"] for r in rows)),
               rows=rows, val_rows=vrows)

    orc = []
    for i in te_idx:
        g = rated[i]
        vrc = simulate_1rc(g, p["R1"], p["C1"])
        c_i = _ocv_nodes(g["soc"], g["V"] + vrc, K_NODES)
        orc.append(float(np.sqrt(np.mean((ocv(g["soc"], c_i, K_NODES) - vrc - g["V"]) ** 2))))
    res["oracle_ocv_rmse"] = float(np.mean(orc))

    vb, vo, vd, vl = predict(150)
    res["cycle150_mse_rated"] = dict(base=float(np.mean((vb - rated[150]["V"]) ** 2)),
                                     bb=float(np.mean((vd - rated[150]["V"]) ** 2)),
                                     bb_leak=float(np.mean((vl - rated[150]["V"]) ** 2)),
                                     ours=float(np.mean((vo - rated[150]["V"]) ** 2)))
    np.savez(os.path.join(ROOT, "results", f"exp11_1rc_cycle150_s{seed}.npz"),
             soc=rated[150]["soc"], V=rated[150]["V"], base=vb, ours=vo, bb=vd, bb_leak=vl)
    return res


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    sd = [int(a.split("=")[1]) for a in sys.argv if a.startswith("seed=")]
    seeds = sd if sd else ((0,) if quick else (0, 1))
    out = [run(seed=s, quick=quick) for s in seeds]
    tag = "_1rc_quick" if quick else "_1rc"
    with open(os.path.join(ROOT, "results", f"exp11{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print({k: v for k, v in r.items() if k not in ("rows", "val_rows")}, flush=True)
