"""Figure for the three new real-data domains (quadrotor / robot arm / car).

Panels
  a  NeuroBEM quadrotor: body speed, fastest held-out flight window
  b  DaISy flexible robot arm: tip acceleration, held-out half
  c  Stanford VW Golf: yaw rate, held-out segment (limit handling)
Each panel: measured (black), legacy prior (grey dashed), DeltaMech (blue).
"""
import json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "exps"))

import exp24_quad as Q
import exp25_arm as A
import exp26_vwgolf as V
from dmech.realfield import Field, rollout

C_MEAS, C_PRIOR, C_OURS = "k", "0.55", "#1f6fd0"


def quad_panel(ax):
    z = np.load(Q.CACHE, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    k = 1.514e-6
    sim = Q.QuadSim(d, k)
    fld = Field(sim.n_in, 3)
    fld.load_state_dict(torch.load(os.path.join(ROOT, "results/exp24_field_s0.pt")))
    fld.eval()
    flights = np.unique(d["flights"])
    te_f = set(np.random.default_rng(0).choice(flights, size=max(1, len(flights) // 5), replace=False))
    te_idx = [i for i in range(len(d["lens"])) if d["flights"][i] in te_f]
    best = max(te_idx, key=lambda i: float(np.abs(d["vel"][i, :int(d["lens"][i])]).max()))
    L = int(d["lens"][best]); T = 200
    a0 = int(np.argmax(np.abs(d["vel"][best, :L - T]).max(1)))
    x0 = np.concatenate([d["vel"][best, a0], d["om"][best, a0], d["quat"][best, a0],
                         [d["u"][best, a0], a0 / max(1, L - 1), best]]).astype(np.float32)
    truth = d["vel"][best, a0 + 1:a0 + T + 1]
    base = [x0.astype(np.float64).copy()]
    for _ in range(T):
        base.append(Q.rk4_np(sim, base[-1]))
    base = np.stack(base)[1:, :3]
    ours = Q.rollout(sim, fld, x0, T)[1:, :3]
    t = np.arange(1, T + 1) * Q.DT
    nm = lambda X: np.linalg.norm(X, axis=1)
    ax.plot(t, nm(truth), color=C_MEAS, lw=2.2, label="measured")
    ax.plot(t, nm(base), color=C_PRIOR, lw=1.6, ls="--", label="thrust-only prior")
    ax.plot(t, nm(ours), color=C_OURS, lw=1.8, label="DeltaMech")
    rb = np.sqrt(((base - truth) ** 2).mean()); ro = np.sqrt(((ours - truth) ** 2).mean())
    ax.set_title(f"a  Quadrotor (NeuroBEM, 200 Hz)\n|v| rmse {rb:.2f} → {ro:.2f} m/s  ({rb/ro:.1f}×)",
                 fontsize=10, loc="left")
    ax.set_xlabel("t [s]"); ax.set_ylabel("body speed |v| [m/s]")
    ax.legend(frameon=False, fontsize=8)


def arm_panel(ax):
    U, Y = A.load("robot_arm", 1)
    n = len(U); half = n // 2
    W = A.arx_fit(U[:half], Y[:half], 4)
    sim = A.ARXSim(W, U, 1, 4)
    fld = Field(sim.n_in, 1, hidden=64, depth=2)
    fld.load_state_dict(torch.load(os.path.join(ROOT, "results/exp25_robot_arm_s0.pt")))
    fld.eval()
    k0 = half + 8; T = 200
    x0 = np.concatenate([A.make_state(U, Y, k0, 4), [k0]]).astype(np.float32)
    base = A.rollout(sim, None, x0, T, 1)[:, 0]
    ours = A.rollout(sim, fld, x0, T, 1)[:, 0]
    true = Y[k0:k0 + T, 0]
    ax.plot(true, color=C_MEAS, lw=2.0, label="measured")
    ax.plot(base, color=C_PRIOR, lw=1.4, ls="--", label="ARX(4) prior")
    ax.plot(ours, color=C_OURS, lw=1.6, label="DeltaMech")
    rb = np.sqrt(((base - true) ** 2).mean()); ro = np.sqrt(((ours - true) ** 2).mean())
    ax.set_title(f"b  Flexible robot arm (DaISy 96-009)\nrmse {rb:.3f} → {ro:.3f}  ({rb/ro:.1f}×)",
                 fontsize=10, loc="left")
    ax.set_xlabel("sample"); ax.set_ylabel("tip acceleration  y")
    ax.legend(frameon=False, fontsize=8)


def car_panel(ax):
    pa = os.path.join(ROOT, "data/vwgolf/2023-11.csv")
    pb = os.path.join(ROOT, "data/vwgolf/2023-11_1.csv")
    segs_a = V.build([pa])[1]
    segs_b = V.build([pb])[1] if os.path.exists(pb) else []
    allsegs = segs_a + segs_b
    TT = [s["Y"][:, [3, 4]] for s in allsegs]
    nmax = max(len(t) for t in TT)
    TTm = np.zeros((len(TT), nmax, 2), np.float32); Ls = np.zeros(len(TT), np.int64)
    for i, tb in enumerate(TT):
        TTm[i, :len(tb)] = tb; Ls[i] = len(tb)
        allsegs[i]["man"] = i; allsegs[i]["x0"][6] = i
    js = json.load(open(os.path.join(ROOT, "results/exp26_vwgolf.json")))
    sim = V.VWSim(TTm, Ls, cf=js["cf"], cr=js["cr"])
    fld = Field(sim.n_in, 3)
    fld.load_state_dict(torch.load(os.path.join(ROOT, "results/exp26_field_s0.pt")))
    fld.eval()
    held = allsegs[:len(segs_a)][1::2]
    s = max(held, key=lambda z: float(np.abs(z["Y"][:, 1]).max()))
    T = 150
    base = [s["x0"].astype(np.float64).copy()]
    for _ in range(T):
        base.append(V.rk4_np(sim, base[-1]))
    base = np.stack(base)[1:, :3]
    ours = rollout(sim, fld, s["x0"], T)[1:, :3]
    true = s["Y"][1:T + 1, :3]
    t = np.arange(1, T + 1) * V.DT
    ax.plot(t, true[:, 1], color=C_MEAS, lw=2.0, label="measured")
    ax.plot(t, base[:, 1], color=C_PRIOR, lw=1.4, ls="--", label="single-track prior")
    ax.plot(t, ours[:, 1], color=C_OURS, lw=1.6, label="DeltaMech")
    rb = np.sqrt(((base - true) ** 2).mean()); ro = np.sqrt(((ours - true) ** 2).mean())
    ax.set_title(f"d  Road vehicle (Stanford VW Golf, 200 Hz)\nrmse {rb:.3f} → {ro:.3f}  ({rb/ro:.2f}×)",
                 fontsize=10, loc="left")
    ax.set_xlabel("t [s]"); ax.set_ylabel("yaw rate r [rad/s]")
    ax.legend(frameon=False, fontsize=8)


def industrial_panel(ax):
    import exp27_industrial as I
    U, Y = I.load_ind("glassfurnace", 3, 6)
    n = len(U); half = n // 2
    nlag = I.pick_nlag(U, Y)
    W = A.arx_fit(U[:half], Y[:half], nlag)
    sim = A.ARXSim(W, U, 6, nlag)
    fld = Field(sim.n_in, 6, hidden=64, depth=2)
    fld.load_state_dict(torch.load(os.path.join(ROOT, "results/exp27_glassfurnace_s0.pt")))
    fld.eval()
    k0 = half + 4; T = 150
    x0 = np.concatenate([A.make_state(U, Y, k0, nlag), [k0]]).astype(np.float32)
    base = A.rollout(sim, None, x0, T, 6)
    ours = A.rollout(sim, fld, x0, T, 6)
    true = Y[k0:k0 + T]
    ax.plot(true[:, 0], color=C_MEAS, lw=2.0, label="measured")
    ax.plot(base[:, 0], color=C_PRIOR, lw=1.4, ls="--", label="ARX prior")
    ax.plot(ours[:, 0], color=C_OURS, lw=1.6, label="DeltaMech")
    rb = np.sqrt(((base - true) ** 2).mean()); ro = np.sqrt(((ours - true) ** 2).mean())
    ax.set_title(f"c  Glass furnace (DaISy, Philips)\nrmse {rb:.2f} → {ro:.2f}  ({rb/ro:.1f}×)",
                 fontsize=10, loc="left")
    ax.set_xlabel("sample"); ax.set_ylabel("temperature sensor  y1")
    ax.legend(frameon=False, fontsize=8)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.4))
    quad_panel(axes[0, 0]); arm_panel(axes[0, 1])
    industrial_panel(axes[1, 0]); car_panel(axes[1, 1])
    for ax in axes.ravel():
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ROOT, "figs/real_domains.png")
    fig.savefig(out, dpi=220)
    print("saved", out)


if __name__ == "__main__":
    main()
