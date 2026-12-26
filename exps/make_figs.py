"""Generate all figures from the saved result files."""
from __future__ import annotations
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

C = dict(ref="#222222", base="#d1495b", ours="#00798c", bb="#edae49", re="#6a4c93")


def load(name):
    p = os.path.join(RES, name)
    return np.load(p) if p.endswith(".npz") else json.load(open(p))


def jload(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig1():
    z = load("exp1_traj_seed0.npz")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for k, lab in [("ref", "Reference (damped)"), ("base", "Frozen undamped"),
                   ("bb", "Neural-RK6"), ("ours", "DeltaMech")]:
        ax[0].plot(z[k][0, :, 0], z[k][0, :, 1], C.get(k, "#888"), lw=1, label=lab)
    ax[0].set(xlabel=r"$\theta$", ylabel=r"$\omega$", title="Phase portrait, 200 steps")
    ax[0].legend(fontsize=7)
    t = np.arange(z["ref"].shape[1]) * 0.05
    for k, lab in [("ref", "Reference"), ("base", "Frozen"), ("ours", "DeltaMech")]:
        ax[1].plot(t, z[k][0, :, 0], C[k], lw=1, label=lab)
    ax[1].set(xlabel="time", ylabel=r"$\theta$", title="Amplitude decay")
    err = {}
    for k in ["base", "bb", "ours", "reinjected"]:
        e = np.linalg.norm(z[k][:, 1:] - z["ref"][:, 1:], axis=-1)
        num = np.sqrt((e ** 2).mean(0))
        den = np.sqrt((np.linalg.norm(z["ref"][:, 1:], axis=-1) ** 2).mean(0))
        err[k] = num / den
        ax[2].semilogy(np.arange(1, len(num) + 1), err[k],
                       C.get(k, "#888"), lw=1, label=k)
    ax[2].set(xlabel="rollout step", ylabel="relative $L_2$", title="Error growth")
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp1_pendulum.png")); plt.close(fig)


def fig2():
    z = load("exp2_traj_seed0.npz")
    fig = plt.figure(figsize=(11, 3.4))
    for i, (k, lab) in enumerate([("long_ref", "Reference attractor"),
                                  ("long_base", "Frozen Lorenz-3D"),
                                  ("long_ours", "DeltaMech")]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        d = z[k]
        ax.plot(d[:, 0], d[:, 1], d[:, 2], lw=0.25,
                color=[C["ref"], C["base"], C["ours"]][i])
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2_attractors.png")); plt.close(fig)

    j = jload("exp2.json")
    if j:
        r = j[0]
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        names = ["base", "ours", "reinjected", "blackbox"]
        vals = [r["rel_l2_base"], r["rel_l2_ours"], r["rel_l2_reinjected"], r["rel_l2_blackbox"]]
        ax[0].bar(names, vals, color=[C["base"], C["ours"], C["re"], C["bb"]])
        ax[0].set(ylabel="200-step relative $L_2$", title="Lorenz-Stenflo")
        ax[0].tick_params(axis="x", rotation=20)
        lam = [r["lmax_ref"], r["lmax_base"], r["lmax_ours"]]
        ax[1].bar(["reference", "frozen", "DeltaMech"], lam,
                  color=[C["ref"], C["base"], C["ours"]])
        ax[1].axhline(0, color="k", lw=0.6)
        ax[1].set(ylabel=r"largest Lyapunov exponent $\lambda_1$")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2_metrics.png")); plt.close(fig)


def fig3():
    z = load("exp3_traj_seed0.npz")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for k, lab in [("ref", "Reference"), ("base", "SINDy affine"), ("ours", "DeltaMech")]:
        ax[0].plot(z[k][0, :, 0], z[k][0, :, 1], C[k], lw=1, label=lab)
    ax[0].set(xlabel="ADP", ylabel="F6P", title="Glycolytic limit cycle")
    ax[0].legend(fontsize=7)
    t = np.arange(z["ref"].shape[1]) * 0.05
    for k in ["ref", "base", "ours"]:
        ax[1].plot(t, z[k][0, :, 0], C[k], lw=1)
    ax[1].set(xlabel="time", ylabel="ADP")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp3_glycolysis.png")); plt.close(fig)


def fig4():
    z = load("exp4_traj_seed0.npz")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    t = np.arange(z["ref"].shape[1]) * 0.02
    for k, lab in [("ref", "Reference (damped)"), ("base", "Frozen undamped"), ("ours", "DeltaMech")]:
        ax[0].plot(t, z[k][0, :, 0], C[k], lw=0.9, label=lab)
        ax[1].plot(t, z[k][0, :, 1], C[k], lw=0.9)
    ax[0].set(xlabel="time", ylabel=r"$\theta_1$", title="Double pendulum")
    ax[1].set(xlabel="time", ylabel=r"$\theta_2$")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp4_double_pendulum.png")); plt.close(fig)


def fig5():
    z = load("exp5_traj_seed0.npz")
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True)
    t = np.arange(z["ref"].shape[1]) * 1.0
    for k, lab in [("ref", "Reference"), ("base", "Coarse forward Euler"), ("ours", "DeltaMech")]:
        ax[0].plot(t, z[k][0, :, 0], C[k], lw=0.9, label=lab)
    ax[0].set(ylabel="V (mV)", title="Morris-Lecar: coarse integrator defect")
    ax[0].legend(fontsize=7, ncol=3)
    for k in ["ref", "base", "ours"]:
        ax[1].plot(t, z[k][0, :, 1], C[k], lw=0.9)
    ax[1].set(xlabel="time (ms)", ylabel="N")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp5_morris_lecar.png")); plt.close(fig)


def fig6():
    z = load("exp6_traj_seed0.npz")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    t = np.arange(z["ref"].shape[1]) * 0.1
    for j, name in enumerate(["resource", "herbivore", "predator"]):
        for k, lab in [("ref", "Reference"), ("base", "Frozen KAN"), ("ours", "DeltaMech")]:
            ax[j].plot(t, z[k][0, :, j], C[k], lw=0.9, label=lab)
        ax[j].set(xlabel="time", ylabel=name)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp6_foodchain.png")); plt.close(fig)


def fig7():
    z = load("exp7_traj_seed0.npz")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for j, name in enumerate(["density", "velocity", "energy"]):
        for k, lab in [("ref", "Fine-grid reference"), ("base", "TVD coarse"), ("ours", "DeltaMech")]:
            ax[j].plot(z[k][0, -1, :, j], C[k], lw=1, label=lab)
        ax[j].set(xlabel="cell", ylabel=name)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp7_euler.png")); plt.close(fig)


def fig8():
    j = jload("exp8.json")
    if not j:
        return
    rows = j[0]["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    eps = [(r["eps"], r) for r in rows if r["a"] == 0.75 and r["b"] == 0.75]
    xs = [e for e, _ in eps]
    for key, lab, c in [("base", "Frozen propagator", C["base"]),
                        ("greybox", "Additive grey box", C["bb"]),
                        ("ours", "DeltaMech", C["ours"])]:
        ax[0].plot(xs, [r[key] for _, r in eps], "o-", color=c, label=lab)
    ax[0].axhline(1.0, color="k", ls="--", lw=0.7)
    ax[0].set(xlabel=r"$\varepsilon$", ylabel="200-step relative $L_2$",
              title=r"$a=b=0.75$")
    ax[0].legend(fontsize=7)
    ab = [r for r in rows if r["eps"] == 5.5]
    labels = [f"a={r['a']:.1f}\nb={r['b']:.1f}" for r in ab]
    w = 0.25
    x = np.arange(len(ab))
    for i, (key, lab, c) in enumerate([("base", "Frozen", C["base"]),
                                       ("greybox", "Grey box", C["bb"]),
                                       ("ours", "DeltaMech", C["ours"])]):
        ax[1].bar(x + (i - 1) * w, [r[key] for r in ab], w, color=c, label=lab)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=7)
    ax[1].set(ylabel="relative $L_2$", title=r"$\varepsilon=5.5$")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp8_fhn.png")); plt.close(fig)


def fig9():
    z = load("exp9_traj_seed0.npz")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for j, (k, lab) in enumerate([("ref", "Full NS reference"), ("base", "Viscous-only"),
                                  ("ours", "DeltaMech")]):
        im = ax[j].imshow(z[k][0, -1], cmap="RdBu_r", origin="lower",
                          vmin=-np.abs(z["ref"]).max(), vmax=np.abs(z["ref"]).max())
        ax[j].set_title(lab, fontsize=9); ax[j].grid(False)
    fig.colorbar(im, ax=ax.tolist(), shrink=0.7, label="vorticity")
    fig.savefig(os.path.join(FIG, "exp9_ns2d.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for k, lab, c in [("spec_ref", "Reference", C["ref"]), ("spec_base", "Viscous-only", C["base"]),
                      ("spec_ours", "DeltaMech", C["ours"])]:
        ax.loglog(z["k"][1:], z[k][1:], color=c, label=lab)
    ax.set(xlabel="k", ylabel="E(k)", title="2-D NS energy spectrum")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp9_spectrum.png")); plt.close(fig)


def fig10():
    p = os.path.join(RES, "exp10_traj_seed0.npz")
    if not os.path.exists(p):
        return
    z = np.load(p)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    vmax = np.percentile(np.abs(z["ref"]), 99)
    for j, (k, lab) in enumerate([("ref", "DNS 1024 (coarse-grained)"),
                                  ("base", "LES 128"), ("ours", "DeltaMech")]):
        ax[j].imshow(z[k][0, -1], cmap="RdBu_r", origin="lower", vmin=-vmax, vmax=vmax)
        ax[j].set_title(lab, fontsize=9); ax[j].grid(False)
    fig.savefig(os.path.join(FIG, "exp10_vorticity.png")); plt.close(fig)

    j = jload("exp10.json")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    if j:
        r = j[0]
        steps = np.arange(1, r["H"] + 1, 20)
        ax[0].semilogy(steps, r["curve_base"], color=C["base"], label="LES 128")
        ax[0].semilogy(steps, r["curve_ours"], color=C["ours"], label="DeltaMech")
        ax[0].set(xlabel="rollout step", ylabel="relative vorticity error",
                  title="400-step rollout")
        ax[0].legend(fontsize=7)
    kk = z["k"][1:]
    for k, lab, c in [("spec_ref", "DNS", C["ref"]), ("spec_base", "LES", C["base"]),
                      ("spec_ours", "DeltaMech", C["ours"])]:
        ax[1].loglog(kk, z[k][1:], color=c, label=lab, lw=1)
    # anchor the reference slopes on the DNS spectrum so the comparison is
    # meaningful (forcing is at k=4: k^-5/3 below it, k^-3 above it)
    sr = z["spec_ref"][1:]
    def anchor(k0):
        i = int(np.argmin(np.abs(kk - k0)))
        return sr[i], kk[i]
    a2, k2 = anchor(2)
    a8, k8 = anchor(8)
    ax[1].loglog(kk, a2 * (kk / k2) ** (-5 / 3), "k--", lw=0.7, label=r"$k^{-5/3}$")
    ax[1].loglog(kk, a8 * (kk / k8) ** (-3), "k:", lw=0.7, label=r"$k^{-3}$")
    ax[1].set(xlabel="k", ylabel="E(k)", title="Energy spectrum on 128 grid")
    ax[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp10_spectrum.png")); plt.close(fig)


def fig11():
    z = load("exp11_cycle150.npz")
    j = jload("exp11.json")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(z["soc"], z["V"], "k", lw=1.4, label="Measured")
    ax[0].plot(z["soc"], z["base"], C["base"], lw=1, label="Frozen 2-RC ECM")
    ax[0].plot(z["soc"], z["bb"], C["bb"], lw=1, label="Data-driven")
    ax[0].plot(z["soc"], z["ours"], C["ours"], lw=1, label="DeltaMech")
    ax[0].set(xlabel="SoC (rated capacity)", ylabel="V (V)", title="B0005 cycle 150")
    ax[0].legend(fontsize=7)
    if j:
        rows = j[0]["rows"]
        c = [r["cycle"] for r in rows]
        for key, lab, col in [("base", "Frozen ECM", C["base"]), ("bb", "Data-driven", C["bb"]),
                              ("ours", "DeltaMech", C["ours"])]:
            ax[1].plot(c, [r[key] for r in rows], "o-", ms=3, color=col, label=lab)
        ax[1].set(xlabel="cycle index", ylabel="voltage RMSE (V)",
                  title="18 ageing test cycles")
        ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp11_battery.png")); plt.close(fig)


def fig12():
    p = os.path.join(RES, "exp12_series.npz")
    if not os.path.exists(p):
        return
    z = np.load(p)
    j = jload("exp12.json")[0]
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    d = z["date"]
    ax[0].plot(d, z["obs"], "k", lw=0.8, label="Observed")
    ax[0].plot(d, z["base"], C["base"], lw=0.7, label="Frozen linear reservoir")
    ax[0].plot(d, z["ours"], C["ours"], lw=0.7, label="DeltaMech")
    ax[0].set(ylabel="runoff (mm/day)", title="CAMELS 01031500, continuous test-period rollout")
    ax[0].legend(fontsize=7, ncol=3)
    sel = (d >= np.datetime64("2012-03-01")) & (d <= np.datetime64("2012-06-30"))
    ax[1].plot(d[sel], z["obs"][sel], "k", lw=1.2)
    ax[1].plot(d[sel], z["base"][sel], C["base"], lw=1)
    ax[1].plot(d[sel], z["transformer"][sel], C["bb"], lw=1, label="Transformer")
    ax[1].plot(d[sel], z["ours"][sel], C["ours"], lw=1)
    ax[1].set(ylabel="runoff (mm/day)", xlabel="date")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp12_camels.png")); plt.close(fig)


def fig13():
    p = os.path.join(RES, "exp13_traj_seed0.npz")
    if not os.path.exists(p):
        return
    z = np.load(p)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    t = np.arange(z["ref"].shape[1]) * 0.025
    for j, k in enumerate([0, 4, 8]):
        for key, lab, c in [("ref", "Full two-scale ref", C["ref"]),
                            ("base", "Slow-only (missing feedback)", C["base"]),
                            ("ours", "DeltaMech closure", C["ours"])]:
            ax[j].plot(t, z[key][0, :, k], c, lw=0.9, label=lab)
        ax[j].set(xlabel="time", ylabel=f"$X_{{{k}}}$")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp13_l96.png")); plt.close(fig)


def fig14():
    j = jload("exp14.json")
    if not j:
        return
    tg = j[0]["targets"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    names = [r["cell"] for r in tg]
    x = np.arange(len(names)); w = 0.2
    for i, (key, lab, c) in enumerate([("mean_base", "Frozen B0005 ECM", C["base"]),
                                       ("mean_bb", "Black-box (transfer)", C["bb"]),
                                       ("mean_ours", "DeltaMech (zero-shot)", C["ours"]),
                                       ("mean_selfcal", "Target self-cal (oracle)", C["re"])]):
        ax[0].bar(x + (i - 1.5) * w, [r[key] for r in tg], w, color=c, label=lab)
    ax[0].set_xticks(x); ax[0].set_xticklabels(names)
    ax[0].set(ylabel="voltage RMSE (V)", title="Cross-cell zero-shot transfer")
    ax[0].legend(fontsize=6)
    for i, (key, lab, c) in enumerate([("late_base", "Frozen ECM", C["base"]),
                                       ("late_bb", "Black-box", C["bb"]),
                                       ("late_ours", "DeltaMech", C["ours"])]):
        ax[1].bar(x + (i - 1) * w, [r[key] for r in tg], w, color=c, label=lab)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names)
    ax[1].set(ylabel="late-life RMSE (V)", title="Last 20 cycles (extrapolation)")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp14_battery_pub.png")); plt.close(fig)


def fig15():
    p = os.path.join(RES, "exp15_traj_seed0.npz")
    if not os.path.exists(p):
        return
    z = np.load(p)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    x = np.linspace(0, 40, z["ref"].shape[-1], endpoint=False)
    for j, ti in enumerate([0, 100, 200]):
        for key, lab, c in [("ref", "Full KdV ref", C["ref"]),
                            ("base", "Linear advection", C["base"]),
                            ("ours", "DeltaMech closure", C["ours"])]:
            ax[j].plot(x, z[key][0, ti], c, lw=1, label=lab)
        ax[j].set(xlabel="x", ylabel="u", title=f"t = {ti*0.005:.2f}")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp15_kdv.png")); plt.close(fig)


def fig17():
    j = jload("exp17.json")
    if not j:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, name in enumerate(["ls", "pend"]):
        sub = [r for r in j if r["system"] == name]
        ws = sorted({r["W"] for r in sub if not r["full_obs"]})
        x = np.arange(len(ws)); w = 0.25
        def m(W, key, full=False):
            v = [r[key] for r in sub if r["W"] == W and r["full_obs"] == full]
            return float(np.mean(v)) if v else np.nan
        ax[a].bar(x - w, [m(W, "rel_base") for W in ws], w, color=C["base"], label="Frozen prior")
        ax[a].bar(x, [m(W, "rel_bb") for W in ws], w, color=C["bb"], label="Window AR (no prior)")
        ax[a].bar(x + w, [m(W, "rel_obs") for W in ws], w, color=C["ours"], label="DeltaMech (obs-only)")
        fo = [r["rel_obs"] for r in sub if r["full_obs"]]
        if fo:
            ax[a].axhline(float(np.mean(fo)), color=C["re"], ls="--", lw=1,
                          label="Full-obs upper bound")
        ttl = "Lorenz-Stenflo: observe (x,y)" if name == "ls" else "Pendulum: observe theta"
        ax[a].set_xticks(x); ax[a].set_xticklabels([f"W={W}" for W in ws])
        ax[a].set(ylabel="observed-channel rel $L_2$", title=ttl)
        ax[a].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp17_partial_obs.png")); plt.close(fig)


def fig18():
    p = os.path.join(RES, "exp18_final_s0.npz")
    if not os.path.exists(p):
        return
    z = np.load(p)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
    for j, (k, lab) in enumerate([("ref", "Gray-Scott reference"), ("base", "Linear prior"),
                                  ("ours", "DeltaMech reaction"), ("bb", "Learned local scheme")]):
        ax[j].imshow(z[k][..., 1], cmap="viridis", origin="lower", vmin=0,
                     vmax=float(z["ref"][..., 1].max()))
        ax[j].set_title(lab, fontsize=9); ax[j].grid(False)
    fig.suptitle("v field at t=2000 (seed 0)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp18_grayscott.png")); plt.close(fig)
    j = jload("exp18.json")
    if j:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        r = j[0]
        t = np.linspace(0, r["H"], len(r["curve_ours"])) * 2
        ax.semilogy(t, r["curve_ours"], color=C["ours"], label="DeltaMech")
        ax.axhline(r["rel_base"], color=C["base"], ls="--", label="Linear prior (final)")
        ax.axhline(r["rel_bb"], color=C["bb"], ls=":", label="Learned scheme (final)")
        ax.set(xlabel="t", ylabel="relative $L_2$", title="Gray-Scott error growth")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp18_error.png")); plt.close(fig)


def fig19():
    j = jload("exp19.json")
    if not j:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, name in enumerate(["pend", "selkov"]):
        sub = [r for r in j if r["system"] == name]
        def m(key, ut):
            v = [r[key] for r in sub if r["use_tau"] == ut]
            return float(np.mean(v)) if v else np.nan
        x = np.arange(2); w = 0.25
        ax[a].bar(x - w, [m("rel_base_early", True), m("rel_base_late", True)], w,
                  color=C["base"], label="Frozen prior")
        ax[a].bar(x, [m("rel_early", False), m("rel_late", False)], w,
                  color=C["bb"], label="Static corrector (no tau)")
        ax[a].bar(x + w, [m("rel_early", True), m("rel_late", True)], w,
                  color=C["ours"], label="Time-conditioned")
        ax[a].set_xticks(x); ax[a].set_xticklabels(["early (t=0)", "late (t=30, extrap)"])
        ax[a].set(ylabel="rel $L_2$", title=name)
        ax[a].legend(fontsize=6)
    cur = next((r["mechanism_curve"] for r in j
                if r["system"] == "pend" and r["use_tau"] and "mechanism_curve" in r), None)
    if cur:
        t = [c["t"] for c in cur]
        ax[2].plot(t, [c["truth"] for c in cur], "k--", label=r"true $\gamma(t)$")
        ax[2].plot(t, [c["recovered"] for c in cur], "o-", color=C["ours"], label="distilled")
        ax[2].set(xlabel="t", ylabel=r"$\gamma$", title="pendulum damping readout")
        ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp19_drift.png")); plt.close(fig)


def summary():
    rows = []
    specs = [
        ("exp1.json", "Damped pendulum", "rel_l2_base", "rel_l2_blackbox", "rel_l2_ours"),
        ("exp2.json", "Lorenz-Stenflo", "rel_l2_base", "rel_l2_blackbox", "rel_l2_ours"),
        ("exp3.json", "Glycolysis", "rel_l2_base", "rel_l2_blackbox", "rel_l2_ours"),
        ("exp4.json", "Double pendulum", "rel_l2_base", "rel_l2_blackbox", "rel_l2_ours"),
        ("exp5.json", "Morris-Lecar", "rel_l2_base", "rel_l2_blackbox", "rel_l2_ours"),
        ("exp6.json", "Food chain (KAN)", "rel_l2_base", None, "rel_l2_ours"),
        ("exp7.json", "1-D Euler", "rel_l2_base", None, "rel_l2_ours"),
        ("exp9.json", "2-D NS", "rel_l2_base", None, "rel_l2_ours"),
        ("exp10.json", "Kolmogorov", "rel_l2_base", None, "rel_l2_ours"),
        ("exp13.json", "Lorenz-96 subgrid", "rel_l2_base", "rel_l2_bb", "rel_l2_ours"),
        ("exp15.json", "KdV soliton", "rel_l2_base", "rel_l2_bb", "rel_l2_ours"),
    ]
    def mean(j, key):
        v = [r[key] for r in j if key in r and r[key] is not None and np.isfinite(r[key])]
        return float(np.mean(v)) if v else None

    for f, name, kb, kbb, ko in specs:
        j = jload(f)
        if not j:
            continue
        rows.append((name, mean(j, kb), mean(j, kbb) if kbb else None, mean(j, ko)))
    j = jload("exp8.json")
    if j:
        rows.append(("FHN param shift", mean(j, "mean_base"), mean(j, "mean_greybox"),
                     mean(j, "mean_ours")))
    j = jload("exp11.json")
    if j:
        rows.append(("Battery (RMSE V)", mean(j, "mean_base"), mean(j, "mean_bb"),
                     mean(j, "mean_ours")))
    j = jload("exp14.json")
    if j:
        tg = j[0]["targets"]
        rows.append(("Battery cross-cell", float(np.mean([r["mean_base"] for r in tg])),
                     float(np.mean([r["mean_bb"] for r in tg])),
                     float(np.mean([r["mean_ours"] for r in tg]))))
    j = jload("exp17.json")
    if j:
        for name, lab in [("ls", "LS obs-only (x,y)"), ("pend", "Pendulum obs-only (theta)")]:
            sub = [r for r in j if r["system"] == name and r["W"] == 4 and not r["full_obs"]]
            if sub:
                rows.append((lab, float(np.mean([r["rel_base"] for r in sub])),
                             float(np.mean([r["rel_bb"] for r in sub])),
                             float(np.mean([r["rel_obs"] for r in sub]))))
    j = jload("exp18.json")
    if j:
        rows.append(("Gray-Scott patterns", mean(j, "rel_base"), mean(j, "rel_bb"),
                     mean(j, "rel_ours")))
    j = jload("exp19.json")
    if j:
        sub = [r for r in j if r["use_tau"]]
        rows.append(("Time-varying mechanism (late)", mean(sub, "rel_base_late"), None,
                     mean(sub, "rel_late")))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(rows))
    w = 0.26
    for i, (idx, lab, c) in enumerate([(1, "Frozen incomplete model", C["base"]),
                                       (2, "Data-driven / grey-box baseline", C["bb"]),
                                       (3, "DeltaMech", C["ours"])]):
        vals = [r[idx] if r[idx] is not None else np.nan for r in rows]
        ax.barh(y + (i - 1) * w, vals, w, color=c, label=lab)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("error (log scale)")
    ax.invert_yaxis()
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "summary.png")); plt.close(fig)


if __name__ == "__main__":
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12,
               fig13, fig14, fig15, fig17, fig18, fig19, summary]:
        try:
            fn()
            print("ok", fn.__name__, flush=True)
        except Exception as e:
            print("skip", fn.__name__, repr(e)[:120], flush=True)
