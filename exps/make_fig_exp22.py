"""Figure for exp22: longitudinal aircraft, missing induced-drag polar + Cmq."""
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
AC_SCALE = np.array([70.0, 0.1, 0.1, 0.1, 0.05])

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})


def main():
    d = json.load(open(os.path.join(RES, "exp22_aircraft.json")))
    s = d["summary"]
    z = np.load(os.path.join(RES, "exp22_traj_seed0.npz"))
    t = np.arange(z["ref"].shape[1]) * 0.1
    i = 0
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))

    ax[0].plot(t, z["ref"][i, :, 0] * AC_SCALE[0], "k", lw=1.6, label="reference")
    ax[0].plot(t, z["base"][i, :, 0] * AC_SCALE[0], "--", color="#888", lw=1.3,
               label="frozen prior")
    ax[0].plot(t, z["bb"][i, :, 0] * AC_SCALE[0], ":", color="#c98b2e", lw=1.3,
               label="black-box net")
    ax[0].plot(t, z["ours"][i, :, 0] * AC_SCALE[0], color="#1f6fb4", lw=1.6,
               label="DeltaMech")
    ax[0].set_xlabel("t (s)")
    ax[0].set_ylabel("airspeed V (m/s)")
    ax[0].legend(frameon=False, fontsize=7.5)
    ax[0].set_title("a  speed divergence from missing induced drag", loc="left", fontsize=8.5)

    ax[1].plot(t, z["ref"][i, :, 2] * AC_SCALE[2], "k", lw=1.6)
    ax[1].plot(t, z["base"][i, :, 2] * AC_SCALE[2], "--", color="#888", lw=1.3)
    ax[1].plot(t, z["bb"][i, :, 2] * AC_SCALE[2], ":", color="#c98b2e", lw=1.3)
    ax[1].plot(t, z["ours"][i, :, 2] * AC_SCALE[2], color="#1f6fb4", lw=1.6)
    ax[1].set_xlabel("t (s)")
    ax[1].set_ylabel("pitch rate q (rad/s)")
    ax[1].set_title("b  pitch response without $C_{m_q}$", loc="left", fontsize=8.5)

    labels = ["base", "blackbox", "ours"]
    x = np.arange(len(labels))
    w = 0.36
    te = [s["rel_l2_test"][k + "_median"] for k in labels]
    ho = [s["rel_l2_heldout"][k + "_median"] for k in labels]
    ax[2].bar(x - w / 2, te, w, color="#9fb9d0", label="seen elevator settings")
    ax[2].bar(x + w / 2, ho, w, color="#1f6fb4", label="held-out settings")
    ax[2].set_xticks(x, labels)
    ax[2].set_ylabel("median relative $L_2$")
    ax[2].legend(frameon=False, fontsize=7.2, ncol=2, loc="upper center",
                 bbox_to_anchor=(0.5, -0.16))
    ax[2].set_title("c  5-seed rollout error", loc="left", fontsize=8.5)
    ax[2].text(0.03, 0.97,
               f"recovered $k$ = {s['recovered']['B_k_median']:.5f} (true 0.055)\n"
               f"recovered $C_{{m_q}}$ = {s['recovered']['B_Cmq_median']:.4f} (true -11.0)",
               transform=ax[2].transAxes, va="top", fontsize=7.0,
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))

    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "exp22_aircraft.png")
    fig.savefig(out, bbox_inches="tight")
    print("[fig]", out)


if __name__ == "__main__":
    main()
