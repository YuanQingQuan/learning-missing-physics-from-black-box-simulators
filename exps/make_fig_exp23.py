"""Figure for exp23: DeltaMech on real Cub flight data."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")

C_REF = "#1a1a1a"
C_BASE = "#9a9a9a"
C_OURS = "#2166ac"


def main():
    d = json.load(open(os.path.join(RES, "exp23_cub_real.json")))
    seeds = [r["seed"] for r in d]
    man = d[0]
    cases = list(man["cases"].keys())
    held = [c for c in cases if "stall" not in c and not c.startswith("train_")]
    stall = [c for c in cases if "stall" in c]

    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.0], wspace=0.45)

    z = np.load(os.path.join(RES, f"exp23_traj_seed{seeds[0]}.npz"))
    for k in range(2):
        idx = k
        ax = fig.add_subplot(gs[0, k])
        t = z[f"h{idx}_t"]
        ref = np.degrees(z[f"h{idx}_ref"][:, 2])
        base = np.degrees(z[f"h{idx}_base"][:, 2])
        ours = np.degrees(z[f"h{idx}_ours"][:, 2])
        t0 = t[0]
        ax.plot(t - t0, ref, color=C_REF, lw=1.2, label="flight data")
        ax.plot(t - t0, base, color=C_BASE, lw=1.1, ls="--", label="legacy prior")
        ax.plot(t - t0, ours, color=C_OURS, lw=1.1, label="DeltaMech")
        ax.set_xlabel("t (s)", fontsize=8)
        ax.set_ylabel(r"pitch angle $\theta$ (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{'ab'[k]}  held-out manoeuvre {k + 1}", loc="left", fontsize=8.5)
        ax.grid(alpha=0.25, lw=0.5)
        if k == 0:
            ax.legend(fontsize=6.2, loc="lower left", frameon=False)

    # panel c: median error per record
    ax = fig.add_subplot(gs[0, 2])
    labels, bmed, omed = [], [], []
    for c in held + stall:
        labels.append(("held" if c in held else "stall") + str((held + stall).index(c) + 1))
        bmed.append(np.median([r["cases"][c]["base_both"] for r in d]))
        omed.append(np.median([r["cases"][c]["ours_both"] for r in d]))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, bmed, 0.4, color=C_BASE, label="prior")
    ax.bar(x + 0.2, omed, 0.4, color=C_OURS, label="DeltaMech")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5, rotation=0)
    ax.set_ylabel(r"relative $L_2$ over record", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("c  full-record error (3 seeds)", loc="left", fontsize=8.5)
    ax.grid(alpha=0.25, axis="y", lw=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    for xi, (b, o) in enumerate(zip(bmed, omed)):
        ax.text(xi, max(b, o) * 1.02, f"{b / max(o, 1e-9):.1f}×", ha="center",
                fontsize=6, color="#333")

    out = os.path.join(FIG, "exp23_cub_real.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("[fig]", out)


if __name__ == "__main__":
    main()
