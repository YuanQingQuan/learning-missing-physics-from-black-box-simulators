"""Exp 14: cross-cell zero-shot battery ageing transfer (REAL NASA data).

Main line + generalisation: the frozen ECM prior and the learned voltage-defect
closure are identified on cell B0005 only, then transferred *zero-shot* to three
unseen cells (B0006 / B0007 / B0018) with no target-cell training.  This mirrors
the cross-basin PUB argument of exp12 on a second real-data domain: the recovered
mechanism (ageing-dependent voltage defect) must generalise across physical
units, not just fit one cell.

Baselines per target cell:
  base   = frozen B0005 ECM applied to the target (no correction).
  ours   = frozen B0005 ECM + frozen B0005 defect closure (zero-shot).
  bb     = black-box MLP trained on B0005 (measurements -> voltage), transferred.
  selfcal= ECM re-fitted on the target's OWN early cycles (calibration oracle,
           labelled as such; shows what target-specific calibration buys).
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import MLP, set_seed
from dmech.battery import discharge_grid
import exps.exp11_battery as e11

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TARGETS = ["B0006", "B0007", "B0018"]


def load_battery(name, n=200):
    m = sio.loadmat(os.path.join(DATA, f"{name}.mat"), squeeze_me=True, struct_as_record=False)
    cycles = []
    for c in m[name].cycle:
        if str(c.type).strip() != "discharge":
            continue
        d = c.data
        t = np.asarray(d.Time, float); V = np.asarray(d.Voltage_measured, float)
        I = np.asarray(d.Current_measured, float); T = np.asarray(d.Temperature_measured, float)
        cap = float(getattr(d, "Capacity", np.nan))
        if len(t) < 20 or not np.isfinite(cap):
            continue
        # NASA B0006/B0007 contain non-monotonic time stamps in a few cycles;
        # discharge_grid integrates Q=cumsum(-I dt) and interpolates on Q, so a
        # negative dt makes the RC exponential exp(-dt/tau) overflow and the
        # frozen-prior voltage explode (~1e8).  Sort by time and drop duplicate
        # / backward stamps so every target cycle is on a strictly increasing
        # grid, exactly like the source cell.  This is data sanitisation, not a
        # change to the evaluation protocol.
        order = np.argsort(t, kind="stable")
        t, V, I, T = t[order], V[order], I[order], T[order]
        keep = np.concatenate([[True], np.diff(t) > 1e-9])
        t, V, I, T = t[keep], V[keep], I[keep], T[keep]
        if len(t) < 20:
            continue
        cycles.append(dict(t=t, V=V, I=I, T=T, capacity=cap))
    q0 = cycles[0]["capacity"]
    out = [g for g in (discharge_grid(c, n, "rated", q0) for c in cycles) if g is not None]
    return out, q0


def run(seed=0, quick=False):
    set_seed(seed)
    # ---- source cell B0005: identify ECM + defect closure + black-box ----
    rated, q0 = e11.build_dataset(os.path.join(DATA, "B0005.mat"), n=200, convention="rated")
    tr_idx = list(range(0, 134))
    p = e11.fit_ecm([rated[i] for i in tr_idx])
    Xf, Xb, Y, V = e11.build_X(rated, tr_idx, p)
    xsc_f = torch.tensor([0.05, 4.0, 1.0, 30.0, 2.0, 1.0])
    xsc_b = torch.tensor([1.0, 30.0, 2.0, 1.0])
    epochs = 1500 if quick else 6000
    net = MLP(6, 1, width=128, depth=3, in_scale=xsc_f, out_scale=1.0)
    e11._train_mlp(net, Xf, Y, epochs)
    bb = MLP(4, 1, width=128, depth=3, in_scale=xsc_b, out_scale=1.0, zero_init=False)
    e11._train_mlp(bb, Xb, V, epochs)
    print("source B0005 ECM+closure trained", flush=True)

    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    results = []
    for name in TARGETS:
        tgt, tq0 = load_battery(name)
        ntot = len(tgt)
        # Zero-shot: frozen source ECM + closure.  The ageing coordinate is the
        # cycle index divided by the SOURCE cell's nominal life (168), the same
        # scale used when the closure was trained.  The old code divided by the
        # target cell's own ntot, i.e. it used the target's total lifetime --
        # information that is not available at deployment and differs per cell.
        rows = []
        for i in range(ntot):
            g = tgt[i]
            vb, vrc = e11.simulate_vb(g, p)
            F = torch.tensor(e11.feat_full(g, i, vrc, vb)); F[:, 5] = i / e11.N_CYCLE_TOTAL
            B = torch.tensor(e11.feat_bb(g, i)); B[:, 3] = i / e11.N_CYCLE_TOTAL
            with torch.no_grad():
                vo = vb + net(F)[:, 0].numpy()
                vd = bb(B)[:, 0].numpy()
            rows.append(dict(cycle=i, base=rmse(vb, g["V"]), ours=rmse(vo, g["V"]),
                             bb=rmse(vd, g["V"])))
        # calibration oracle: ECM re-fitted on the target's first 40 cycles
        selfcal_p = e11.fit_ecm(tgt[:40])
        sc = []
        for i in range(ntot):
            g = tgt[i]
            vb, _ = e11.simulate_vb(g, selfcal_p)
            sc.append(rmse(vb, g["V"]))
        # late-life test window (last 20 cycles) is the extrapolation regime
        late = rows[-20:]
        res = dict(cell=name, n_cycles=ntot, q0=float(tq0),
                   mean_base=float(np.mean([r["base"] for r in rows])),
                   mean_ours=float(np.mean([r["ours"] for r in rows])),
                   mean_bb=float(np.mean([r["bb"] for r in rows])),
                   mean_selfcal=float(np.mean(sc)),
                   late_base=float(np.mean([r["base"] for r in late])),
                   late_ours=float(np.mean([r["ours"] for r in late])),
                   late_bb=float(np.mean([r["bb"] for r in late])),
                   late_selfcal=float(np.mean(sc[-20:])),
                   wins_vs_base=int(sum(r["ours"] < r["base"] for r in rows)),
                   wins_vs_bb=int(sum(r["ours"] < r["bb"] for r in rows)),
                   rows=rows)
        results.append(res)
        print(f"{name}: base {res['mean_base']:.4f} ours {res['mean_ours']:.4f} "
              f"bb {res['mean_bb']:.4f} selfcal {res['mean_selfcal']:.4f} "
              f"| late ours {res['late_ours']:.4f} base {res['late_base']:.4f} "
              f"| wins {res['wins_vs_base']}/{ntot}", flush=True)
    return dict(seed=seed, source="B0005", targets=results)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    sd = [int(a.split("=")[1]) for a in sys.argv if a.startswith("seed=")]
    seeds = sd if sd else ((0,) if quick else (0,))
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp14.json"), "w") as f:
        json.dump(out, f, indent=2)