"""Exp 49: Princeton MagNet -- frequency-dependent loss mechanism from real B,H.

Part A: N87 raw voltage/current measurements, 25 C sine and 70 C trapezoid+DC
bias, 100 operating points each.  B and H are reconstructed with the core
parameters in Test_Info.xlsx (N1=N2=5, Le=0.08206 m, Ae=83e-6 m^2,
Ve=7e-6 m^3).  The loop area is checked against the electrical loss.

Part B: MagNet summary database, 10 materials, measured volumetric loss over
50-794 kHz.  Steinmetz vs hysteresis-only vs hysteresis+eddy-current
separation.  Leave-one-frequency-out and temperature/waveform transfer.

Run: python -P exps/exp49_magnet_loss.py
"""
from __future__ import annotations

import glob
import json
import os

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N87 = os.path.join(ROOT, "data", "magnet", "ext", "magnet-main", "scripts",
                   "data_processing_files_and_example", "N87",
                   "R34.0X20.5X12.5", "Dataset1")
DB = os.path.join(ROOT, "data", "magnet", "ext", "magnet-main", "src",
                  "magnet", "data")

N1 = N2 = 5
LE = 0.08206
AE = 83e-6
VE = 7e-6


# --------------------------------------------------------------------------
# Part A: raw B-H loops
# --------------------------------------------------------------------------
def load_loop(folder, prefix):
    base = os.path.join(N87, folder)
    par = pd.read_csv(os.path.join(base, prefix + "_Parameters.csv"), header=None).values
    V = pd.read_csv(os.path.join(base, prefix + "_Data_Volt.csv"), header=None).dropna(how="all").values
    C = pd.read_csv(os.path.join(base, prefix + "_Data_Curr.csv"), header=None).dropna(how="all").values
    T = pd.read_csv(os.path.join(base, prefix + "_Data_Time.csv"), header=None).dropna(how="all").values
    ts = float(T[0, 1] - T[0, 0])
    f = par[:, 3]
    Bcmd = par[:, 4]
    ns = V.shape[1]
    Trec = ns * ts
    B = np.cumsum(V, axis=1) * ts / (N2 * AE)
    B -= B.mean(axis=1, keepdims=True)
    H = C * N1 / LE
    dB = np.diff(B, axis=1)
    W = np.sum(0.5 * (H[:, 1:] + H[:, :-1]) * dB, axis=1) / (f * Trec)
    P = np.mean(V * C, axis=1) / VE
    Bp = (B.max(axis=1) - B.min(axis=1)) / 2
    # first-harmonic loss angle (B leads H by delta)
    t = np.arange(ns) * ts
    delta = np.empty(len(f))
    for i in range(len(f)):
        w = 2 * np.pi * f[i]
        c, s = np.cos(w * t), np.sin(w * t)
        bb, hh = B[i] - B[i].mean(), H[i] - H[i].mean()
        Bc, Bs = 2 * np.mean(bb * c), 2 * np.mean(bb * s)
        Hc, Hs = 2 * np.mean(hh * c), 2 * np.mean(hh * s)
        phi = np.arctan2(Hs, Hc) - np.arctan2(Bs, Bc)
        delta[i] = -((phi + np.pi) % (2 * np.pi) - np.pi)
    return dict(f=f, Bcmd=Bcmd, B=B, H=H, W=W, P=P, Bp=Bp, delta=delta,
                ts=ts, Trec=Trec)


def log_fit(f, B, W):
    A = np.c_[np.ones(len(f)), np.log(f), np.log(B)]
    c = np.linalg.lstsq(A, np.log(W), rcond=None)[0]
    pred = np.exp(A @ c)
    rel = float(np.exp(np.sqrt(np.mean((np.log(pred) - np.log(W)) ** 2))) - 1)
    return float(c[0]), float(c[1]), float(c[2]), rel


def bootstrap_freq_exp(f, B, W, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(f), len(f))
        A = np.c_[np.ones(len(idx)), np.log(f[idx]), np.log(B[idx])]
        c = np.linalg.lstsq(A, np.log(W[idx]), rcond=None)[0]
        out.append(c[1])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def interp_w(f, B, W, target_f, target_B):
    """Interpolate W(f,B) at target (f,B) log-log, per frequency."""
    fs = np.unique(f)
    vals = []
    for ff in fs:
        m = f == ff
        if m.sum() < 3:
            continue
        bb = B[m]
        ww = W[m]
        o = np.argsort(bb)
        if target_B < bb[o].min() or target_B > bb[o].max():
            continue
        vals.append((ff, float(np.exp(np.interp(np.log(target_B), np.log(bb[o]), np.log(ww[o]))))))
    if not vals:
        return None
    ff = np.array([v[0] for v in vals])
    ww = np.array([v[1] for v in vals])
    return float(np.exp(np.interp(np.log(target_f), np.log(ff), np.log(ww))))


def part_a():
    loops = {}
    for folder, prefix, label in [("25", "0_1_1", "N87 25C sine"),
                                  ("70", "1_2_6", "N87 70C trapezoid+DC")]:
        L = load_loop(folder, prefix)
        c0, a, b, rel = log_fit(L["f"], L["Bp"], L["W"])
        ci = bootstrap_freq_exp(L["f"], L["Bp"], L["W"])
        closure = L["W"] / (L["P"] / L["f"])
        # phase-lag power law
        d = np.maximum(L["delta"], 1e-6)
        Ad = np.c_[np.ones(len(d)), np.log(L["f"]), np.log(L["Bp"])]
        cd = np.linalg.lstsq(Ad, np.log(d), rcond=None)[0]
        loops[label] = dict(
            n=int(len(L["f"])),
            freq_khz=[float(L["f"].min() / 1e3), float(L["f"].max() / 1e3)],
            B_range=[float(L["Bp"].min()), float(L["Bp"].max())],
            closure_median=float(np.median(closure)),
            closure_p10=float(np.percentile(closure, 10)),
            closure_p90=float(np.percentile(closure, 90)),
            Bp_over_Bcmd=float(np.median(L["Bp"] / L["Bcmd"])),
            W_power_law=dict(a=a, b=b, rel_rmse=rel, a_ci95=ci),
            phase_lag_deg=dict(
                min=float(np.degrees(L["delta"].min())),
                max=float(np.degrees(L["delta"].max())),
                median=float(np.degrees(np.median(L["delta"]))),
                freq_exp=float(cd[1]), B_exp=float(cd[2])),
            W=float(np.median(L["W"])),
            P=float(np.median(L["P"])),
        )
        loops[label]["_L"] = L

    # matched-B change of W between 50 and 79 kHz (25 C sine)
    L = loops["N87 25C sine"]["_L"]
    grid = np.unique(np.round(L["Bp"], 4))
    ratios = []
    for b in grid:
        w50 = interp_w(L["f"], L["Bp"], L["W"], 50.1e3, b)
        w79 = interp_w(L["f"], L["Bp"], L["W"], 79.4e3, b)
        if w50 and w79:
            ratios.append(w79 / w50)
    loops["N87 25C sine"]["W79_over_W50_matched_B"] = (
        [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))] if ratios else None)

    # 25 vs 70 C at matched (f,B)
    L25 = loops["N87 25C sine"]["_L"]
    L70 = loops["N87 70C trapezoid+DC"]["_L"]
    ratios = []
    for ff in np.unique(L25["f"]):
        for b in np.unique(np.round(L25["Bp"], 4)):
            a = interp_w(L25["f"], L25["Bp"], L25["W"], ff, b)
            c = interp_w(L70["f"], L70["Bp"], L70["W"], ff, b)
            if a and c:
                ratios.append(c / a)
    loops["N87 25C sine"]["W70_over_W25_matched"] = (
        [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))] if ratios else None)

    for k in loops:
        loops[k].pop("_L", None)
    return loops


# --------------------------------------------------------------------------
# Part B: MagNet database
# --------------------------------------------------------------------------
def load_db(mat):
    with h5py.File(os.path.join(DB, mat + "_database.h5"), "r") as h:
        return h["dataframe/block0_values"][:]


def subset(D, T=25.0, wave="sine", bias=False):
    m = np.abs(D[:, 5] - T) < 0.5
    if wave == "sine":
        m &= (D[:, 3] < 0) & (D[:, 4] < 0)
    elif wave == "trap":
        m &= (D[:, 3] >= 0) & (D[:, 4] >= 0)
    if not bias:
        m &= np.abs(D[:, 2]) < 1e-9
    return D[m]


ALPHAS = np.arange(0.8, 4.001, 0.1)


def fit_se(f, B, P):
    A = np.c_[np.ones(len(f)), np.log(f), np.log(B)]
    c = np.linalg.lstsq(A, np.log(P), rcond=None)[0]
    return lambda ff, BB: np.exp(c[0] + c[1] * np.log(ff) + c[2] * np.log(BB))


def fit_h(f, B, P):
    A = np.c_[np.ones(len(f)), np.log(B)]
    c = np.linalg.lstsq(A, np.log(P) - np.log(f), rcond=None)[0]
    return lambda ff, BB: np.exp(c[0] + np.log(ff) + c[1] * np.log(BB))


def fit_he(f, B, P, excess=False):
    x, y, z = f / 2e5, B / 0.1, P / 1e5
    best = None
    for al in ALPHAS:
        cols = [x * y ** al, x ** 2 * y ** 2]
        if excess:
            cols.append(x ** 1.5 * y ** 1.5)
        X = np.c_[tuple(cols)]
        # weighted NNLS approximates relative error (the loss spans 3 decades)
        c, _ = nnls(X / z[:, None], np.ones(len(z)))
        pred = X @ c
        sse = float(np.sum((np.log(np.maximum(pred, 1e-12)) - np.log(z)) ** 2))
        if best is None or sse < best[0]:
            best = (sse, al, c)
    _, al, c = best

    def fn(ff, BB):
        xx, yy = ff / 2e5, BB / 0.1
        out = c[0] * xx * yy ** al + c[1] * xx ** 2 * yy ** 2
        if excess:
            out = out + c[2] * xx ** 1.5 * yy ** 1.5
        return out * 1e5
    return fn, al, c


def rel_rmse(pred, obs):
    return float(np.sqrt(np.mean(((pred - obs) / obs) ** 2)))


def part_b():
    mats = sorted(os.path.basename(p).replace("_database.h5", "")
                  for p in glob.glob(os.path.join(DB, "*_database.h5")))
    out = {}
    for mat in mats:
        D = load_db(mat)
        S = subset(D, 25.0, "sine", bias=False)
        f, B, P = S[:, 0], S[:, 1], S[:, 6]
        if len(f) < 20:
            continue
        models = {"SE": fit_se, "H": fit_h,
                  "H+E": lambda a, b, c: fit_he(a, b, c, False),
                  "H+E+X": lambda a, b, c: fit_he(a, b, c, True)}
        train = {}
        for name, fn in models.items():
            try:
                res = fn(f, B, P)
                if name.startswith("H+E"):
                    pred, al, co = res
                    train[name] = dict(rel=rel_rmse(pred(f, B), P), alpha=float(al),
                                       coef=[float(v) for v in co])
                else:
                    train[name] = dict(rel=rel_rmse(res(f, B), P))
            except Exception as e:
                train[name] = dict(error=str(e))

        # leave-one-frequency-out
        fs = np.unique(f)
        lofo = {name: [] for name in models}
        for ff in fs:
            te = f == ff
            if te.sum() < 3 or (~te).sum() < 20:
                continue
            for name, fn in models.items():
                try:
                    res = fn(f[~te], B[~te], P[~te])
                    pred = res[0](f[te], B[te]) if name.startswith("H+E") else res(f[te], B[te])
                    lofo[name].append(rel_rmse(pred, P[te]))
                except Exception:
                    pass
        lofo_med = {k: float(np.median(v)) for k, v in lofo.items() if v}

        # temperature transfer: train 25C sine -> 70C sine (no bias)
        T70 = subset(D, 70.0, "sine", bias=False)
        trans = {}
        beta = None
        if len(T70) > 10:
            ft, Bt, Pt = T70[:, 0], T70[:, 1], T70[:, 6]
            keep = ((ft >= f.min()) & (ft <= f.max()) & (Bt >= B.min()) & (Bt <= B.max()))
            ft, Bt, Pt = ft[keep], Bt[keep], Pt[keep]
            for name, fn in models.items():
                try:
                    res = fn(f, B, P)
                    pred = res[0](ft, Bt) if name.startswith("H+E") else res(ft, Bt)
                    trans["T70_" + name] = float(np.median(np.abs(pred - Pt) / Pt))
                except Exception:
                    pass
            # simple Arrhenius-like temperature prefactor from matched (f,B)
            ts, ratios = [], []
            for T in (50.0, 70.0, 90.0):
                TT = subset(D, T, "sine", bias=False)
                if len(TT) < 10:
                    continue
                rr = []
                # match each 25C point to the nearest same-(f,B) point
                for row in S[:: max(1, len(S) // 60)]:
                    j = np.argmin(np.abs(TT[:, 0] - row[0]) / row[0]
                                  + np.abs(TT[:, 1] - row[1]) / row[1] * 20)
                    if (abs(TT[j, 0] - row[0]) / row[0] < 0.01
                            and abs(TT[j, 1] - row[1]) / row[1] < 0.02):
                        rr.append(TT[j, 6] / row[6])
                if len(rr) >= 3:
                    ts.append(T - 25.0)
                    ratios.append(float(np.median(rr)))
            if len(ts) >= 2:
                beta = float(np.polyfit(ts, np.log(ratios), 1)[0])
                res = models["H+E"](f, B, P)
                pred = res[0](ft, Bt)
                trans["T70_H+E_tempcorr"] = float(
                    np.median(np.abs(pred * np.exp(beta * 45.0) - Pt) / Pt))

        # waveform transfer: train 25C sine -> 25C symmetric trapezoid, no bias
        TR = subset(D, 25.0, "trap", bias=False)
        TR = TR[np.abs(TR[:, 3] - TR[:, 4]) < 0.05]
        if len(TR) > 10:
            ft, Bt, Pt = TR[:, 0], TR[:, 1], TR[:, 6]
            keep = ((ft >= f.min()) & (ft <= f.max()) & (Bt >= B.min()) & (Bt <= B.max()))
            ft, Bt, Pt = ft[keep], Bt[keep], Pt[keep]
            for name, fn in models.items():
                try:
                    res = fn(f, B, P)
                    pred = res[0](ft, Bt) if name.startswith("H+E") else res(ft, Bt)
                    trans["trap_" + name] = float(np.median(np.abs(pred - Pt) / Pt))
                except Exception:
                    pass

        # eddy fraction at 200 kHz, 0.1 T from H+E coefficients
        eddy = None
        if "H+E" in train and "coef" in train["H+E"]:
            co = train["H+E"]["coef"]
            al = train["H+E"]["alpha"]
            ph = co[0] * (200e3 / 2e5) * (0.1 / 0.1) ** al
            pe = co[1] * (200e3 / 2e5) ** 2 * (0.1 / 0.1) ** 2
            eddy = float(pe / (ph + pe)) if ph + pe > 0 else None

        out[mat] = dict(n=int(len(f)), n_freq=int(len(fs)),
                        freq_khz=[float(f.min() / 1e3), float(f.max() / 1e3)],
                        train=train, lofo_median=lofo_med,
                        eddy_fraction_200k_100mT=eddy, temperature_beta=beta,
                        transfer=trans)
    return out


if __name__ == "__main__":
    res = dict(part_a=part_a(), part_b=part_b())
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp49_magnet_loss.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res["part_a"], indent=2))
    print("\nPart B summary")
    for mat, r in res["part_b"].items():
        print(mat, r["n"], r["n_freq"], "LOFO", r["lofo_median"],
              "eddy", r["eddy_fraction_200k_100mT"], "trans", r["transfer"])
    print("wrote results/exp49_magnet_loss.json")
