"""exp30 - real satellite magnetometer data (NASA MAGSAT, CDAWeb) vs IGRF.

Data  : https://cdaweb.gsfc.nasa.gov/pub/data/magsat/mag/YY_MM_DD.dat
        0.5 s vector field, 300-600 km, 90 deg inclination, Nov 1979 - May 1980.
        Columns: ms-of-day, geocentric lat, lon, r (km), BN, BE, BV (nT, BV down),
        attitude flag. 6 s subsample -> ~6 000 samples/day, full-orbit coverage.
Prior : IGRF-14 main field (internal sources only), geocentric evaluation
        (ppigrf.igrf_gc) -- the standard legacy model of the geomagnetic field.
Missing: external current systems (ring current, magnetopause, field-aligned
        currents) plus crustal and instrument terms; tens of nT, structured in
        magnetic local time and latitude.
Metric: vector RMSE of the residual on held-out days (the field never sees the
        test days during training).

run: python exps/exp30_sat.py --seeds 3
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import ppigrf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.realfield import Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = ["ms", "lat", "lon", "r", "bn", "be", "bv", "flag"]


def load_day(path, step=12):
    d = pd.read_csv(path, names=COLS, sep=r"\s+", engine="python", on_bad_lines="skip")
    d = d.apply(pd.to_numeric, errors="coerce").dropna().iloc[::step].reset_index(drop=True)
    yy, mm, dd = os.path.basename(path)[:8].split("_")
    year = 2000 + int(yy) if int(yy) < 50 else 1900 + int(yy)
    t0 = dt.datetime(year, int(mm), int(dd))
    d["date"] = t0 + pd.to_timedelta(d["ms"], unit="ms")
    return d


def igrf_residual(d):
    # IGRF varies by ~0.03 nT/day: one epoch per day is exact to well below 1 nT
    epoch = d.date.iloc[len(d) // 2].to_datetime64()
    Br, Bt, Bp = ppigrf.igrf_gc(d.r.values, 90.0 - d.lat.values, d.lon.values, epoch)
    Br, Bt, Bp = np.ravel(Br), np.ravel(Bt), np.ravel(Bp)
    Bn, Be, Bv = -Bt, Bp, -Br          # ppigrf: Br outward, Bt southward
    return np.stack([d.bn.values - Bn, d.be.values - Be, d.bv.values - Bv], 1)


def feats(d):
    lat = np.deg2rad(d.lat.values)
    lon = np.deg2rad(d.lon.values)
    ut = (d.ms.values / 3.6e6) % 24.0
    mlt = np.deg2rad(((ut + d.lon.values / 15.0) % 24.0) * 15.0)
    dip = 2 * lat  # crude dipole tilt proxy of the field direction
    return np.stack([np.cos(lat), np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon),
                     np.cos(dip), np.sin(dip),
                     (d.r.values - 6700.0) / 200.0,
                     np.cos(mlt), np.sin(mlt), np.cos(2 * mlt), np.sin(2 * mlt)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--step", type=int, default=12)
    ap.add_argument("--out", default="results/exp30_sat.json")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(ROOT, "data/magsat/*.dat"))
                   if os.path.getsize(f) > 5e6)
    days = []
    for f in files:
        d = load_day(f, args.step)
        d["res"] = np.nan
        days.append((os.path.basename(f)[:8], d, igrf_residual(d)))
    print(f"days={len(days)} total={sum(len(d) for _, d, _ in days)}", flush=True)

    idx = np.arange(len(days))
    tr = idx % 3 != 2
    te = ~tr
    X = lambda ii: np.concatenate([feats(days[i][1]) for i in np.where(ii)[0]])
    R = lambda ii: np.concatenate([days[i][2] for i in np.where(ii)[0]])
    Xtr, Rtr, Xte, Rte = X(tr), R(tr), X(te), R(te)
    rms0 = np.sqrt((Rte ** 2).mean())
    print(f"test residual rms={rms0:.1f} nT  per-comp="
          f"{np.round(np.sqrt((Rte**2).mean(0)),1).tolist()}", flush=True)

    # linear smooth baseline
    A = np.c_[Xtr, np.ones(len(Xtr))]
    Ate = np.c_[Xte, np.ones(len(Xte))]
    lam = 1e-6 * np.trace(A.T @ A) / A.shape[1]
    Wl = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Rtr)
    rl = np.sqrt((((Ate @ Wl) - Rte) ** 2).mean())
    print(f"linear smooth: {rms0:.1f} -> {rl:.1f} nT ({rms0/rl:.2f}x)", flush=True)

    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32)
    Rtr_t = torch.as_tensor(Rtr, dtype=torch.float32)
    Xte_t = torch.as_tensor(Xte, dtype=torch.float32)
    sc = float(np.sqrt((Rte ** 2).mean()))
    out = []
    for sd in range(args.seeds):
        torch.manual_seed(sd)
        fld = Field(Xtr.shape[1], 3, hidden=args.hidden, depth=args.depth)
        opt = torch.optim.Adam(fld.parameters(), args.lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        rng = np.random.default_rng(sd)
        for ep in range(args.epochs):
            i = rng.choice(len(Xtr_t), size=min(8192, len(Xtr_t)), replace=False)
            loss = (((fld(Xtr_t[i]) - Rtr_t[i]) / sc) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fld.parameters(), 5.0)
            opt.step(); sch.step()
            if (ep + 1) % 100 == 0:
                with torch.no_grad():
                    p = fld(Xtr_t).numpy()
                rt = np.sqrt(((p - Rtr) ** 2).mean())
                print(f"  s{sd} ep{ep+1} train rms={rt:.1f} nT", flush=True)
        with torch.no_grad():
            pred = Xte_t.numpy()  # placeholder to keep shapes explicit
            p = fld(Xte_t).numpy()
        rms = np.sqrt(((p - Rte) ** 2).mean())
        print(f"seed{sd}: {rms0:.1f} -> {rms:.1f} nT ({rms0/rms:.2f}x)  "
              f"per-comp={np.round(np.sqrt(((p-Rte)**2).mean(0)),1).tolist()}", flush=True)
        # per test day
        k = 0
        per = []
        for i in np.where(te)[0]:
            n = len(days[i][1]); rr = days[i][2]; pp = p[k:k + n]; k += n
            per.append({"day": days[i][0], "n": int(n),
                        "base": float(np.sqrt((rr ** 2).mean())),
                        "ours": float(np.sqrt(((pp - rr) ** 2).mean()))})
        for e in per:
            print(f"    {e['day']} n={e['n']:5d} {e['base']:6.1f} -> {e['ours']:6.1f} "
                  f"({e['base']/max(e['ours'],1e-9):.2f}x)", flush=True)
        out.append({"seed": sd, "rmse": float(rms), "per_day": per})
        torch.save(fld.state_dict(), os.path.join(ROOT, f"results/exp30_sat_s{sd}.pt"))

    json.dump({"days": [d[0] for d in days], "n_total": int(sum(len(d) for _, d, _ in days)),
               "rmse_base": float(rms0), "rmse_linear": float(rl),
               "runs": out}, open(os.path.join(ROOT, args.out), "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

