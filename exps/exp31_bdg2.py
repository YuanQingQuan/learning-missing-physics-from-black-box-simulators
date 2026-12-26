"""exp31 - BDG2 building load: ASHRAE change-point baseline vs learned correction.

Prior A: 5-parameter change-point model in outdoor temperature (the standard
         ASHRAE Guideline 14 baseline, no schedule information at all).
Prior B: same + hour-of-week harmonics (a strong practitioner baseline).
Missing: occupancy schedule, solar gains, thermal mass -- none of them are in
         either baseline; the correction field is the only part that sees the
         hour, the weekday and the cloud cover.
Data   : BDG2 (Zenodo 3887306), hourly electricity meters + weather.csv.
Metric : relative RMSE on the last 4 months of the year.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.realfield import Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data/bdg2/buds-lab-building-data-genome-project-2-3d0cbaf/data")


def changepoint(T, E):
    best = None
    for Tc in np.arange(12, 25, 1.0):
        for Th in np.arange(6, 20, 1.0):
            if Th >= Tc:
                continue
            X = np.stack([np.ones_like(T), np.maximum(0, T - Tc), np.maximum(0, Th - T)], 1)
            c, *_ = np.linalg.lstsq(X, E, rcond=None)
            s = float(((E - X @ c) ** 2).mean())
            if best is None or s < best[0]:
                best = (s, c, Tc, Th)
    _, c, Tc, Th = best
    X = np.stack([np.ones_like(T), np.maximum(0, T - Tc), np.maximum(0, Th - T)], 1)
    return X @ c, (c, Tc, Th)


def how_basis(ts):
    h = ts.hour.values + ts.minute.values / 60.0
    d = ts.dayofweek.values
    k = (d * 24 + h) / 168.0 * 2 * np.pi
    return np.stack([np.cos(k), np.sin(k), np.cos(2 * k), np.sin(2 * k),
                     np.cos(3 * k), np.sin(3 * k)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbuild", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="results/exp31_bdg2.json")
    args = ap.parse_args()

    meta = pd.read_csv(os.path.join(BASE, "metadata/metadata.csv"))
    print("metadata cols", list(meta.columns)[:8], flush=True)
    site_counts = meta.groupby("site_id").size().sort_values(ascending=False)
    site = site_counts.index[0]
    bids = meta[meta.site_id == site].building_id.tolist()
    print(f"site={site} buildings={len(bids)}", flush=True)

    W = pd.read_csv(os.path.join(BASE, "weather/weather.csv"), parse_dates=["timestamp"])
    W = W[W.site_id == site].drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
    print("weather", W.shape, list(W.columns)[:6], flush=True)

    keep = set(map(str, bids))
    E = pd.read_csv(os.path.join(BASE, "meters/cleaned/electricity_cleaned.csv"),
                    index_col=0, usecols=lambda c: (c in keep) or c == "timestamp", parse_dates=True)
    E.index = pd.DatetimeIndex(E.index)
    E = E.sort_index()
    print("elec", E.shape, E.index[0], E.index[-1], flush=True)

    T = W["airTemperature"].reindex(E.index).interpolate(limit_direction="both")
    cloud = W["cloudCoverage"].reindex(E.index).interpolate(limit_direction="both") if "cloudCoverage" in W else pd.Series(0.0, index=E.index)
    ts = pd.DatetimeIndex(E.index)

    rows = []
    Tv = T.values.astype(float)
    cv = cloud.values.astype(float)
    for b in bids:
        yv = E[b].values.astype(float)
        ok = np.isfinite(yv) & np.isfinite(Tv)
        if ok.mean() < 0.9:
            continue
        y = yv[ok]
        Tt = Tv[ok]
        cl = cv[ok]
        tt = E.index[ok]
        n = len(y)
        cut = int(n * 2 / 3)
        pa_tr, (ca, Tca, Tha) = changepoint(Tt[:cut], y[:cut])
        pa = np.stack([np.ones_like(Tt), np.maximum(0, Tt - Tca), np.maximum(0, Tha - Tt)], 1) @ ca
        # prior B: change point + hour-of-week
        H = how_basis(tt)
        XB = np.c_[np.ones(n), np.maximum(0, Tt - 18.0), np.maximum(0, 10.0 - Tt), H]
        wB, *_ = np.linalg.lstsq(XB[:cut], y[:cut], rcond=None)
        pb = XB @ wB
        rows.append(dict(b=b, n=n, y=y, T=Tt, cl=cl, ts=tt, pa=pa, pb=pb,
                         hour=tt.hour.values + tt.minute.values / 60.0,
                         dow=tt.dayofweek.values, cut=cut))
        if len(rows) >= args.nbuild:
            break
    print("usable buildings", [(r["b"], r["n"]) for r in rows], flush=True)

    for r in rows:
        cut = r["cut"]
        y, pa, pb = r["y"], r["pa"], r["pb"]
        ra = np.sqrt(((pa[cut:] - y[cut:]) ** 2).mean()) / np.sqrt((y[cut:] ** 2).mean())
        rb = np.sqrt(((pb[cut:] - y[cut:]) ** 2).mean()) / np.sqrt((y[cut:] ** 2).mean())
        r["relA"], r["relB"] = float(ra), float(rb)
        print(f"  {r['b']}: n={len(y)} relA={ra:.3f} relB={rb:.3f}", flush=True)

    out = []
    for r in rows:
        y, pa, cut = r["y"], r["pa"], r["cut"]
        H = how_basis(r["ts"])
        F = np.stack([r["T"] / 30.0, H[:, 0], H[:, 1], H[:, 2], H[:, 3], H[:, 4], H[:, 5],
                      r["cl"] / 10.0, pa / max(1e-9, np.sqrt((y ** 2).mean()))], 1)
        Xtr, ytr = F[:cut], y[:cut] - pa[:cut]
        Xte = F[cut:]
        scale = float(np.sqrt((ytr ** 2).mean())) + 1e-9
        flds = []
        for sd in range(args.seeds):
            torch.manual_seed(sd)
            fld = Field(Xtr.shape[1], 1, hidden=64, depth=2)
            opt = torch.optim.Adam(fld.parameters(), 2e-3)
            Xt = torch.as_tensor(Xtr, dtype=torch.float32)
            yt = torch.as_tensor(ytr / scale, dtype=torch.float32)[:, None]
            for ep in range(args.epochs):
                loss = ((fld(Xt) - yt) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                p = fld(torch.as_tensor(Xte, dtype=torch.float32)).numpy()[:, 0] * scale
            flds.append(p)
        pred = np.mean(flds, 0)
        yte = y[cut:]
        rel0 = np.sqrt(((pa[cut:] - yte) ** 2).mean()) / np.sqrt((yte ** 2).mean())
        rel1 = np.sqrt(((pa[cut:] + pred - yte) ** 2).mean()) / np.sqrt((yte ** 2).mean())
        print(f"  {r['b']}: change-point {rel0:.3f} -> +field {rel1:.3f} ({rel0/max(rel1,1e-9):.2f}x)",
              flush=True)
        out.append({"b": r["b"], "n": int(len(y)), "rel_cp": float(rel0), "rel_field": float(rel1)})
    json.dump(out, open(os.path.join(ROOT, args.out), "w"), indent=1)
    print("saved", args.out, flush=True)

    r = rows[0]
    print("building", r["b"], "used for the first correction run", flush=True)


if __name__ == "__main__":
    main()



