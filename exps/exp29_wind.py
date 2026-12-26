"""exp29 - real wind-turbine SCADA (IET-OST Aventa AV-7, 6.2 kW, 12.9 m rotor, 1 Hz).

Source : Zenodo 15700928, Aventa_AV7_IET_OST_SCADA.csv (2.98 GB); a 50 MB window at
         byte offset 1.492e9 (2022 summer, 33% of the rows in production) was sliced
         out with HTTP Range requests -> 20 contiguous production blocks, 130 390 s
         of training data and 81 260 s of held-out data.

Prior  : the standard manufacturer power curve, P = c0 + c1 v + c2 v^2 + c3 v^3
         (least squares on the training blocks, clipped at zero). This is the model
         every wind analyst uses; it knows nothing about the rotor or the nacelle.

Missing: rotor-side state (tip-speed ratio), pitch scheduling and yaw misalignment.
         All three are measured, but absent from the power curve; the correction
         field is the only part of the model that sees them, and the ablation adds
         them one at a time.

Metric : relative RMSE on the held-out blocks (steady-state power mapping).

run: python exps/exp29_wind.py --seeds 3
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.realfield import Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDR = ['Datetime', 'RotorSpeed', 'GeneratorSpeed', 'GeneratorTemperature', 'WindSpeed',
       'PowerOutput', 'SpeiseSpannung', 'StatusAnlage', 'MaxWindHeute',
       'offsetWindDirection', 'PitchDeg']
RATED, R = 6.2, 6.45


def load_blocks(path, min_len=300):
    df = pd.read_csv(path, header=None, names=HDR, on_bad_lines='skip')
    for c in HDR[1:]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    t = pd.to_datetime(df.Datetime, format='mixed', errors='coerce')
    df['t'] = t.astype('int64') / 1e9
    df = df.dropna(subset=['t', 'RotorSpeed', 'WindSpeed', 'PowerOutput', 'PitchDeg',
                           'offsetWindDirection'])
    run = df[(df.RotorSpeed > 20) & (df.PowerOutput > 0.05)].reset_index(drop=True)
    cut = np.where(np.diff(run.t.values) > 1.5)[0] + 1
    blocks = []
    for seg in np.split(np.arange(len(run)), cut):
        if len(seg) < min_len:
            continue
        d = run.iloc[seg]
        blocks.append({"V": d.WindSpeed.values, "OM": d.RotorSpeed.values * 2 * np.pi / 60.0,
                       "B": d.PitchDeg.values, "G": d.offsetWindDirection.values,
                       "Y": d.PowerOutput.values})
    return blocks


def feats(b, use):
    out = [b["V"] / 10.0]
    if "om" in use:
        out.append(b["OM"] / 10.0)
    if "b" in use:
        out.append(b["B"] / 30.0)
    if "g" in use:
        out.append(b["G"] / 90.0)
    return np.stack(out, 1)


def prior_fit(V, Y):
    X = np.stack([np.ones_like(V), V, V ** 2, V ** 3], 1)
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return c


def prior_pred(c, V):
    return np.maximum(0.0, c[0] + c[1] * V + c[2] * V ** 2 + c[3] * V ** 3)


def build_X(blocks, use, P):
    out, i = [], 0
    for b in blocks:
        n = len(b["Y"])
        out.append(np.concatenate([feats(b, use), P[i:i + n, None] / RATED], 1))
        i += n
    return np.concatenate(out)


def train(blocks, use, P, r, seeds, epochs, hidden=64, depth=2, bs=4096, lr=3e-3):
    X = build_X(blocks, use, P)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    Rt = torch.as_tensor(r, dtype=torch.float32)[:, None]
    sc = float(np.sqrt((r ** 2).mean())) + 1e-9
    out = []
    for sd in seeds:
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        fld = Field(X.shape[1], 1, hidden=hidden, depth=depth)
        opt = torch.optim.Adam(fld.parameters(), lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            idx = rng.choice(len(Xt), size=min(bs, len(Xt)), replace=False)
            loss = (((fld(Xt[idx]) - Rt[idx]) / sc) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fld.parameters(), 5.0)
            opt.step(); sch.step()
        out.append(fld)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", default="results/exp29_wind.json")
    ap.add_argument("--agg", type=int, default=1, help="block-average length in seconds")
    args = ap.parse_args()

    blocks = load_blocks(os.path.join(ROOT, "data/wind/aventa_mid.csv"))
    if args.agg > 1:
        blocks = [{"V": b["V"][:len(b["V"]) // args.agg * args.agg].reshape(-1, args.agg).mean(1),
                   "OM": b["OM"][:len(b["OM"]) // args.agg * args.agg].reshape(-1, args.agg).mean(1),
                   "B": b["B"][:len(b["B"]) // args.agg * args.agg].reshape(-1, args.agg).mean(1),
                   "G": b["G"][:len(b["G"]) // args.agg * args.agg].reshape(-1, args.agg).mean(1),
                   "Y": b["Y"][:len(b["Y"]) // args.agg * args.agg].reshape(-1, args.agg).mean(1)}
                  for b in blocks]
        blocks = [b for b in blocks if len(b["Y"]) >= 30]
    ntr = int(0.6 * len(blocks))
    tr, te = blocks[:ntr], blocks[ntr:]
    Vtr = np.concatenate([b["V"] for b in tr]); Ytr = np.concatenate([b["Y"] for b in tr])
    Vte = np.concatenate([b["V"] for b in te]); Yte = np.concatenate([b["Y"] for b in te])
    c = prior_fit(Vtr, Ytr)
    Ptr, Pte = prior_pred(c, Vtr), prior_pred(c, Vte)
    base = float(np.sqrt((Yte ** 2).mean()))
    rms0 = float(np.sqrt(((Pte - Yte) ** 2).mean()))
    print(f"blocks={len(blocks)} train={len(tr)} test={len(te)} train_s={len(Ytr)} test_s={len(Yte)}",
          flush=True)
    print(f"power curve c={np.round(c, 5).tolist()}", flush=True)
    print(f"prior rel-rmse train={np.sqrt(((Ptr-Ytr)**2).mean())/np.sqrt((Ytr**2).mean()):.3f} "
          f"test={rms0/base:.3f}", flush=True)
    print(f"wind p5/p50/p95={np.round(np.percentile(Vtr,[5,50,95]),2).tolist()} m/s  "
          f"power p5/p50/p95={np.round(np.percentile(Ytr,[5,50,95]),2).tolist()} kW  "
          f"rotor p5/p50/p95={np.round(np.percentile(np.concatenate([b['OM'] for b in tr]),[5,50,95]),2).tolist()} rad/s",
          flush=True)
    res_tr = Ytr - Ptr
    om = np.concatenate([b["OM"] for b in tr]); bb = np.concatenate([b["B"] for b in tr])
    gg = np.concatenate([b["G"] for b in tr])
    print(f"  corr(resid,rotor)={np.corrcoef(res_tr,om)[0,1]:+.3f} "
          f"corr(resid,pitch)={np.corrcoef(res_tr,bb)[0,1]:+.3f} "
          f"corr(resid,yaw)={np.corrcoef(res_tr,gg)[0,1]:+.3f} "
          f"corr(resid,cos3yaw)={np.corrcoef(res_tr,np.cos(np.deg2rad(gg))**3)[0,1]:+.3f}", flush=True)
    print(f"prior test rmse={rms0:.3f} kW  y_rms={base:.3f} kW", flush=True)

    variants = [("pc", []), ("pc+rotor", ["om"]), ("pc+rotor+pitch", ["om", "b"]),
                ("pc+rotor+pitch+yaw", ["om", "b", "g"])]
    out = {}
    for name, use in variants:
        flds = train(tr, use, Ptr, res_tr, range(args.seeds), args.epochs)
        Xte = build_X(te, use, Pte)
        Xt = torch.as_tensor(Xte, dtype=torch.float32)
        rms, rel = [], []
        with torch.no_grad():
            for f in flds:
                pred = Pte + f(Xt).numpy()[:, 0]
                v = float(np.sqrt(((pred - Yte) ** 2).mean()))
                rms.append(v); rel.append(v / base)
        print(f"{name:22s} rmse={np.round(rms,3).tolist()} rel={np.round(rel,3).tolist()} "
              f"gain={np.round([rms0/x for x in rms],2).tolist()}", flush=True)
        out[name] = {"rmse": rms, "rel": rel, "gain": [rms0 / x for x in rms]}
        for i, f in enumerate(flds):
            torch.save(f.state_dict(), os.path.join(ROOT, f"results/exp29_{name.replace('+','_')}_s{i}.pt"))
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"power_curve": c.tolist(), "n_train": int(len(Ytr)), "n_test": int(len(Yte)),
                   "n_blocks_train": len(tr), "n_blocks_test": len(te),
                   "prior_test_rmse": rms0, "test_rms": base, "variants": out,
                   "corr": {"rotor": float(np.corrcoef(res_tr, om)[0, 1]),
                            "pitch": float(np.corrcoef(res_tr, bb)[0, 1]),
                            "yaw": float(np.corrcoef(res_tr, gg)[0, 1])}}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
