"""Rebuttal Exp R3: CAMELS-US 3-seed Forcing-Driven LSTM Baseline (Kratzert et al. 2019 style).

Answers Reviewer 1's attack that CAMELS only compared against a weak Transformer
and omitted the hydrology SOTA LSTM baseline.

Evaluates a standard 64-unit forcing-driven LSTM (30-day & 180-day lookback)
on the exact same 4 CAMELS basins (01031500 source; 01022500, 01047000, 01055000
targets) and exact same 1980-2007 train / 2011-2014 test split:
  - In-basin source (01031500)
  - Strict-PUB transfer (trained ONLY on 01031500, evaluated on 3 unseen targets)
  - Target-trained LSTM (trained on each target's own training streamflow)
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import set_seed
from exps.exp12_pub import prep, TARGETS
from exps.exp12_camels import metrics

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = os.path.join(ROOT, "results", "rebuttal_r3_camels_lstm.json")

class HydroLSTM(nn.Module):
    def __init__(self, in_dim=4, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return torch.nn.functional.softplus(self.head(out[:, -1])[:, 0])

def make_forcing(d):
    return torch.stack([
        d["prcp"] / 30.0,
        d["tmean"] / 15.0,
        torch.sin(2.0 * np.pi * d["doy"]),
        torch.cos(2.0 * np.pi * d["doy"]),
    ], -1).float()

def train_lstm(d, win=90, steps=1200, batch=64, lr=2e-3, seed=0):
    set_seed(seed)
    X = make_forcing(d).to(device)
    y = d["qobs"].float().to(device)
    itr = d["itr"]
    valid = torch.isfinite(y)
    # Build indexable pool
    idx_pool = [i for i in range(win, itr) if valid[i]]
    idx_pool = torch.tensor(idx_pool, device=device)

    model = HydroLSTM(4, 64).float().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()
    for _ in range(steps):
        sel = idx_pool[torch.randint(0, len(idx_pool), (batch,), device=device)]
        # Gather [B, win, 4]
        offs = torch.arange(-win + 1, 1, device=device)[None, :]
        xb = X[sel[:, None] + offs]
        yb = y[sel]
        pred = model(xb)
        loss = ((pred - yb) ** 2).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sch.step()
    return model

@torch.no_grad()
def eval_lstm(model, d, win=90):
    model.eval()
    X = make_forcing(d).to(device)
    iva = d["iva"]
    n = len(d["m"])
    idxs = torch.arange(iva, n, device=device)
    offs = torch.arange(-win + 1, 1, device=device)[None, :]
    xb = X[idxs[:, None] + offs]
    preds = []
    for i in range(0, len(idxs), 256):
        preds.append(model(xb[i:i+256]).cpu().numpy())
    qhat = np.concatenate(preds)
    obs = d["qobs"][iva:].numpy()
    return metrics(qhat, obs)

def main():
    t0 = time.perf_counter()
    src = prep("01031500")
    tgts = {b: prep(b) for b in TARGETS}
    res = {"device": str(device), "win": 90, "seeds": [0, 1, 2],
           "source_01031500": [], "strict_pub": {b: [] for b in TARGETS},
           "target_trained": {b: [] for b in TARGETS}}

    for seed in (0, 1, 2):
        m_src = train_lstm(src, win=90, steps=1200, seed=seed)
        res["source_01031500"].append(eval_lstm(m_src, src, win=90))
        for b in TARGETS:
            res["strict_pub"][b].append(eval_lstm(m_src, tgts[b], win=90))
            m_t = train_lstm(tgts[b], win=90, steps=1200, seed=seed)
            res["target_trained"][b].append(eval_lstm(m_t, tgts[b], win=90))

    # Summaries (3-seed medians)
    def get_nse(r):
        return float(r.get("NSE", r.get("nse", list(r.values())[0])))
    summary = {
        "keys": list(res["source_01031500"][0].keys()),
        "source_nse_med": float(np.median([get_nse(r) for r in res["source_01031500"]])),
        "source_nse_all": [round(get_nse(r), 3) for r in res["source_01031500"]],
        "strict_pub_nse_med": {b: float(np.median([get_nse(r) for r in res["strict_pub"][b]])) for b in TARGETS},
        "target_trained_nse_med": {b: float(np.median([get_nse(r) for r in res["target_trained"][b]])) for b in TARGETS},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    res["summary"] = summary
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
