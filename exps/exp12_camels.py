"""Exp 12: CAMELS-US rainfall-runoff, basin 01031500.

Frozen prior : degree-day snow module + soil bucket + linear reservoir,
               calibrated on the training period only.
Correction   : learned state-dependent deviation of the water-balance update.
Baseline     : a compact Transformer sequence model with the same forcing inputs.
Protocol     : continuous multi-year autoregressive rollout over the test period;
               all models start from the same spun-up state (no test observations).
"""
from __future__ import annotations
import json, os, sys
import numpy as np, torch
import torch.nn as nn
from scipy.optimize import differential_evolution

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import MLP, set_seed
from dmech.camels import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_END = "2007-10-18"
VAL_END = "2011-04-09"
TEST_END = "2014-09-30"


# ------------------------------------------------------------ frozen prior
def reservoir_step(s, prcp, tmean, p):
    """s = (snow, soil, gw) in mm; returns next state and discharge (mm/day)."""
    T0, ddf, Smax, pet_c, krec, kgw, beta = p
    snow, soil, gw = s[..., 0], s[..., 1], s[..., 2]
    snowfall = torch.where(tmean < T0, prcp, torch.zeros_like(prcp))
    rain = prcp - snowfall
    melt = torch.clamp(ddf * (tmean - T0), min=0.0)
    melt = torch.minimum(melt, snow + snowfall)
    snow = snow + snowfall - melt
    inp = rain + melt
    pet = pet_c * torch.clamp(tmean, min=0.0)
    soil = soil + inp
    et = pet * torch.clamp(soil / Smax, 0.0, 1.0)
    et = torch.minimum(et, soil)
    soil = soil - et
    rec = krec * torch.clamp(soil / Smax, min=0.0) ** beta
    rec = torch.minimum(rec, soil)
    soil = soil - rec
    q = kgw * gw
    gw = gw + rec - q
    gw = torch.clamp(gw, min=0.0)
    soil = torch.clamp(soil, 0.0, 3 * Smax)
    return torch.stack([snow, soil, gw], -1), q


def simulate(p, prcp, tmean, s0, n=None):
    n = len(prcp) if n is None else n
    s = s0.clone()
    qs = []
    for t in range(n):
        s, q = reservoir_step(s, prcp[t], tmean[t], p)
        qs.append(q)
    return torch.stack(qs), s


def simulate_np(p, prcp, tmean, s0):
    """NumPy twin of reservoir_step, used only for calibration speed."""
    T0, ddf, Smax, pet_c, krec, kgw, beta = p
    snow, soil, gw = s0
    q = np.empty(len(prcp))
    for t in range(len(prcp)):
        P, T = prcp[t], tmean[t]
        sf = P if T < T0 else 0.0
        rain = P - sf
        melt = min(max(ddf * (T - T0), 0.0), snow + sf)
        snow = snow + sf - melt
        soil = soil + rain + melt
        et = min(pet_c * max(T, 0.0) * min(max(soil / Smax, 0.0), 1.0), soil)
        soil -= et
        rec = min(krec * max(soil / Smax, 0.0) ** beta, soil)
        soil -= rec
        q[t] = kgw * gw
        gw = max(gw + rec - q[t], 0.0)
        soil = min(max(soil, 0.0), 3 * Smax)
    return q, np.array([snow, soil, gw])


def calibrate(prcp, tmean, qobs, seed=0):
    pr = prcp.numpy(); tm = tmean.numpy(); qo = qobs.numpy()
    mask = np.isfinite(qo)
    warm = 365

    def obj(x):
        q, _ = simulate_np(x, pr, tm, (0.0, 100.0, 50.0))
        e = q[warm:][mask[warm:]] - qo[warm:][mask[warm:]]
        return float(np.mean(e ** 2))

    bounds = [(-2.0, 3.0), (0.5, 8.0), (50.0, 600.0), (0.05, 0.6),
              (0.02, 0.6), (0.005, 0.3), (1.0, 6.0)]
    r = differential_evolution(obj, bounds, seed=seed, maxiter=20, popsize=6,
                               tol=1e-4, polish=False, disp=False)
    return r.x, float(r.fun)


def metrics(sim, obs):
    m = np.isfinite(obs)
    s, o = sim[m], obs[m]
    nse = 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)
    r = np.corrcoef(s, o)[0, 1]
    alpha = s.std() / o.std()
    beta = s.mean() / o.mean()
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    pbias = 100 * (s.sum() - o.sum()) / o.sum()
    return dict(NSE=float(nse), KGE=float(kge), PBIAS=float(pbias))


# ------------------------------------------------------------ corrector
class HydroCorrector(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = MLP(9, 3, width=width, depth=2,
                       in_scale=torch.tensor([200., 300., 200., 30., 15., 1., 1., 30., 10.]),
                       out_scale=1.0)
        self.amp = torch.tensor([20.0, 20.0, 2.0])

    def forward(self, feat):
        return self.amp * torch.tanh(self.net(feat))


def make_features(s, prcp, tmean, doy, pmean7, qprev):
    return torch.stack([s[..., 0], s[..., 1], s[..., 2], prcp, tmean,
                        torch.sin(2 * np.pi * doy), torch.cos(2 * np.pi * doy),
                        pmean7, qprev], -1)


def _project(s, p, gw_max):
    """Physical feasibility box for the corrected state.

    The frozen prior bounds soil to [0, 3 Smax] but leaves groundwater unbounded
    (it only clamps at 0).  A corrector that keeps adding to gw can therefore
    integrate into a non-physical reservoir and blow discharge up: seed 1 of the
    first v2 run reached PBIAS +1499% this way.  This box is part of the
    corrector, not of the frozen simulator.
    """
    Smax = p[2]
    up = torch.stack([torch.as_tensor(1e4, dtype=s.dtype),
                      torch.as_tensor(3.0, dtype=s.dtype) * Smax,
                      torch.as_tensor(gw_max, dtype=s.dtype)])
    return torch.clamp(s, min=torch.zeros_like(up), max=up)


def rollout_hydro(p, corr, prcp, tmean, doy, pmean7, s0, n, gw_max):
    s = s0.clone()
    qs = []
    qprev = torch.tensor(0.0)
    for t in range(n):
        with torch.no_grad():
            sb, qb = reservoir_step(s, prcp[t], tmean[t], p)
        f = make_features(s, prcp[t], tmean[t], doy[t], pmean7[t], qprev)
        d = corr(f)
        s = _project(sb + d, p, gw_max)
        _, q = reservoir_step(s, prcp[t], tmean[t], p)
        qs.append(q)
        qprev = q
    return torch.stack(qs)


# ------------------------------------------------------------ transformer
class TinyTransformer(nn.Module):
    def __init__(self, d=32, heads=4, layers=2, win=30):
        super().__init__()
        self.win = win
        self.inp = nn.Linear(5, d)
        self.pos = nn.Parameter(torch.randn(win, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 64, dropout=0.0, batch_first=True,
                                         activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):           # x: [B, win, 5]
        z = self.inp(x) + self.pos
        z = self.enc(z)
        return torch.nn.functional.softplus(self.head(z[:, -1])[:, 0])


def train_hydro_corrector(prcp, tmean, qobs, doy, pmean7, itr, p, gw_max,
                          quick=False):
    """Train the state-increment corrector on one basin's training period."""
    corr = HydroCorrector()
    opt = torch.optim.Adam(corr.parameters(), lr=3e-3)
    stages = (30, 90, 180, 365) if quick else (30, 90, 180, 365, 730)
    eps = 15 if quick else 40
    total = len(stages) * eps
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    for H in stages:
        for ep in range(eps):
            t0 = int(np.random.randint(365, itr - H - 1))
            s = torch.tensor([0., 100., 50.])
            with torch.no_grad():
                _, s = simulate(p, prcp[:t0], tmean[:t0], s, t0)
            qprev = torch.tensor(0.0)
            preds, ds = [], []
            for t in range(t0, t0 + H):
                with torch.no_grad():
                    sb, _ = reservoir_step(s, prcp[t], tmean[t], p)
                f = make_features(s, prcp[t], tmean[t], doy[t], pmean7[t], qprev)
                d = corr(f)
                s = _project(sb + d, p, gw_max)
                _, q = reservoir_step(s, prcp[t], tmean[t], p)
                preds.append(q)
                ds.append(d)
                qprev = q
                if (t - t0 + 1) % 60 == 0:
                    s = s.detach()
            pred = torch.stack(preds)
            tgt = qobs[t0:t0 + H]
            # water-balance term: a correction that improves peaks but drifts in
            # volume is not acceptable in hydrology, so bias is penalised too.
            # The state-increment term keeps the corrector from pumping the
            # unbounded groundwater reservoir: seed 1 of the first v2 run
            # integrated gw upward until PBIAS hit +1499%.
            dreg = torch.stack(ds).pow(2).mean()
            loss = (((pred - tgt) ** 2).mean()
                    + 1.0 * (pred.mean() - tgt.mean()) ** 2) / (tgt.var() + 1e-6) \
                + 0.02 * dreg
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(corr.parameters(), 10.0)
            opt.step(); sch.step()
    return corr


def transformer_baseline(prcp, tmean, qobs, doy, itr, iva, n):
    win = 30
    X = torch.stack([prcp / 30.0, tmean / 15.0, torch.nan_to_num(qobs) / 5.0,
                     torch.sin(2 * np.pi * doy), torch.cos(2 * np.pi * doy)], -1)
    tt = TinyTransformer(win=win)
    opt2 = torch.optim.Adam(tt.parameters(), lr=2e-3)
    steps = 6000
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps)
    for it in range(steps):
        idx = torch.randint(win, itr - 1, (64,))
        xb = torch.stack([X[i - win:i] for i in idx])
        yb = qobs[idx]
        pred = tt(xb)
        loss = ((pred - yb) ** 2).mean()
        opt2.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(tt.parameters(), 5.0)
        opt2.step(); sch2.step()
    with torch.no_grad():
        hist = X[iva - win:iva].clone()
        preds = []
        for t in range(iva, n):
            y = tt(hist.unsqueeze(0))
            preds.append(float(y))
            row = X[t].clone()
            row[2] = y / 5.0
            hist = torch.cat([hist[1:], row[None]], 0)
    return torch.tensor(preds)


def run(seed=0, quick=False):
    set_seed(seed)
    m, area = load()
    m = m[(m.date >= "1980-01-01") & (m.date <= TEST_END)].reset_index(drop=True)
    # interpolate isolated missing streamflow days for a continuous record
    m["q_mm"] = m["q_mm"].interpolate(limit=10)
    itr = int((m.date <= TRAIN_END).sum())
    iva = int((m.date <= VAL_END).sum())
    prcp = torch.tensor(m.prcp.values)
    tmean = torch.tensor(m.tmean.values)
    qobs = torch.tensor(m.q_mm.values)
    doy = torch.tensor(m.date.dt.day_of_year.values / 366.0)
    pmean7 = torch.tensor(m.prcp.rolling(7, min_periods=1).mean().values)

    params, cal_loss = calibrate(prcp[:itr], tmean[:itr], qobs[:itr], seed)
    p = torch.tensor(params)
    print("calibrated", np.round(params, 4), "loss", cal_loss, flush=True)

    with torch.no_grad():
        s_init = torch.tensor([0., 100., 50.])
        _, s_at_val = simulate(p, prcp[:iva], tmean[:iva], s_init, iva)
        q_all, _ = simulate(p, prcp, tmean, s_init, len(m))
    s0_test = s_at_val
    ntest = len(m) - iva
    gw_max = float(10.0 * float(p[2].item()))

    # ---- train corrector on the training period ---------------------------
    corr = train_hydro_corrector(prcp, tmean, qobs, doy, pmean7, itr, p, gw_max,
                                 quick)

    with torch.no_grad():
        q_base = q_all[iva:]
        q_ours = rollout_hydro(p, corr, prcp[iva:], tmean[iva:], doy[iva:],
                               pmean7[iva:], s0_test, ntest, gw_max)

    # ---- transformer baseline ---------------------------------------------
    q_tt = transformer_baseline(prcp, tmean, qobs, doy, itr, iva, len(m))

    obs = qobs[iva:].numpy()
    res = dict(seed=seed, basin="01031500", area_km2=area, n_test=ntest,
               params=dict(zip(["T0", "ddf", "Smax", "pet_c", "krec", "kgw", "beta"],
                               [float(v) for v in params])),
               base=metrics(q_base.numpy(), obs),
               transformer=metrics(q_tt.numpy(), obs),
               ours=metrics(q_ours.numpy(), obs))
    np.savez(os.path.join(ROOT, "results", "exp12_series.npz"),
             date=m.date.values[iva:].astype("datetime64[D]"), obs=obs,
             base=q_base.numpy(), transformer=q_tt.numpy(), ours=q_ours.numpy())
    return res


if __name__ == "__main__":
    from dmech.device import maybe_gpu_from_argv; maybe_gpu_from_argv()
    quick = "--quick" in sys.argv
    seeds = tuple(int(x) for a in sys.argv if a.startswith("seed")
                  for x in a.split("=", 1)[1].split(","))
    if not seeds:
        seeds = (0,) if quick else (0, 1, 2)
    out = [run(seed=s, quick=quick) for s in seeds]
    with open(os.path.join(ROOT, "results", "exp12.json"), "w") as f:
        json.dump(out, f, indent=2)
    for r in out:
        print(json.dumps(r, indent=1), flush=True)
