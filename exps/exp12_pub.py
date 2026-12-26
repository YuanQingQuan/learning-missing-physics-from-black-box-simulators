"""Exp 12-PUB: cross-basin transfer of the learned correction (real CAMELS data).

Protocol
  source  : 01031500 (Piscataquis R., ME).  Calibrate the frozen prior and train
            the corrector exactly as in exp12_camels (training period only).
  targets : 01022500 (Narraguagus, coastal ME), 01047000 (Carrabassett, mountain
            ME), 01055000 (Swift, small mountain ME) -- verified present in the
            official NCAR Zenodo archive before fetching.
  For each target, on the SAME test window (2011-04-10 .. 2014-09-30):
    base        : target's own prior, calibrated on the target's training flow
                  (standard gauged benchmark).
    transformer : compact Transformer trained on the target's training flow.
    transferred : target's own calibrated prior + the SOURCE corrector applied
                  as-is (no target-flow training of the correction).  Tests
                  whether the learned state-increment closure is basin-generic.
    strict_pub  : SOURCE prior parameters + SOURCE corrector, target flow never
                  used anywhere (true ungauged transfer; forcing only).
All models start from the same spun-up state; no test observations are used.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.core import set_seed
from dmech.camels import load
from exps.exp12_camels import (TRAIN_END, VAL_END, TEST_END, simulate, calibrate,
                               metrics, rollout_hydro, train_hydro_corrector,
                               transformer_baseline)

TARGETS = ["01022500", "01047000", "01055000"]


def prep(basin):
    m, area = load(basin)
    m = m[(m.date >= "1980-01-01") & (m.date <= TEST_END)].reset_index(drop=True)
    m["q_mm"] = m["q_mm"].interpolate(limit=10)
    itr = int((m.date <= TRAIN_END).sum())
    iva = int((m.date <= VAL_END).sum())
    d = dict(
        m=m, area=area, itr=itr, iva=iva,
        prcp=torch.tensor(m.prcp.values), tmean=torch.tensor(m.tmean.values),
        qobs=torch.tensor(m.q_mm.values),
        doy=torch.tensor(m.date.dt.day_of_year.values / 366.0),
        pmean7=torch.tensor(m.prcp.rolling(7, min_periods=1).mean().values))
    return d


def spinup(p, d):
    with torch.no_grad():
        s_init = torch.tensor([0., 100., 50.])
        _, s_at_val = simulate(p, d["prcp"][:d["iva"]], d["tmean"][:d["iva"]],
                               s_init, d["iva"])
        q_all, _ = simulate(p, d["prcp"], d["tmean"], s_init, len(d["m"]))
    return s_at_val, q_all


def main():
    quick = "--quick" in sys.argv
    seed = 0
    set_seed(seed)
    src = prep("01031500")
    params_src, _ = calibrate(src["prcp"][:src["itr"]], src["tmean"][:src["itr"]],
                              src["qobs"][:src["itr"]], seed)
    p_src = torch.tensor(params_src)
    gw_src = float(10.0 * float(p_src[2].item()))
    print("source calibrated", np.round(params_src, 4), flush=True)
    corr = train_hydro_corrector(src["prcp"], src["tmean"], src["qobs"],
                                 src["doy"], src["pmean7"], src["itr"], p_src,
                                 gw_src, quick)
    out = []
    for basin in TARGETS:
        set_seed(seed)
        d = prep(basin)
        params, _ = calibrate(d["prcp"][:d["itr"]], d["tmean"][:d["itr"]],
                              d["qobs"][:d["itr"]], seed)
        p = torch.tensor(params)
        gw = float(10.0 * float(p[2].item()))
        s0, q_all = spinup(p, d)
        ntest = len(d["m"]) - d["iva"]
        obs = d["qobs"][d["iva"]:].numpy()
        with torch.no_grad():
            q_tr = rollout_hydro(p, corr, d["prcp"][d["iva"]:], d["tmean"][d["iva"]:],
                                 d["doy"][d["iva"]:], d["pmean7"][d["iva"]:],
                                 s0, ntest, gw)
        # strict PUB: source prior, source corrector, no target flow anywhere
        s0s, q_alls = spinup(p_src, d)
        with torch.no_grad():
            q_strict = rollout_hydro(p_src, corr, d["prcp"][d["iva"]:],
                                     d["tmean"][d["iva"]:], d["doy"][d["iva"]:],
                                     d["pmean7"][d["iva"]:], s0s, ntest, gw_src)
        q_tt = transformer_baseline(d["prcp"], d["tmean"], d["qobs"], d["doy"],
                                    d["itr"], d["iva"], len(d["m"]))
        row = dict(basin=basin, area_km2=d["area"], n_test=ntest,
                   params=dict(zip(["T0", "ddf", "Smax", "pet_c", "krec", "kgw", "beta"],
                                   [float(v) for v in params])),
                   base=metrics(q_all[d["iva"]:].numpy(), obs),
                   transformer=metrics(q_tt.numpy(), obs),
                   transferred=metrics(q_tr.numpy(), obs),
                   strict_pub=metrics(q_strict.numpy(), obs))
        out.append(row)
        np.savez(os.path.join(ROOT, "results", f"exp12_pub_{basin}.npz"),
                 date=d["m"].date.values[d["iva"]:].astype("datetime64[D]"),
                 obs=obs, base=q_all[d["iva"]:].numpy(),
                 transformer=q_tt.numpy(), transferred=q_tr.numpy(),
                 strict_pub=q_strict.numpy())
        print(json.dumps(row, indent=1), flush=True)
    with open(os.path.join(ROOT, "results", "exp12_pub.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
