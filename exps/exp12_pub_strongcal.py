"""Re-score the PUB transfer with the stronger-DE target calibration.

`exps/exp12_pub.py` reports the transferred corrector against the target's own
20-iteration DE prior.  That prior can be underfit, which would flatter the
source prior.  This step keeps the *same frozen source corrector* and only
replaces the target prior with the stronger-DE parameters from
`exp12_pub_cal_audit.json`, writing `base_strongcal` / `transferred_strongcal`
into `exp12_pub.json`.

Run after `exp12_pub.py` and `audit_pub_calibration.py`.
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
from exps.exp12_camels import (calibrate, metrics, rollout_hydro,
                               train_hydro_corrector)
from exps.exp12_pub import prep, spinup

with open(os.path.join(ROOT, "results", "exp12_pub.json")) as f:
    pub = json.load(f)
with open(os.path.join(ROOT, "results", "exp12_pub_cal_audit.json")) as f:
    cal = {r["basin"]: r for r in json.load(f)}

# retrain the source corrector once (same protocol as exp12_pub)
set_seed(0)
src = prep("01031500")
params_src, _ = calibrate(src["prcp"][:src["itr"]], src["tmean"][:src["itr"]],
                          src["qobs"][:src["itr"]], 0)
p_src = torch.tensor(params_src)
gw_src = float(10.0 * float(p_src[2].item()))
corr = train_hydro_corrector(src["prcp"], src["tmean"], src["qobs"],
                             src["doy"], src["pmean7"], src["itr"], p_src, gw_src,
                             quick=False)
for r in pub:
    d = prep(r["basin"])
    p = torch.tensor(cal[r["basin"]]["strong_params"])
    gw = float(10.0 * float(p[2].item()))
    s0, q_all = spinup(p, d)
    ntest = len(d["m"]) - d["iva"]
    obs = d["qobs"][d["iva"]:].numpy()
    with torch.no_grad():
        q_tr = rollout_hydro(p, corr, d["prcp"][d["iva"]:], d["tmean"][d["iva"]:],
                             d["doy"][d["iva"]:], d["pmean7"][d["iva"]:],
                             s0, ntest, gw)
    r["base_strongcal"] = metrics(q_all[d["iva"]:].numpy(), obs)
    r["transferred_strongcal"] = metrics(q_tr.numpy(), obs)
    print(r["basin"],
          "base", round(r["base"]["NSE"], 3), "->",
          round(r["base_strongcal"]["NSE"], 3),
          "transferred", round(r["transferred"]["NSE"], 3), "->",
          round(r["transferred_strongcal"]["NSE"], 3), flush=True)
with open(os.path.join(ROOT, "results", "exp12_pub.json"), "w") as f:
    json.dump(pub, f, indent=2)
