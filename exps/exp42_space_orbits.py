"""Exp 42: missing orbital dynamics from public ISS / Tiangong (CSS) ephemerides.

Data (public, official OEM state vectors):
  - NASA ISS OEM: 15 days, 240 s sampling, EME2000, km / km/s
  - CMSE CSS OEM: 7 days, 240 s sampling, EME2000, km / km/s
Prior: two-body + J2, RK4 with 10 substeps per 240 s sample (otherwise RK4
truncation is larger than the drag signal).
Models compared on a held-out time segment:
  prior, constant bias, constant drag, bias+drag, and a state-dependent MLP.
The constant bias is reported in the orbit frame (radial / along-track /
cross-track); a large cross-track term is a frame/model systematic, not drag.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.core import MLP, rel_l2, set_seed
from dmech.systems import rk4_step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MU = 3.986004418e14
RE = 6.378137e6
J2 = 1.08262668e-3
DT = 240.0


def parse_oem(path, scale):
    ts, rs, vs = [], [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip()
        m = re.match(r"^(\d{4}-\d{2}-\d{2}T[0-9:.]+)\s+"
                     r"([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+"
                     r"([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)", s)
        if not m:
            continue
        try:
            t = datetime.fromisoformat(m.group(1))
        except ValueError:
            continue
        vals = [float(m.group(i)) * scale for i in range(2, 8)]
        ts.append(t); rs.append(vals[:3]); vs.append(vals[3:])
    t0 = ts[0]
    t = np.array([(x - t0).total_seconds() for x in ts])
    return torch.tensor(np.concatenate([np.array(rs), np.array(vs)], 1)), t


def accel(x):
    r = x[..., :3]
    rn = torch.linalg.norm(r, dim=-1, keepdim=True)
    a = -MU * r / rn ** 3
    z2 = r[..., 2:3] ** 2
    fac = 1.5 * J2 * MU * RE ** 2 / rn ** 5
    return a + torch.cat([
        -fac * r[..., 0:1] * (1 - 5 * z2 / rn ** 2),
        -fac * r[..., 1:2] * (1 - 5 * z2 / rn ** 2),
        -fac * r[..., 2:3] * (3 - 5 * z2 / rn ** 2)], -1)


def prior_step(x, dt=DT, sub=10):
    h = dt / sub
    for _ in range(sub):
        x = rk4_step(lambda s: torch.cat([s[..., 3:], accel(s)], -1), x, h)
    return x


def drag_vec(x):
    v = x[..., 3:]
    return -torch.linalg.norm(v, dim=-1, keepdim=True) * v


def orbit_frame(x):
    r = x[..., :3]; v = x[..., 3:]
    rh = r / torch.linalg.norm(r, dim=-1, keepdim=True)
    h = torch.cross(r, v, dim=-1); hh = h / torch.linalg.norm(h, dim=-1, keepdim=True)
    vh = torch.cross(hh, rh, dim=-1)
    return rh, vh, hh


def rollout(x0, n, bias=None, k=0.0, mlp=None):
    x = x0.clone()
    for _ in range(n):
        x = prior_step(x)
        a = torch.zeros(3, dtype=x.dtype)
        if bias is not None:
            a = a + bias
        if k:
            a = a - k * drag_vec(x)[0] * -1.0  # drag_vec = -|v|v; -k|v|v = k*drag_vec
        if mlp is not None:
            a = a + mlp(x)
        x = x.clone()
        x[..., 3:] = x[..., 3:] + DT * a
    return x


def eval_starts(X, starts, n, bias=None, k=0.0, mlp=None):
    errs = []
    for i in starts:
        p = rollout(X[i], n, bias, k, mlp)
        errs.append(float(torch.linalg.norm(p[:3] - X[i + n, :3]) / 1e3))
    return float(np.median(errs)), errs


def run_station(name, path, scale=1000.0, quick=False):
    set_seed(0)
    X, t = parse_oem(path, scale)
    N = len(X)
    tr = int(N * 0.7)
    Y = prior_step(X[:tr - 1])
    ar = (Y[:, 3:] - X[1:tr, 3:]) / DT
    good = torch.linalg.norm(ar, dim=1) < 0.01
    ar = ar[good]; S = X[:tr - 1][good]
    a0 = ar.median(0).values
    u = drag_vec(S)
    k = -((ar - a0) * u).sum() / (u * u).sum()
    k = torch.clamp(k, min=0.0)
    resid = ar - a0 + k * u

    # state-dependent residual MLP, teacher-forced
    scale_in = torch.tensor([7.0e6] * 3 + [7.6e3] * 3, dtype=X.dtype)
    mlp = MLP(6, 3, width=64, depth=2, in_scale=scale_in)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500)
    tgt_scale = resid.std(0).clamp_min(1e-12)
    for it in range(1500 if not quick else 300):
        idx = torch.randint(0, len(S), (min(512, len(S)),))
        loss = (((mlp(S[idx]) - resid[idx]) / tgt_scale) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 10.0)
        opt.step(); sch.step()

    # evaluate: 6 h and 24 h rollouts from held-out starts
    H6, H24 = 90, 360
    starts = list(range(tr, N - H24, max(1, (N - H24 - tr) // 12)))[:12]
    rh, vh, hh = orbit_frame(X[starts[0]:starts[0] + 1])
    bias_frame = [float((a0 * rh).sum()), float((a0 * vh).sum()), float((a0 * hh).sum())]
    # public-data diagnostics: semi-major-axis trend and reboost/maneuver jumps
    rr = torch.linalg.norm(X[:, :3], dim=1)
    vv = torch.linalg.norm(X[:, 3:], dim=1)
    aa = 1.0 / (2.0 / rr - vv ** 2 / MU)
    tt = torch.tensor(t, dtype=X.dtype)
    Afit = torch.stack([tt, torch.ones_like(tt)], 1)
    ca = torch.linalg.lstsq(Afit, aa).solution
    jumps = int((aa[1:] - aa[:-1]).abs().gt(1e3).sum())
    out = {
        "station": name, "n": N, "train_frac": 0.7,
        "a_start_km": float(aa[0] / 1e3), "a_end_km": float(aa[-1] / 1e3),
        "da_dt_km_day": float(ca[0] * 86400 / 1e3),
        "maneuver_jumps_gt1km": jumps,
        "bias_norm": float(torch.linalg.norm(a0)),
        "bias_radial_along_cross": bias_frame,
        "drag_k": float(k),
        "resid_after_bias_drag_med": float(torch.linalg.norm(resid, dim=1).median()),
        "starts": starts,
    }
    for label, kw in [("prior", {}), ("bias", {"bias": a0}), ("drag", {"k": k}),
                      ("bias_drag", {"bias": a0, "k": k}),
                      ("mlp", {"bias": a0, "k": k, "mlp": mlp})]:
        if label == "drag":
            kw = {"k": k}
        e6, all6 = eval_starts(X, starts, H6, **kw)
        e24, all24 = eval_starts(X, starts, H24, **kw)
        out[label] = {"err6_km_med": e6, "err24_km_med": e24,
                      "err6_all": all6, "err24_all": all24}
    print(json.dumps(out, ensure_ascii=False, indent=1)[:1200])
    return out


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    rows = []
    rows.append(run_station("ISS", os.path.join(ROOT, "data", "space", "ISS.OEM_J2K_EPH.txt"), 1000.0, quick))
    rows.append(run_station("CSS", os.path.join(ROOT, "data", "space", "CSS_OEM_20261225002443_0001.dat"), 1000.0, quick))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "exp42_space_orbits.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("wrote results/exp42_space_orbits.json")
