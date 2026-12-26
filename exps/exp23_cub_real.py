"""Exp 23: DeltaMech on *real* flight data (UAVDB 26% Cub Crafters CC11-100).

Setting
-------
Observed: attitude theta and body pitch rate q at 100 Hz (resampled to 50 Hz),
          elevator deflection delta_e and airspeed V as prescribed inputs.
Latent:   angle of attack alpha.  Logged at only 4.3 Hz and *not* measured by a
          vane -- it is reconstructed from GPS ground speed through the Euler
          angles, so it carries wind and GPS error.  It enters the loss with a
          small weight and is never a prediction target.

Legacy prior: linear longitudinal model with potential-flow pitch damping
Cmq = -2 and no aerodynamic nonlinearity, trimmed at the measured flight
condition.  Flight-test identification of this airframe class lands far above
that, so the prior is missing a mechanism rather than merely mis-tuned.

DeltaMech learns one state-dependent field g(alpha, q, theta, delta_e, V) shared
by every manoeuvre and is scored on rollouts of manoeuvres it never trained on.

Run:  python exps/exp23_cub_real.py --seeds 0,1,2
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech import cubdata
from dmech.core import MLP, FrozenSim, set_seed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 0.02

PAR = dict(rho=1.20, m=10.975, S=1.135, b=2.794, Iy=1.90, g=9.81,
           CLa=4.20, Cma=-0.60, Cmde=+0.90, Cmq_prior=-2.0,
           al0=np.deg2rad(8.0), de0=np.deg2rad(5.0))
PAR["cbar"] = PAR["S"] / PAR["b"]
PAR["Cm0"] = -(PAR["Cma"] * PAR["al0"] + PAR["Cmde"] * PAR["de0"])

SCALE = np.array([0.25, 1.00, 0.35, 0.25, 8.00, 1.0, 1.0])
LOSS_W = np.array([0.10, 1.00, 1.00, 0.0, 0.0, 0.0, 0.0])

TRAIN_MANS = [
    "421_657-666_elev_resp_U_D_high_rate",
    "421_629-632_elev_resp_3D_round",
    "421_632-635_elev_resp_3U_round",
    "421_565-570_elev_resp_3U_round",
    "418_856-875_phugoid_no_flap_high_rate",
    "416_532-539_idle_descent_trim-2_52deg",
    "416_405-414_idle_descent_trim-1_87deg",
    "416_481-489_idle_descent_trim-2_18deg_curve",
    "416_717-729_idle_descent_half_flap",
    "420_890-927_phugoid_full_flap_push_entry",
]
HELD_MANS = [
    "421_540-547_elev_resp_3U_square",       # different doublet waveform, new flight
    "421_647-653_elev_resp_U_D_high_rate",   # same waveform family, larger amplitude
]
# out-of-regime probes: separated flow, never seen during training
STALL_MANS = [
    "420_642-654_stall_no_flap",
    "421_515-528_deep_stall",
]


# ---------------------------------------------------------------- prior model
class MultiSim:
    """Frozen legacy model shared by many manoeuvres.

    Each manoeuvre contributes a prescribed (delta_e, V) trace sampled on its own
    normalised phase s in [0,1]; the state carries the manoeuvre index so a single
    step function serves the whole fleet, which is what lets one field be trained
    across records while rollouts stay inside a single record.
    """

    def __init__(self, des, Vs, Ts, par=None):
        p = dict(PAR, **(par or {}))
        self.p = p
        nmax = max(len(d) for d in des)
        self.nmax = nmax
        self.de = np.zeros((len(des), nmax), dtype=np.float32)
        self.V = np.zeros((len(Vs), nmax), dtype=np.float32)
        self.T = torch.tensor(Ts, dtype=torch.float32)
        self.nlen = torch.tensor([len(d) for d in des], dtype=torch.float32)
        for i, (d, v) in enumerate(zip(des, Vs)):
            self.de[i, :len(d)] = d
            self.V[i, :len(v)] = v
        self.de_t = torch.tensor(self.de)
        self.V_t = torch.tensor(self.V)

    def _look(self, tab, man, s):
        n = self.nlen[man.long()].to(tab.dtype)
        x = (s.clamp(0, 1) * (n - 1)).clamp(min=0)
        i0 = x.floor().long().clamp(max=self.nmax - 2)
        f = x - i0
        flat = tab.reshape(-1)
        base = man.long() * self.nmax
        return flat[base + i0] * (1 - f) + flat[base + i0 + 1] * f

    def step(self, x):
        p = self.p
        man, s = x[..., 6], x[..., 5]
        ds = DT / self.T[man.long()]
        de0, V0 = self._look(self.de_t, man, s), self._look(self.V_t, man, s)
        de1, V1 = self._look(self.de_t, man, s + ds / 2), self._look(self.V_t, man, s + ds / 2)

        def dyn(al, q, th, de, V):
            qbar = 0.5 * p["rho"] * V * V
            ald = q - qbar * p["S"] / (p["m"] * V) * (p["CLa"] * al) \
                + p["g"] / V * torch.cos(th - al)
            qd = qbar * p["S"] * p["cbar"] / p["Iy"] * (
                p["Cm0"] + p["Cma"] * al + p["Cmde"] * de
                + p["Cmq_prior"] * (q * p["cbar"] / (2 * V)))
            return ald, qd, q

        al, q, th = x[..., 0], x[..., 1], x[..., 2]
        k1 = dyn(al, q, th, de0, V0)
        k2 = dyn(al + DT / 2 * k1[0], q + DT / 2 * k1[1], th + DT / 2 * k1[2], de1, V1)
        k3 = dyn(al + DT / 2 * k2[0], q + DT / 2 * k2[1], th + DT / 2 * k2[2], de1, V1)
        k4 = dyn(al + DT * k3[0], q + DT * k3[1], th + DT * k3[2], de1, V1)
        aln = al + DT / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        qn = q + DT / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        thn = th + DT / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        sn = (s + ds).clamp(0, 1)
        den, Vn = self._look(self.de_t, man, sn), self._look(self.V_t, man, sn)
        return torch.stack([aln, qn, thn, den, Vn, sn, man], -1)


def stack_records(mans):
    """Pad manoeuvres into (M, Tmax, 7) arrays with zero padding."""
    trajs, lens = [], []
    for man in mans:
        n = len(man["t"])
        s = torch.linspace(0, 1, n)
        trajs.append(torch.stack([
            torch.tensor(man["al"], dtype=torch.float32),
            torch.tensor(man["q"], dtype=torch.float32),
            torch.tensor(man["th"], dtype=torch.float32),
            torch.tensor(man["de"], dtype=torch.float32),
            torch.tensor(man["V"], dtype=torch.float32),
            s, torch.full((n,), len(trajs), dtype=torch.float32)], -1))
        lens.append(n)
    tmax = max(lens)
    out = torch.zeros(len(trajs), tmax, 7)
    for i, t in enumerate(trajs):
        out[i, :len(t)] = t
    return out, np.array(lens)


# ---------------------------------------------------------------- the field
class Field(nn.Module):
    """Correction on the (alpha, q) rate channels: g(alpha,q,theta,de,V)."""

    def __init__(self, width=64, depth=2, out_scale=0.05):
        super().__init__()
        self.net = MLP(5, 2, width=width, depth=depth, out_scale=out_scale)
        self.lin = nn.Linear(5, 2)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.register_buffer("scale", torch.tensor(SCALE[:5], dtype=torch.float32))

    def forward(self, x):
        z = x[..., :5] / self.scale
        d = self.net(z) + self.lin(z)
        return torch.cat([d, torch.zeros_like(x[..., 2:])], -1)


def init_from_defect(sim, field, X, lens, n=6000, seed=0):
    """Least-squares fit of the linear part of g on one-step defects.

    Rollout training alone prefers a low-amplitude solution when the prior is
    over-damped (adding negative damping destabilises the training rollouts), so
    the linear term is first pinned by a one-step defect regression, which is
    unbiased with respect to rollout stability.
    """
    rng = np.random.default_rng(seed)
    scale = torch.tensor(SCALE, dtype=torch.float32)
    xs, ds = [], []
    for i, L in enumerate(lens):
        L = int(L)
        if L < 20:
            continue
        Xs = X[i, :L] / scale
        with torch.no_grad():
            xb = sim.step(Xs[:-1].unsqueeze(0))[0]
        d = (Xs[1:] - xb) / DT
        xs.append(Xs[:-1])
        ds.append(d[:, :2])
    xs = torch.cat(xs)
    ds = torch.cat(ds)
    m = min(n, len(xs))
    sel = torch.tensor(rng.choice(len(xs), m, replace=False))
    z = xs[sel][:, :5]
    # huber-ish: drop the worst 5% of rows by |defect|
    mag = ds[sel].abs().max(1).values
    keep = mag < torch.quantile(mag, 0.95)
    A = torch.cat([z[keep], torch.ones(len(z[keep]), 1)], 1)
    sol, *_ = torch.linalg.lstsq(A, ds[sel][keep])
    with torch.no_grad():
        field.lin.weight.copy_(sol[:5].T)
        field.lin.bias.copy_(sol[5])
    return field


def rollout(sim, field, x0, n, dt=DT):
    xs, x = [x0], x0
    for _ in range(n):
        xb = sim.step(x)
        x = xb + (field(x) * dt if field is not None else 0.0)
        xs.append(x)
    return torch.stack(xs, 1)


def weighted_loss(pred, ref, w):
    return (((pred - ref).pow(2) * w).sum(-1)).mean() / w.sum()


# ---------------------------------------------------------------- training
def curriculum(H):
    hs = [h for h in (1, 5, 10, 20, 40, 80) if h < H]
    mid = H // 2
    if mid > (hs[-1] if hs else 0) and mid < H:
        hs.append(mid)
    hs.append(H)
    return tuple(hs)


def train_field(sim, field, X, lens, epochs=60, batch=32, lr=2e-3, H=250, seed=0,
                l2=1e-3):
    set_seed(seed)
    scale = torch.tensor(SCALE, dtype=torch.float32)
    Xs = X / scale
    w = torch.tensor(LOSS_W, dtype=torch.float32)
    valid = [i for i, L in enumerate(lens) if L > H + 5]
    opt = torch.optim.Adam(field.parameters(), lr=lr)
    hist = []
    best = None
    for h in curriculum(H):
        h = min(h, min(lens[valid]) - 2)
        stage_best, stage_best_loss = None, float("inf")
        for ep in range(epochs):
            mi = torch.tensor(np.random.choice(valid, batch))
            t0 = torch.tensor([np.random.randint(0, int(lens[m]) - h - 1) for m in mi])
            x0 = Xs[mi, t0]
            tgt = torch.stack([Xs[mi, t0 + j] for j in range(1, h + 1)], 1)
            pred = rollout(sim, field, x0, h)
            loss = weighted_loss(pred[:, 1:], tgt, w)
            if l2 > 0:
                loss = loss + l2 * field(x0).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(field.parameters(), 10.0)
            opt.step()
            if float(loss.detach()) < stage_best_loss:
                stage_best_loss = float(loss.detach())
                stage_best = {k: v.detach().clone() for k, v in field.state_dict().items()}
            hist.append(stage_best_loss)
        field.load_state_dict(stage_best)
        best = stage_best
    field.load_state_dict(best)
    return hist


# ---------------------------------------------------------------- certificates
def zeta_from_model(sim, field, rec, man_id, i0=0, eps=1e-4):
    X = rec
    x = X[man_id, i0:i0 + 1, :].clone()

    def f(z):
        xb = sim.step(z)
        return (xb + (field(z) * DT if field is not None else 0.0)).detach()

    J = np.zeros((3, 3))
    for i in range(3):
        e = torch.zeros_like(x)
        e[0, i] = eps
        J[:, i] = ((f(x + e)[0, :3] - f(x - e)[0, :3]) / (2 * eps)).numpy()
    J = (J - np.eye(3)) / DT
    ev = np.linalg.eigvals(J)
    cx = [z for z in ev if abs(z.imag) > 1e-6]
    if not cx:
        return dict(zeta=None, wn=None, period=None)
    z0 = max(cx, key=abs)
    return dict(zeta=float(-z0.real / abs(z0)), wn=float(abs(z0)),
                period=float(2 * np.pi / abs(z0.imag)))


def zeta_from_data(man, min_quiet=1.5):
    """AR(2) fit of theta on the longest stretch with a (near) constant elevator."""
    t, de, th = man["t"], man["de"], man["th"]
    dev = np.abs(de - np.median(de))
    quiet = dev < np.deg2rad(0.7)
    # longest run of True
    best, cur = (0, 0), None
    for i, q in enumerate(quiet):
        if q and cur is None:
            cur = i
        elif not q and cur is not None:
            if i - cur > best[1] - best[0]:
                best = (cur, i)
            cur = None
    if cur is not None and len(quiet) - cur > best[1] - best[0]:
        best = (cur, len(quiet))
    i0, i1 = best
    if (i1 - i0) * DT < min_quiet:
        return None
    y = th[i0:i1].copy()
    y = y - y.mean()
    # theta[k] = a1 theta[k-1] + a2 theta[k-2]
    A = np.vstack([y[1:-1], y[:-2]]).T
    b = y[2:]
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    a1, a2 = coef
    # continuous poles of the AR(2)
    disc = a1 ** 2 + 4 * a2
    if disc >= 0:
        return None
    re, im = a1 / 2, np.sqrt(-disc) / 2
    z = complex(re, im)
    s = np.log(z) / DT
    return dict(zeta=float(-s.real / abs(s)), wn=float(abs(s)),
                period=float(2 * np.pi / abs(s.imag)), n=int(i1 - i0))


# ---------------------------------------------------------------- one seed
def run(seed=0, epochs=60, H=250, width=64, l2=1e-3, defect_init=False):
    torch.set_num_threads(4)
    mans = [cubdata.load_man(cubdata.find(n)[0], dt=DT)
            for n in TRAIN_MANS + HELD_MANS + STALL_MANS]
    sim = MultiSim([m["de"] for m in mans], [m["V"] for m in mans],
                   [m["t"][-1] - m["t"][0] for m in mans])
    X, lens = stack_records(mans)
    ntr = len(TRAIN_MANS)
    Xtr, lens_tr = X[:ntr].clone(), lens[:ntr]
    # the gyro is quantised and the 50 Hz record carries sensor noise; fit the
    # field against a lightly smoothed copy (11 samples = 0.22 s) while every
    # reported error stays on the raw measurements.
    from scipy.signal import savgol_filter
    for i in range(ntr):
        n = int(lens_tr[i])
        for c in (1, 2):
            Xtr[i, :n, c] = torch.tensor(
                savgol_filter(Xtr[i, :n, c].numpy(), 11, 2).astype("float32"))

    field = Field(width=width)
    if defect_init:
        init_from_defect(sim, field, Xtr, lens_tr, seed=seed)
    hist = train_field(sim, field, Xtr, lens_tr, epochs=epochs, H=H, seed=seed, l2=l2)

    res = dict(seed=seed, dt=DT, H=H, epochs=epochs, train=TRAIN_MANS,
               held=HELD_MANS, prior={k: (float(v) if isinstance(v, (int, float)) else None)
                                      for k, v in PAR.items()},
               loss_final=float(hist[-1]) if hist else None)
    scale = torch.tensor(SCALE, dtype=torch.float32)

    def roll(man_id, i0, n):
        x0 = (X[man_id, i0:i0 + 1] / scale)
        ref = (X[man_id, i0:i0 + n + 1] / scale)[None]
        p_b = rollout(sim, None, x0, n)
        p_o = rollout(sim, field, x0, n)
        return ref, p_b, p_o

    def errs(ref, p, chans, upto=None):
        w = torch.zeros(7)
        for c in chans:
            w[c] = 1.0
        pr = p[:, 1:] if upto is None else p[:, 1:upto + 1]
        rf = ref[:, 1:] if upto is None else ref[:, 1:upto + 1]
        num = ((pr - rf).pow(2) * w).sum(-1).mean()
        den = (rf.pow(2) * w).sum(-1).mean().clamp_min(1e-12)
        return float((num / den).sqrt())

    HOR = (25, 50, 100, 200, 350)      # 0.5, 1, 2, 4, 7 s

    res["cases"] = {}
    store = {}
    names = HELD_MANS + STALL_MANS
    for k, mid in enumerate(range(ntr, ntr + len(names))):
        n = int(lens[mid]) - 1
        ref, p_b, p_o = roll(mid, 0, n)
        hs = [h for h in HOR if h <= n]
        res["cases"][names[k]] = dict(
            dur=n * DT, n=n, al_max=float(np.degrees(np.max(mans[mid]["al"]))),
            base_q=errs(ref, p_b, [1]), ours_q=errs(ref, p_o, [1]),
            base_th=errs(ref, p_b, [2]), ours_th=errs(ref, p_o, [2]),
            base_both=errs(ref, p_b, [1, 2]), ours_both=errs(ref, p_o, [1, 2]),
            horizons={str(h): dict(base=errs(ref, p_b, [1, 2], h),
                                   ours=errs(ref, p_o, [1, 2], h)) for h in hs})
        store[names[k]] = (ref[0].numpy(), p_b[0].detach().numpy(),
                           p_o[0].detach().numpy(), mans[mid]["t"])
    # in-sample reference (first training record, from t=0)
    mid0 = 0
    n = min(200, int(lens[mid0]) - 1)
    ref, p_b, p_o = roll(mid0, 0, n)
    res["cases"]["train_" + TRAIN_MANS[0][:20]] = dict(
        dur=n * DT, n=n,
        base_q=errs(ref, p_b, [1]), ours_q=errs(ref, p_o, [1]),
        base_th=errs(ref, p_b, [2]), ours_th=errs(ref, p_o, [2]),
        base_both=errs(ref, p_b, [1, 2]), ours_both=errs(ref, p_o, [1, 2]),
        horizons={str(h): dict(base=errs(ref, p_b, [1, 2], h),
                               ours=errs(ref, p_o, [1, 2], h))
                  for h in [x for x in HOR if x <= n]})

    cert = dict(cases={})
    for k, mid in enumerate(range(ntr, ntr + len(HELD_MANS))):
        zb = zeta_from_model(sim, None, X, mid)
        zo = zeta_from_model(sim, field, X, mid)
        zd = zeta_from_data(mans[mid])
        cert["cases"][HELD_MANS[k]] = dict(prior=zb, model=zo, data=zd)
    cert["train_record"] = dict(
        prior=zeta_from_model(sim, None, X, 0), model=zeta_from_model(sim, field, X, 0),
        data=zeta_from_data(mans[0]))
    res["cert"] = cert

    np.savez(os.path.join(ROOT, "results", f"exp23_traj_seed{seed}.npz"),
             **{f"h{i}_{f}": v[j] for i, (k, v) in enumerate(store.items())
                for j, f in enumerate(["ref", "base", "ours", "t"])})
    torch.save(field.state_dict(), os.path.join(ROOT, "results", f"exp23_field_seed{seed}.pt"))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--H", type=int, default=250)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--out", default="exp23_cub_real.json")
    a = ap.parse_args()
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        r = run(seed=s, epochs=a.epochs, H=a.H, l2=a.l2)
        out.append(r)
        print(f"seed {r['seed']}: " + " | ".join(
            f"{k[:14]} base {v['base_both']:.3f} ours {v['ours_both']:.3f}"
            for k, v in r["cases"].items()), flush=True)
        for k, v in r["cert"]["cases"].items():
            print(f"   zeta {k[:20]:20s} prior {v['prior']['zeta']} model {v['model']['zeta']}"
                  f" data {v['data']['zeta'] if v['data'] else None}", flush=True)
    with open(os.path.join(ROOT, "results", a.out), "w") as f:
        json.dump(out, f, indent=2)
