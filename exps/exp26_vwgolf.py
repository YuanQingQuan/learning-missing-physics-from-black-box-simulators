"""exp26 - Stanford VW Golf autonomous-driving data (real, 200 Hz).

Domain: road vehicle lateral dynamics.
State:  x = [V_y, r, psi, delta, V_x, s, man]   (dynamic block = first 3)
Prior : single-track model with *linear* tyres (nominal cornering stiffness).
Missing mechanism: tyre force saturation / load transfer at the friction limit
                  (dataset reaches |a_y| ~ 12 m/s^2 = 1.2 g on Thunderhill West).

run:  python exps/exp26_vwgolf.py --seeds 3 --epochs 60
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.realfield import Field, rollout, train_field, rel_l2, per_channel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- vehicle parameters (VW Golf Mk7 hatch, nominal literature values) ----- #
M, IZ = 1400.0, 2500.0
LF, LR = 1.05, 1.55
CF0, CR0 = 90_000.0, 95_000.0     # N/rad, linear-tyre prior
DT = 0.01                          # 100 Hz after decimation
SEG = 3.0                          # s per segment


class VWSim:
    n_state, n_dyn, n_in = 7, 3, 5
    xnames = ["Vy", "r", "psi", "delta", "Vx", "s", "man"]
    unames = ["Vy", "r", "psi"]

    def __init__(self, tabs, lens, cf=CF0, cr=CR0, dt=DT):
        # tabs: (nman, nmax, 2) float32 [delta, Vx];  lens: (nman,)
        self.tabs = torch.as_tensor(tabs, dtype=torch.float32)
        self.lens = torch.as_tensor(lens, dtype=torch.int64)
        self.cf, self.cr = float(cf), float(cr)
        self.dt = dt
        self.nman, self.nmax = tabs.shape[0], tabs.shape[1]

    # ---- prescribed channel lookup --------------------------------------- #
    def _idx(self, x):
        man = x[:, 6].round().long().clamp(0, self.nman - 1)
        L = self.lens[man]
        s = x[:, 5].clamp(0.0, 1.0)
        i = (s * (L - 1).float()).round().long().clamp(0, (L - 2).max())
        return man, i, L

    def _inp(self, x):
        man, i, L = self._idx(x)
        d0 = self.tabs[man, i, 0]
        d1 = self.tabs[man, (i + 1).clamp(max=self.nmax - 1), 0]
        v0 = self.tabs[man, i, 1]
        v1 = self.tabs[man, (i + 1).clamp(max=self.nmax - 1), 1]
        return d0, v0, (d1 - d0) / self.dt, (v1 - v0) / self.dt, L

    # ---- dynamics (torch, batched) --------------------------------------- #
    def f(self, x, c):
        Vy, r, psi, delta, Vx = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]
        d0, v0, ddot, vdot, L = self._inp(x)
        delta = d0
        Vx = torch.clamp(v0, min=2.0)
        af = (Vy + LF * r) / Vx - delta
        ar = (Vy - LR * r) / Vx
        Fyf = -self.cf * af
        Fyr = -self.cr * ar
        cd = torch.cos(delta)
        dVy = (Fyf * cd + Fyr) / M - Vx * r
        dr = (LF * Fyf * cd - LR * Fyr) / IZ
        dpsi = r
        dx = torch.zeros_like(x)
        d = torch.stack([dVy, dr, dpsi], 1)
        if c is not None:
            d = d + c
        dx[:, :3] = d
        dx[:, 3] = ddot
        dx[:, 4] = vdot
        dx[:, 5] = 1.0 / ((L - 1).float() * self.dt)
        return dx

    def norm(self, x):
        """grip-invariant field input: axle slip angles, speed, steer, phase."""
        Vy, r, delta, Vx = x[:, 0], x[:, 1], x[:, 3], torch.clamp(x[:, 4], min=2.0)
        af = (Vy + LF * r) / Vx - delta
        ar = (Vy - LR * r) / Vx
        return torch.stack([af * 4.0, ar * 4.0, Vx / 30.0, delta, x[:, 5]], 1)

    def step_t(self, x, field=None):
        c = field(self.norm(x)) if field is not None else None
        h = self.dt
        k1 = self.f(x, c)
        k2 = self.f(x + 0.5 * h * k1, c)
        k3 = self.f(x + 0.5 * h * k2, c)
        k4 = self.f(x + h * k3, c)
        x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x = torch.cat([x[:, :5], x[:, 5:6].clamp(0, 1), x[:, 6:7]], 1)
        return x

    # ---- numpy reference (no correction) --------------------------------- #
    def rhs_np(self, x):
        Vy, r, psi, delta, Vx, s, man = [float(v) for v in x]
        man = int(round(man)); L = int(self.lens[man])
        i = int(round(s * (L - 2))); i = max(0, min(L - 2, i))
        delta = float(self.tabs[man, i, 0]); Vx = max(2.0, float(self.tabs[man, i, 1]))
        ddot = (float(self.tabs[man, i + 1, 0]) - delta) / self.dt
        vdot = (float(self.tabs[man, i + 1, 1]) - Vx) / self.dt
        af = (Vy + LF * r) / Vx - delta
        ar = (Vy - LR * r) / Vx
        Fyf, Fyr = -self.cf * af, -self.cr * ar
        cd = np.cos(delta)
        return np.array([(Fyf * cd + Fyr) / M - Vx * r,
                         (LF * Fyf * cd - LR * Fyr) / IZ,
                         r, ddot, vdot,
                         1.0 / ((self.lens[man] - 1) * self.dt), 0.0])


def rk4_np(sim, x):
    h = sim.dt
    k1 = sim.rhs_np(x); k2 = sim.rhs_np(x + .5 * h * k1)
    k3 = sim.rhs_np(x + .5 * h * k2); k4 = sim.rhs_np(x + h * k3)
    y = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    y[5] = min(1.0, max(0.0, y[5]))
    return y


# --------------------------------------------------------------------------- #
def load_csv(path, decim=2):
    A = np.genfromtxt(path, delimiter=",", skip_header=2, names=True)
    t = A["t_s"]
    keys = ["Vy_mps", "yawRate_radps", "yawAngle_rad", "roadWheelAngle_rad", "Vx_mps"]
    Y = np.stack([A[k] for k in keys], 1)[::decim]
    t = t[::decim]
    ok = np.isfinite(Y).all(1)
    return t, Y, ok


def build(paths, decim=2, seg_s=SEG, vmin=6.0, use_frac=1.0):
    """cut recording into segments; returns segs, tabs"""
    segs, tabs = [], []
    nd = int(seg_s / (DT))
    man = 0
    for p in paths:
        if not os.path.exists(p):
            continue
        t, Y, ok = load_csv(p, decim)
        n = len(t)
        start = 0
        while start + nd < n:
            sl = slice(start, start + nd)
            if not ok[sl].all():
                start += nd // 2
                continue
            y = Y[sl]
            if y[:, 4].min() < vmin or np.abs(y[:, 1]).max() < 0.05:
                start += nd // 2
                continue
            tabs.append(y[:, [3, 4]].astype(np.float32))
            segs.append({"Y": y.astype(np.float32), "man": man})
            man += 1
            start += nd
    nmax = max(len(t) for t in tabs)
    nman = len(tabs)
    T = np.zeros((nman, nmax, 2), np.float32)
    L = np.zeros(nman, np.int64)
    for i, tb in enumerate(tabs):
        T[i, :len(tb)] = tb
        L[i] = len(tb)
    full = []
    for s in segs:
        y = s["Y"]
        x0 = np.array([y[0, 0], y[0, 1], y[0, 2], y[0, 3], y[0, 4], 0.0, s["man"]], np.float32)
        full.append({"x0": x0, "Y": y, "man": s["man"]})
    sim = VWSim(T, L)
    return sim, full, T, L


# --------------------------------------------------------------------------- #
def run(seed, args, sim, tr, te_same, te_cross):
    t0 = time.time()
    fld = Field(sim.n_in, 3, hidden=args.hidden, depth=args.depth)
    scale = np.array([0.6, 0.5, 0.5], np.float32)      # Vy, r, psi
    w = np.array([1.0, 1.5, 0.3], np.float32)
    cfg = dict(seed=seed, epochs=args.epochs, horizons=[1, 2, 4, 8, 16],
               H=args.H, bs=32, lr=3e-3, l2=1e-6, scale=scale, w=w)
    train_field(sim, fld, tr, cfg, log=lambda s: print(s, flush=True), tag=f"s{seed}")
    dt = time.time() - t0

    out = {"seed": seed, "train_s": dt, "cases": []}
    for name, segs, kind in [("train", tr, "train"), ("held_same", te_same, "held"),
                             ("held_cross", te_cross, "cross")]:
        for k, s in enumerate(segs):
            T = args.evalT
            if T > len(s["Y"]) - 1:
                continue
            base = [s["x0"].copy()]
            for _ in range(T):
                base.append(rk4_np(sim, base[-1]))
            base = np.stack(base)[1:, :3]
            ours = rollout(sim, fld, s["x0"], T)[1:, :3]
            true = s["Y"][1:T + 1, :3]
            out["cases"].append({"split": kind, "k": k, "T": T,
                                 "base": rel_l2(base, true), "ours": rel_l2(ours, true),
                                 "base_ch": per_channel(base, true).tolist(),
                                 "ours_ch": per_channel(ours, true).tolist()})
    return out, fld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--H", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--evalT", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/exp26_vwgolf.json")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.seeds, args.evalT = 3, 1, 60

    pa = os.path.join(ROOT, "data/vwgolf/2023-11.csv")
    pb = os.path.join(ROOT, "data/vwgolf/2023-11_1.csv")
    sim_a, segs_a, _, _ = build([pa])
    segs_b = build([pb])[1] if os.path.exists(pb) else []
    print(f"segments: A={len(segs_a)} B={len(segs_b)}", flush=True)
    tr = [s for i, s in enumerate(segs_a) if i % 2 == 0]
    te_same = [s for i, s in enumerate(segs_a) if i % 2 == 1]
    te_cross = segs_b[:8]
    # rebuild sim over union of tables so all man indices are valid
    allsegs = segs_a + segs_b
    TT = [s["Y"][:, [3, 4]] for s in allsegs]
    nmax = max(len(t) for t in TT)
    T = np.zeros((len(TT), nmax, 2), np.float32); L = np.zeros(len(TT), np.int64)
    for i, tb in enumerate(TT):
        T[i, :len(tb)] = tb; L[i] = len(tb)
        allsegs[i]["man"] = i
        allsegs[i]["x0"][6] = i
    # ---- identify the two cornering stiffnesses on the training split ----- #
    A = np.zeros((2, 2)); b = np.zeros(2)
    for s in allsegs[:len(segs_a)][0::2]:
        Y = s["Y"]
        Vy, r, delta, Vx = Y[:, 0], Y[:, 1], Y[:, 3], np.maximum(Y[:, 4], 2.0)
        dVy = np.diff(Vy) / DT; dr = np.diff(r) / DT
        Vy, r, delta, Vx = Vy[:-1], r[:-1], delta[:-1], Vx[:-1]
        af = (Vy + LF * r) / Vx - delta
        ar = (Vy - LR * r) / Vx
        cd = np.cos(delta)
        p = np.stack([-af * cd / M, -ar / M])
        q = np.stack([-LF * af * cd / IZ, LR * ar / IZ])
        A += p @ p.T + q @ q.T
        b += p @ (dVy + Vx * r) + q @ dr
    cf, cr = np.linalg.solve(A, b)
    print(f"identified linear tyres: Cf={cf/1e3:.1f} kN/rad  Cr={cr/1e3:.1f} kN/rad", flush=True)
    sim = VWSim(T, L, cf=cf, cr=cr)
    tr = allsegs[:len(segs_a)][0::2]
    te_same = allsegs[:len(segs_a)][1::2]
    te_cross = allsegs[len(segs_a):][:8]

    res = []
    for k in range(args.seeds):
        out, fld = run(k, args, sim, tr, te_same, te_cross)
        res.append(out)
        c = out["cases"]
        f = lambda sp: (np.median([x["base"] for x in c if x["split"] == sp]),
                        np.median([x["ours"] for x in c if x["split"] == sp]))
        b, o = f("held"); bc, oc = f("cross")
        print(f"seed{k}: held {b:.3f}->{o:.3f} ({b/o:.1f}x)  cross {bc:.3f}->{oc:.3f} ({bc/oc:.1f}x)  {out['train_s']:.0f}s", flush=True)
        torch.save(fld.state_dict(), os.path.join(ROOT, f"results/exp26_field_s{k}.pt"))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"args": vars(args), "cf": float(cf), "cr": float(cr), "runs": res}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
