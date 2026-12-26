"""exp24 - NeuroBEM agile quadrotor flights (UZH RPG, real Vicon 400 Hz).

Domain: multirotor flight dynamics.
State  x = [vx,vy,vz (body, dynamic), wx,wy,wz, qx,qy,qz,qw, u, s, man]
Inputs (measured, prescribed): body rates, attitude quaternion, u = sum(motor^2)
Prior  : textbook quadrotor - thrust along body z only,  f = [0,0,k*u],  k fitted
         once on the training split.  No drag, no flapping, no rotor damping.
Missing: aerodynamic force in x/y (rotor drag, blade flapping, parasitic drag).

Labels come straight from the motion capture:  v_dot = a_sf + R^T g - w x v.

run: python exps/exp24_quad.py --seeds 3 --epochs 60
"""
import argparse, io, json, os, sys, time, zipfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.realfield import Field, rollout, train_field, rel_l2, per_channel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "data/neurobem/processed_data.zip")
CACHE = os.path.join(ROOT, "data/neurobem/quad_cache.npz")
G = 9.81
M = 0.772
DT = 0.005          # 200 Hz after decimation by 2


def quat_R(q):
    """q = (x,y,z,w) -> rotation body->world, vectorised."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_cache(decim=2, log=print):
    z = zipfile.ZipFile(ZIP)
    names = sorted([n for n in z.namelist() if n.endswith(".csv")])
    segs = []
    t0 = time.time()
    for i, n in enumerate(names):
        raw = z.read(n).decode()
        arr = np.loadtxt(io.StringIO(raw), delimiter=",", skiprows=1)
        if arr.ndim != 2 or len(arr) < 60:
            continue
        a = arr[::decim]
        t = a[:, 0]
        vel = a[:, 14:17]
        quat = a[:, 7:11]
        om = a[:, 4:7]
        acc = a[:, 11:14]
        mot = a[:, 20:24]
        u = (mot ** 2).sum(1)
        flight = os.path.basename(n).rsplit("_seg_", 1)[0]
        segs.append(dict(name=n, flight=flight, t=t, vel=vel, quat=quat, om=om,
                         acc=acc, u=u, mot=mot))
        if log and i % 50 == 0:
            log(f"  parsed {i}/{len(names)} ({time.time()-t0:.0f}s)")
    # common length for padding
    nmax = max(len(s["t"]) for s in segs)
    n = len(segs)
    P = {k: np.zeros((n, nmax, segs[0][k].shape[1]), np.float32)
         for k in ["vel", "quat", "om", "acc", "mot"]}
    U = np.zeros((n, nmax), np.float32)
    L = np.zeros(n, np.int64)
    for i, s in enumerate(segs):
        m = len(s["t"])
        L[i] = m
        for k in P:
            P[k][i, :m] = s[k]
        U[i, :m] = s["u"]
    np.savez_compressed(CACHE, vel=P["vel"], quat=P["quat"], om=P["om"],
                        acc=P["acc"], mot=P["mot"], u=U, lens=L,
                        flights=np.array([s["flight"] for s in segs]))
    return dict(vel=P["vel"], quat=P["quat"], om=P["om"], acc=P["acc"],
                u=U, lens=L, flights=np.array([s["flight"] for s in segs]))


def labels(d, i):
    """v_dot (body) and prior thrust for segment i."""
    L = int(d["lens"][i])
    q = d["quat"][i, :L]; om = d["om"][i, :L]; v = d["vel"][i, :L]
    acc = d["acc"][i, :L]; u = d["u"][i, :L]
    R = quat_R(q.astype(np.float64))
    g_b = np.einsum("nji,j->ni", R, np.array([0, 0, -G]))
    vdot = acc + g_b - np.cross(om, v)
    return vdot, R, u


class QuadSim:
    n_state, n_dyn, n_in = 13, 3, 12
    xnames = ["vx", "vy", "vz", "wx", "wy", "wz", "qx", "qy", "qz", "qw", "u", "s", "man"]

    def __init__(self, d, k, dt=DT):
        self.d = d
        self.k = float(k)
        self.dt = dt
        n, nmax = d["lens"].shape[0], d["u"].shape[1]
        self.quat = torch.as_tensor(d["quat"], dtype=torch.float32)
        self.om = torch.as_tensor(d["om"], dtype=torch.float32)
        self.u = torch.as_tensor(d["u"], dtype=torch.float32)
        self.lens = torch.as_tensor(d["lens"], dtype=torch.int64)
        self.nman, self.nmax = n, nmax
        self._Rcache = None

    def _idx(self, x):
        man = x[:, 12].round().long().clamp(0, self.nman - 1)
        L = self.lens[man]
        s = x[:, 11].clamp(0, 1)
        i = (s * (L - 1).float()).round().long().clamp(0, (L - 2).max())
        return man, i, L

    def f(self, x, c):
        v = x[:, :3]
        man, i, L = self._idx(x)
        i1 = (i + 1).clamp(max=self.nmax - 1)
        om = self.om[man, i]                    # (B,3)
        q = self.quat[man, i]                   # (B,4) x,y,z,w
        uu = self.u[man, i]
        # body->world for gravity
        xq, yq, zq, wq = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R_T_g = torch.stack([
            2 * (xq * zq - yq * wq) * (-G) + 0 * uu,
            2 * (yq * zq + xq * wq) * (-G),
            (1 - 2 * (xq * xq + yq * yq)) * (-G)], 1)
        f_prior = torch.stack([0 * uu, 0 * uu, self.k * uu], 1)
        dv = f_prior / M + R_T_g - torch.cross(om, v, dim=1)
        if c is not None:
            dv = dv + c / M
        # prescribed channels
        om1 = self.om[man, i1]; om0 = self.om[man, i]
        q1 = self.quat[man, i1]; q0 = self.quat[man, i]
        u1 = self.u[man, i1]; u0 = self.u[man, i]
        dot = lambda a, b: (a - b) / self.dt
        dx = torch.cat([dv, dot(om1, om0), dot(q1, q0), (u1 - u0).unsqueeze(1),
                        (1.0 / ((L - 1).float() * self.dt)).unsqueeze(1),
                        torch.zeros_like(uu).unsqueeze(1)], 1)
        return dx

    def norm(self, x):
        """field input: measured channels only - no segment index, u scaled."""
        z = x.clone()
        z = torch.cat([z[:, :10], z[:, 10:11] * 1e-6, z[:, 11:12]], 1)
        return z

    def step_t(self, x, field=None):
        c = field(self.norm(x)) if field is not None else None
        h = self.dt
        k1 = self.f(x, c); k2 = self.f(x + .5 * h * k1, c)
        k3 = self.f(x + .5 * h * k2, c); k4 = self.f(x + h * k3, c)
        y = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return torch.cat([y[:, :11], y[:, 11:12].clamp(0, 1), y[:, 12:13]], 1)

    # numpy reference
    def rhs_np(self, x):
        man = int(round(x[12])); L = int(self.lens[man])
        s = float(x[11]); i = max(0, min(L - 2, int(round(s * (L - 2)))))
        om = self.om[man, i].numpy(); q = self.quat[man, i].numpy(); uu = float(self.u[man, i])
        R = quat_R(q); g_b = R.T @ np.array([0, 0, -G])
        f = np.array([0, 0, self.k * uu])
        dv = f / M + g_b - np.cross(om, x[:3])
        om1 = self.om[man, i + 1].numpy(); q1 = self.quat[man, i + 1].numpy()
        u1 = float(self.u[man, i + 1])
        return np.concatenate([dv, (om1 - om) / self.dt, (q1 - q) / self.dt,
                               [(u1 - uu) / self.dt, 1.0 / ((L - 1) * self.dt), 0.0]])


def rk4_np(sim, x):
    h = sim.dt
    k1 = sim.rhs_np(x); k2 = sim.rhs_np(x + .5 * h * k1)
    k3 = sim.rhs_np(x + .5 * h * k2); k4 = sim.rhs_np(x + h * k3)
    y = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    y[11] = min(1.0, max(0.0, y[11]))
    return y


def make_segments(d, idxs, T, k):
    """slice each segment into windows of T steps; truth = integrated measured v_dot."""
    out = []
    for i in idxs:
        L = int(d["lens"][i])
        vd, _, _ = labels(d, i)
        for a in range(0, L - T - 2, T):
            q = d["quat"][i, a]; v = d["vel"][i, a]; om = d["om"][i, a]
            x0 = np.concatenate([v, om, q, [d["u"][i, a], a / max(1, L - 1), i]]).astype(np.float32)
            Y = d["vel"][i, a + 1:a + T + 1, :].astype(np.float32)
            out.append(dict(x0=x0, Y=Y, man=i, a=a, T=T))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--H", type=int, default=100)
    ap.add_argument("--evalT", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--l2", type=float, default=1e-6)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of segments used")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/exp24_quad.json")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.seeds, args.evalT = 3, 1, 80

    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        print("cache loaded", d["lens"].shape, flush=True)
    else:
        d = build_cache()
    flights = np.unique(d["flights"])
    rng = np.random.default_rng(0)
    te_f = set(rng.choice(flights, size=max(1, len(flights) // 5), replace=False))
    tr_idx = [i for i in range(len(d["lens"])) if d["flights"][i] not in te_f]
    te_idx = [i for i in range(len(d["lens"])) if d["flights"][i] in te_f]
    if args.frac < 1.0:
        tr_idx = tr_idx[:int(len(tr_idx) * args.frac)]
    print(f"flights {len(flights)}  train segs {len(tr_idx)}  test segs {len(te_idx)}", flush=True)

    # ---- fit thrust coefficient on training data -------------------------- #
    num = den = 0.0
    for i in tr_idx[:120]:
        L = int(d["lens"][i])
        q = d["quat"][i, :L]; om = d["om"][i, :L]; v = d["vel"][i, :L]
        acc = d["acc"][i, :L]; u = d["u"][i, :L]
        R = quat_R(q.astype(np.float64))
        g_b = np.einsum("nji,j->ni", R, np.array([0, 0, -G]))
        need = acc + g_b - np.cross(om, v)          # true v_dot
        dz = need[:, 2] - (g_b[:, 2] - np.cross(om, v)[:, 2])   # = k*u/M
        num += float((u * dz).sum()); den += float((u * u).sum())
    k = M * num / den
    print(f"fitted thrust coefficient k = {k:.3e}  (k*u at hover -> {k*np.median(d['u'][tr_idx]):.2f} N)", flush=True)

    sim = QuadSim(d, k)
    T, Te = args.H, args.evalT
    tr = make_segments(d, tr_idx, T, k)
    print(f"train windows {len(tr)}", flush=True)

    res = []
    for sd in range(args.seeds):
        t0 = time.time()
        fld = Field(sim.n_in, 3, hidden=args.hidden, depth=args.depth)
        cfg = dict(seed=sd, epochs=args.epochs, horizons=[1, 2, 4, 8, 16], H=T,
                   bs=32, lr=3e-3, l2=args.l2,
                   scale=np.array([1.0, 1.0, 1.0], np.float32),
                   w=np.array([1.0, 1.0, 1.0], np.float32))
        train_field(sim, fld, tr, cfg, log=lambda s: print(s, flush=True), tag=f"s{sd}")
        cases = []
        rng_e = np.random.default_rng(123)
        X0, VTRUE, META = [], [], []
        for i in te_idx:
            L = int(d["lens"][i])
            if L < Te + 4:
                continue
            starts = list(range(0, L - Te - 2, max(1, (L - Te) // 8)))
            if len(starts) > 8:
                starts = list(rng_e.choice(starts, size=8, replace=False))
            for a in starts:
                q = d["quat"][i, a]; v = d["vel"][i, a]; om = d["om"][i, a]
                X0.append(np.concatenate([v, om, q, [d["u"][i, a], a / max(1, L - 1), i]]))
                VTRUE.append(d["vel"][i, a + 1:a + Te + 1, :])
                META.append((i, int(a), str(d["flights"][i])))
        X0 = torch.tensor(np.stack(X0), dtype=torch.float32)
        VTRUE = np.stack(VTRUE).astype(np.float64)                    # (N,Te,3)
        # collect trajectories (batched over all windows)
        def traj(field):
            X = X0.clone(); out = []
            with torch.no_grad():
                for _ in range(Te):
                    X = sim.step_t(X, field)
                    out.append(X[:, :3].numpy())
            return np.stack(out, 1)
        B = traj(None); O = traj(fld)
        for j, (i, a, fl) in enumerate(META):
            vt = VTRUE[j]; base = B[j]; ours = O[j]
            cases.append({"seg": i, "a": a, "flight": fl,
                          "base": rel_l2(base, vt, 1.0), "ours": rel_l2(ours, vt, 1.0),
                          "rmse_base": float(np.sqrt(((base - vt) ** 2).mean())),
                          "rmse_ours": float(np.sqrt(((ours - vt) ** 2).mean())),
                          "v_rms": float(np.sqrt((vt ** 2).mean()))})
        fast = [c for c in cases if c["v_rms"] > 6.0]
        b = np.median([c["base"] for c in cases]); o = np.median([c["ours"] for c in cases])
        rb = np.median([c["rmse_base"] for c in cases]); ro = np.median([c["rmse_ours"] for c in cases])
        fb = np.median([c["rmse_base"] for c in fast]) if fast else float("nan")
        fo = np.median([c["rmse_ours"] for c in fast]) if fast else float("nan")
        print(f"seed{sd}: all n={len(cases)} rmse {rb:.3f}->{ro:.3f} m/s ({rb/ro:.2f}x) | "
              f"fast n={len(fast)} (|v|>6) rmse {fb:.3f}->{fo:.3f} ({fb/fo:.2f}x) | {time.time()-t0:.0f}s", flush=True)
        res.append({"seed": sd, "k": k, "cases": cases, "median_base": b, "median_ours": o,
                    "train_s": time.time() - t0})
        torch.save(fld.state_dict(), os.path.join(ROOT, f"results/exp24_field_s{sd}.pt"))
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"args": vars(args), "runs": res}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
