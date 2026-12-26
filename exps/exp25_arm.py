"""exp25 - DaISy benchmark: flexible robot arm [96-009] and CD-player arm [96-007].

Both records were archived without a documented sampling interval, so the model is
kept in *sample units* (dt = 1).  Domain: precision mechanical arm / servo axis.

Prior  : linear ARX identified by least squares on the first half of each record
         (the classic ARX/subspace legacy model); lag order chosen per record so the
         AR polynomial stays inside the unit circle.
Missing: nonlinear friction / hysteresis / residual higher modes.
DeltaMech: state-only correction field on the ARX state, trained with rollout
         (multi-step) loss so phase drift is penalised.

run: python exps/exp25_arm.py --seeds 3
"""
import argparse, gzip, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.realfield import Field, rel_l2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, nout, nu=None, drop_time=False):
    """load a DaISy .dat.gz; nout = number of output columns (the last ones)."""
    path = name if name.endswith(".dat.gz") else os.path.join(ROOT, f"data/daisy/{name}.dat.gz")
    raw = gzip.open(path, "rt").read().splitlines()
    A = np.array([[float(v) for v in ln.replace(",", " ").split()] for ln in raw if ln.strip()])
    if drop_time:
        A = A[:, 1:]
        nu_eff = A.shape[1] - nout if nu is None else nu
    else:
        nu_eff = A.shape[1] - nout
    return A[:, :nu_eff], A[:, nu_eff:]


def arx_fit(U, Y, nlag):
    n, ny = Y.shape
    nu = U.shape[1]
    rows = n - nlag
    X = np.zeros((rows, nlag * ny + nlag * nu))
    for i in range(nlag):
        X[:, i * ny:(i + 1) * ny] = Y[nlag - 1 - i:n - 1 - i]
        X[:, nlag * ny + i * nu:nlag * ny + (i + 1) * nu] = U[nlag - 1 - i:n - 1 - i]
    T = Y[nlag:]
    lam = 1e-8 * np.trace(X.T @ X) / X.shape[1]
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ T)
    return W


def make_state(U, Y, k, nlag):
    return np.concatenate([Y[k - 1 - i] for i in range(nlag)] +
                          [U[k - 1 - i] for i in range(nlag)])


def spectral_radius(W, ny, nlag):
    A = np.zeros((nlag * ny, nlag * ny))
    A[:ny, :] = W[:nlag * ny, :].T
    A[ny:, :-ny] = np.eye(ny * (nlag - 1))
    return float(np.max(np.abs(np.linalg.eigvals(A))))


class ARXSim:
    def __init__(self, W, U, n_dyn, nlag):
        self.W = torch.as_tensor(W, dtype=torch.float32)
        self.U = torch.as_tensor(U, dtype=torch.float32)
        self.n_dyn = n_dyn
        self.nlag = nlag
        self.n_in = W.shape[0]

    def predict(self, s, field=None):
        y = s @ self.W
        if field is not None:
            y = y + field(s)
        return y

    def step_t(self, x, field=None):
        s, k = x[:, :-1], x[:, -1]
        y = self.predict(s, field)
        ny, nu, nlag = self.n_dyn, self.U.shape[1], self.nlag
        ylags = [y] + [s[:, i * ny:(i + 1) * ny] for i in range(nlag - 1)]
        ulags = [self.U[k.round().long().clamp(max=self.U.shape[0] - 1)]] + \
                [s[:, nlag * ny + i * nu:nlag * ny + (i + 1) * nu] for i in range(nlag - 1)]
        return torch.cat(ylags + ulags + [(k + 1).unsqueeze(1)], 1)


def rollout(sim, field, x0, n, nd):
    x = torch.as_tensor(x0, dtype=torch.float32).unsqueeze(0)
    ys = []
    with torch.no_grad():
        for _ in range(n):
            x = sim.step_t(x, field)
            ys.append(x[0, :nd].clone())
    return torch.stack(ys).numpy()


def rollout_t(sim, field, X0, n, nd):
    x = X0
    ys = []
    for _ in range(n):
        x = sim.step_t(x, field)
        ys.append(x[:, :nd])
    return torch.stack(ys, 1)


class Bounded(torch.nn.Module):
    """correction bounded to +-scale (stability guard for marginally stable ARX)."""

    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return self.scale * torch.tanh(self.base(x) / self.scale)


def run_case(name, nout, nlag, args):
    U, Y = load(name, nout)
    n = len(U)
    half = n // 2
    W = arx_fit(U[:half], Y[:half], nlag)
    rho = spectral_radius(W, nout, nlag)
    sim = ARXSim(W, U, nout, nlag)
    print(f"[{name}] n={n} in={U.shape[1]} out={nout} nlag={nlag} rho={rho:.3f} "
          f"|y|rms={np.sqrt((Y**2).mean()):.3f}", flush=True)
    starts = list(range(half + nlag, n - args.T - 2, args.T))
    res = []
    for sd in range(args.seeds):
        torch.manual_seed(sd)
        ystd = np.sqrt((Y[:half] ** 2).mean(0))
        fld = Bounded(Field(sim.n_in, nout, hidden=args.hidden, depth=args.depth), 0.3 * ystd)
        opt = torch.optim.Adam(fld.parameters(), args.lr)
        rng = np.random.default_rng(sd)
        tr_idx = [k for k in range(nlag + 1, half - 64, 2)]
        for ep in range(args.epochs):
            H = min(32, 2 ** (1 + int(round(4 * ep / max(1, args.epochs - 1)))))
            ks = rng.choice(tr_idx, size=min(48, len(tr_idx)), replace=False)
            X0 = torch.as_tensor(np.stack([np.concatenate([make_state(U, Y, k, nlag), [k]])
                                           for k in ks]), dtype=torch.float32)
            Ytrue = torch.as_tensor(np.stack([Y[k:k + H] for k in ks]), dtype=torch.float32)
            pred = rollout_t(sim, fld, X0, H, nout)
            scale = torch.as_tensor(np.sqrt((Ytrue ** 2).mean(0).numpy() + 1e-9), dtype=torch.float32)
            loss = (((pred - Ytrue) / scale) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fld.parameters(), 5.0)
            opt.step()
            if (ep + 1) % max(1, args.epochs // 4) == 0:
                print(f"  [{name} s{sd}] ep{ep+1} H={H} loss={float(loss):.5f}", flush=True)
        cases = []
        for k0 in starts:
            x0 = np.concatenate([make_state(U, Y, k0, nlag), [k0]]).astype(np.float32)
            pred = rollout(sim, fld, x0, args.T, nout)
            base = rollout(sim, None, x0, args.T, nout)
            true = Y[k0:k0 + args.T]
            cases.append({"k0": int(k0), "base": rel_l2(base, true), "ours": rel_l2(pred, true),
                          "rmse_base": float(np.sqrt(((base - true) ** 2).mean())),
                          "rmse_ours": float(np.sqrt(((pred - true) ** 2).mean()))})
        b = np.median([c["base"] for c in cases]); o = np.median([c["ours"] for c in cases])
        rb = np.median([c["rmse_base"] for c in cases]); ro = np.median([c["rmse_ours"] for c in cases])
        print(f"[{name}] seed{sd}: rel {b:.3f}->{o:.3f} ({b/max(o,1e-9):.2f}x)  rmse {rb:.4f}->{ro:.4f} "
              f"({rb/max(ro,1e-9):.2f}x)  n={len(cases)}", flush=True)
        res.append({"seed": sd, "cases": cases, "median_base": b, "median_ours": o})
        torch.save(fld.base.state_dict(), os.path.join(ROOT, f"results/exp25_{name}_s{sd}.pt"))
    return {"name": name, "n": n, "nlag": nlag, "rho": rho, "runs": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results/exp25_arm.json")
    args = ap.parse_args()
    out = [run_case("robot_arm", 1, 4, args), run_case("CD_player_arm", 2, 2, args)]
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"args": vars(args), "cases": out}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
