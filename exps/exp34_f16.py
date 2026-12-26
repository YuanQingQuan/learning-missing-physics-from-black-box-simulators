"""exp34: F-16 ground vibration test (real full-scale aircraft).
Data: 4TU 10.4121/12954911, 400 Hz, multisine 2-15 Hz, 7 force levels
(12.4-97.8 N RMS). Nonlinearity: clearance + friction at the right
wing-to-payload mounting interface -> resonance shifts with amplitude.

Prior: linear ARX identified on Level 1 (linear regime) only.
Missing mechanism: amplitude-dependent (clearance/friction) stiffness+damping.
Correction: bounded field over the ARX regressor, trained on estimation
levels, tested by free-run simulation on unseen force levels.
"""
import argparse, json, os
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'f16', 'csv')
OUT = os.path.join(ROOT, 'results')
PERIOD = 8192


def load(name, out_col='Acceleration3', drop_periods=1):
    df = pd.read_csv(os.path.join(DATA, name))
    u = df['Force'].to_numpy(np.float64)
    y = df[out_col].to_numpy(np.float64)
    good = np.isfinite(u) & np.isfinite(y)
    u, y = u[good], y[good]
    n = (u.size // PERIOD) * PERIOD
    u, y = u[:n], y[:n]
    k = drop_periods * PERIOD
    return u[k:], y[k:]


def arx_fit(U, Y, nlag, ridge=1e-6):
    T = Y.size - nlag
    r = np.arange(nlag, nlag + T)
    X = np.empty((T, 2 * nlag))
    for j in range(nlag):
        X[:, j] = U[r - j]
        X[:, nlag + j] = Y[r - 1 - j]
    t = Y[r]
    G = X.T @ X
    G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    w = np.linalg.solve(G, X.T @ t)
    e = float(np.sqrt(((X @ w - t) ** 2).mean()) / (t.std() + 1e-12))
    a = np.r_[1.0, -w[nlag:]]
    rho = float(np.abs(np.roots(a)).max())
    return w, e, rho


def pick_nlag(U, Y, cands=(2, 4, 8, 12, 16, 24, 32, 48)):
    best = (1e9, 2)
    for nl in cands:
        w, e, rho = arx_fit(U, Y, nl)
        if rho > 0.999 or not np.isfinite(e):
            continue
        if e < best[0]:
            best = (e, nl)
    return best[1], best[0]


class Field(nn.Module):
    def __init__(self, n_in, hidden, depth, scale):
        super().__init__()
        lay, d = [], n_in
        for _ in range(depth):
            lay += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        lay.append(last)
        self.net = nn.Sequential(*lay)
        self.scale = float(scale)

    def forward(self, x):
        return self.scale * torch.tanh(self.net(x).squeeze(-1) / self.scale)


def free_run(w_t, net, up, uh, yh, T):
    """up (B,T) future drives; uh/yh (B,nlag) past u / y. returns (B,T)."""
    preds = []
    for k in range(T):
        buf = torch.cat([up[:, k:k + 1], uh[:, :-1], yh], 1)
        p = buf @ w_t
        if net is not None:
            p = p + net(buf)
        preds.append(p)
        uh = torch.cat([up[:, k:k + 1], uh[:, :-1]], 1)
        yh = torch.cat([p.unsqueeze(1), yh[:, :-1]], 1)
    return torch.stack(preds, 1)


def windows(U, Y, starts, T, nlag):
    starts = np.asarray(starts, dtype=np.int64)
    j = np.arange(nlag, dtype=np.int64)
    idx = starts[:, None] + np.arange(T, dtype=np.int64)[None, :]
    up = U[idx]
    uh = U[starts[:, None] - 1 - j[None, :]]
    yh = Y[starts[:, None] - 1 - j[None, :]]
    yy = Y[idx]
    return (torch.tensor(up, dtype=torch.float32),
            torch.tensor(uh, dtype=torch.float32),
            torch.tensor(yh, dtype=torch.float32),
            torch.tensor(yy, dtype=torch.float32))


def rel_l2(p, t):
    return float(np.sqrt(((p - t) ** 2).sum()) / np.sqrt((t ** 2).sum()))


def main(args):
    torch.set_num_threads(4)
    out = {}
    recs_raw = {n: load(n, args.out_col) for n in args.all_levels}
    # normalise u,y by the train-record std so the field sees O(1) inputs
    us = np.concatenate([recs_raw[n][0] for n in args.train])
    ys = np.concatenate([recs_raw[n][1] for n in args.train])
    su, sy = float(us.std()), float(ys.std())
    recs = {n: (u / su, y / sy) for n, (u, y) in recs_raw.items()}
    out['su'], out['sy'] = su, sy
    u1, y1 = recs[args.levels[0]]
    nlag, e1 = pick_nlag(u1, y1)
    w, _, _ = arx_fit(u1, y1, nlag)
    out['nlag'] = nlag
    out['prior_one_step_rel_lvl1'] = e1
    print('su %.4g sy %.4g  nlag %d  lvl1 one-step rel %.4g' % (su, sy, nlag, e1), flush=True)
    T, stride = args.T, args.stride
    w_t = torch.tensor(w, dtype=torch.float32)

    flat = []
    for name in args.train:
        U, Y = recs[name]
        st = np.arange(nlag, Y.size - T + 1, stride)
        flat += [(U, Y, s) for s in st]
    rng = np.random.RandomState(0)
    order = rng.permutation(len(flat))
    ntr = int(len(flat) * 0.85)
    sel = [flat[i] for i in order[:ntr]]

    byrec = {}
    for (U, Y, s) in sel:
        byrec.setdefault(id(U), (U, Y, []))[2].append(s)
    parts = [windows(U, Y, np.array(st), T, nlag) for (U, Y, st) in byrec.values()]
    up = torch.cat([p[0] for p in parts]); uh = torch.cat([p[1] for p in parts])
    yh = torch.cat([p[2] for p in parts]); yy = torch.cat([p[3] for p in parts])
    print('train windows', up.shape[0], flush=True)

    # one-step prior residual on training records -> guard band
    r1 = []
    for name in args.train:
        U, Y = recs[name]
        T1 = Y.size - nlag
        r = np.arange(nlag, nlag + T1)
        X1 = np.empty((T1, 2 * nlag))
        for j in range(nlag):
            X1[:, j] = U[r - j]
            X1[:, nlag + j] = Y[r - 1 - j]
        r1.append(Y[r] - X1 @ w)
    r1 = np.concatenate(r1)
    resid_rms = float(np.sqrt((r1 ** 2).mean()))
    guard = args.gm * resid_rms
    out['resid_rms'] = resid_rms
    out['guard'] = guard
    print('one-step resid_rms %.4g guard %.4g' % (resid_rms, guard), flush=True)

    runs = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        net = Field(2 * nlag, args.hidden, args.depth, guard)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        lossf = nn.MSELoss()
        for ep in range(args.epochs):
            perm = torch.randperm(up.shape[0])
            for i in range(0, up.shape[0], args.bs):
                b = perm[i:i + args.bs]
                pred = free_run(w_t, net, up[b], uh[b], yh[b], T)
                loss = lossf(pred, yy[b])
                opt.zero_grad(); loss.backward(); opt.step()
        torch.save(net.state_dict(), os.path.join(OUT, f'exp34_f16_s{seed}.pt'))
        res = {}
        for name in args.test:
            U, Y = recs[name]
            st = np.arange(nlag, Y.size - args.evalT + 1, args.evalT)
            a, b, c, d = windows(U, Y, st, args.evalT, nlag)
            with torch.no_grad():
                pb = free_run(w_t, None, a, b, c, args.evalT).numpy()
                po = free_run(w_t, net, a, b, c, args.evalT).numpy()
            tt = d.numpy()
            rb, ro = rel_l2(pb.ravel(), tt.ravel()), rel_l2(po.ravel(), tt.ravel())
            # one-step ahead with true history
            s1 = np.arange(nlag, Y.size)
            a1, b1, c1, d1 = windows(U, Y, s1, 1, nlag)
            with torch.no_grad():
                q1b = free_run(w_t, None, a1, b1, c1, 1).numpy().ravel()
                q1o = free_run(w_t, net, a1, b1, c1, 1).numpy().ravel()
            t1 = d1.numpy().ravel()
            res[name] = dict(base=rb, ours=ro, x=rb / ro,
                             base1=rel_l2(q1b, t1), ours1=rel_l2(q1o, t1),
                             x1=rel_l2(q1b, t1) / rel_l2(q1o, t1))
        runs.append(dict(seed=seed, test=res))
        print(json.dumps(runs[-1]), flush=True)

    out['runs'] = runs
    json.dump(out, open(os.path.join(OUT, 'exp34_f16.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_col', default='Acceleration3')
    ap.add_argument('--levels', nargs='+', default=['F16Data_FullMSine_Level1.csv'])
    ap.add_argument('--all_levels', nargs='+', default=['F16Data_FullMSine_Level1.csv',
                                             'F16Data_FullMSine_Level2_Validation.csv',
                                             'F16Data_FullMSine_Level3.csv',
                                             'F16Data_FullMSine_Level4_Validation.csv',
                                             'F16Data_FullMSine_Level5.csv',
                                             'F16Data_FullMSine_Level6_Validation.csv',
                                             'F16Data_FullMSine_Level7.csv'])
    ap.add_argument('--train', nargs='+', default=['F16Data_FullMSine_Level3.csv',
                                                  'F16Data_FullMSine_Level5.csv'])
    ap.add_argument('--test', nargs='+', default=['F16Data_FullMSine_Level2_Validation.csv',
                                                  'F16Data_FullMSine_Level4_Validation.csv',
                                                  'F16Data_FullMSine_Level6_Validation.csv',
                                                  'F16Data_FullMSine_Level7.csv'])
    ap.add_argument('--T', type=int, default=256)
    ap.add_argument('--stride', type=int, default=256)
    ap.add_argument('--evalT', type=int, default=2048)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--gm', type=float, default=0.5)
    main(ap.parse_args())
