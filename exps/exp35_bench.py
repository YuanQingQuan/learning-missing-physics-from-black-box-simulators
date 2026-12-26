"""exp35: two nonlinearbenchmark.org standards, same pipeline as exp34.
  Silverbox   - Duffing circuit, cubic stiffness; train on constant-amplitude
                multisine, test on growing-amplitude 'arrow' (amplitude
                extrapolation). Missing mechanism: cubic stiffness.
  Cascaded_Tanks - sqrt outflow + overflow saturation; train/test 1024 pts.
Both: linear ARX prior -> bounded correction field -> free-run simulation.
"""
import argparse, json, os
import os
import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp34_f16 import Field, free_run, windows, arx_fit, pick_nlag, rel_l2, OUT

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get(bench):
    import nonlinear_benchmarks as nb
    if bench == 'silverbox':
        tr, te = nb.Silverbox(train_test_split=True)
        return (np.asarray(tr.u), np.asarray(tr.y)), \
               [('SB-test-interp', np.asarray(te[0].u), np.asarray(te[0].y)),
                ('SB-arrow-extrap', np.asarray(te[1].u), np.asarray(te[1].y)),
                ('SB-arrow-noextrap', np.asarray(te[2].u), np.asarray(te[2].y))]
    else:
        tr, te = nb.Cascaded_Tanks(train_test_split=True)
        return (np.asarray(tr.u), np.asarray(tr.y)), \
               [('CT-test', np.asarray(te.u), np.asarray(te.y))]


def run(bench, args):
    (u_tr, y_tr), tests = get(bench)
    su, sy = float(u_tr.std()), float(y_tr.std())
    U, Y = u_tr / su, y_tr / sy
    nlag, e1 = pick_nlag(U, Y)
    if args.nlag > 0:
        nlag = args.nlag
    w, _, _ = arx_fit(U, Y, nlag)
    e1 = float(np.sqrt(((np.stack([U[np.arange(nlag, Y.size) - j] for j in range(nlag)], 1) @ w[:nlag] +
                         np.stack([Y[np.arange(nlag, Y.size) - 1 - j] for j in range(nlag)], 1) @ w[nlag:] -
                         Y[nlag:]) ** 2).mean()) / (Y[nlag:].std() + 1e-12))
    print('%s  su %.4g sy %.4g  nlag %d  train one-step rel %.4g'
          % (bench, su, sy, nlag, e1), flush=True)

    T, stride = args.T, args.stride
    starts = np.arange(nlag, Y.size - T + 1, stride)
    up, uh, yh, yy = windows(U, Y, starts, T, nlag)

    # one-step prior residual -> guard
    r = np.arange(nlag, Y.size)
    X1 = np.empty((r.size, 2 * nlag))
    for j in range(nlag):
        X1[:, j] = U[r - j]
        X1[:, nlag + j] = Y[r - 1 - j]
    resid_rms = float(np.sqrt(((Y[r] - X1 @ w) ** 2).mean()))
    guard = args.gm * resid_rms
    w_t = torch.tensor(w, dtype=torch.float32)
    print('  one-step resid_rms %.4g guard %.4g  train windows %d'
          % (resid_rms, guard, up.shape[0]), flush=True)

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
        torch.save(net.state_dict(), os.path.join(OUT, f'exp35_{bench}_s{seed}.pt'))

        res = {}
        for (nm, uu, yy2) in tests:
            Ut, Yt = uu / su, yy2 / sy
            ev = args.evalT
            st = np.arange(nlag, Yt.size - ev + 1, ev)
            a, b, c, d = windows(Ut, Yt, st, ev, nlag)
            with torch.no_grad():
                pb = free_run(w_t, None, a, b, c, ev).numpy()
                po = free_run(w_t, net, a, b, c, ev).numpy()
            tt = d.numpy()
            rb, ro = rel_l2(pb.ravel(), tt.ravel()), rel_l2(po.ravel(), tt.ravel())
            rmse_b = float(np.sqrt(((pb - tt) ** 2).mean()))
            rmse_o = float(np.sqrt(((po - tt) ** 2).mean()))
            # per-segment (amplitude sweep) for the arrow set
            seg = []
            nseg = 4
            per = tt.shape[0] // nseg
            for k in range(nseg):
                sl = slice(k * per, (k + 1) * per)
                if per == 0 or len(st[sl]) == 0:
                    continue          # test record shorter than 4 evaluation windows
                amp = float(np.sqrt((np.stack([Ut[s:s + ev] for s in st[sl]]) ** 2).mean()))
                sb_ = rel_l2(pb[sl].ravel(), tt[sl].ravel())
                so_ = rel_l2(po[sl].ravel(), tt[sl].ravel())
                seg.append(dict(amp=amp, base=sb_, ours=so_, x=sb_ / so_ if so_ > 0 else None))
            res[nm] = dict(base=rb, ours=ro, x=rb / ro,
                           rmse_base=rmse_b, rmse_ours=rmse_o, seg=seg)
        runs.append(dict(seed=seed, test=res))
        print(json.dumps({k: {kk: v[kk] for kk in ('base', 'ours', 'x')} for k, v in res.items()}), flush=True)

    out = dict(bench=bench, nlag=nlag, train_one_step_rel=e1, resid_rms=resid_rms,
               guard=guard, su=su, sy=sy, runs=runs)
    json.dump(out, open(os.path.join(OUT, f'exp35_{bench}.json'), 'w'), indent=1)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='silverbox')
    ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--stride', type=int, default=32)
    ap.add_argument('--evalT', type=int, default=256)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--gm', type=float, default=1.5)
    ap.add_argument('--nlag', type=int, default=0)
    run(ap.parse_args().bench, ap.parse_args())
