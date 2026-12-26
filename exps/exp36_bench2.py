"""exp36: two more real nonlinearbenchmark.org standards, same pipeline as exp34/35.
  CED  (Coupled Electric Drives) - two motors + flexible shaft; missing: friction +
         coupling flexibility. Train/test split by LOW and HIGH input amplitude.
  EMPS (Electro-Mechanical Positioning System) - ball-screw axis; missing: Stribeck/
         Coulomb/viscous friction. Test 'DATA_EMPS_PULSES' is amplitude extrapolation.
"""
import argparse, json, os, sys
import os
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp34_f16 import Field, free_run, windows, arx_fit, pick_nlag, rel_l2, OUT

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get(bench, dy=False):
    import nonlinear_benchmarks as nb
    def D(d):
        u, y = np.asarray(d.u), np.asarray(d.y)
        if dy:
            u, y = u[1:], np.diff(y)
        return (u, y)
    if bench == 'ced':
        tr, te = nb.CED(train_test_split=True)
        a0, a1 = D(tr[0]), D(tr[1]); b0, b1 = D(te[0]), D(te[1])
        return a0, [('ced-train-high', *a1), ('ced-test-low', *b0), ('ced-test-high', *b1)]
    elif bench == 'emps':
        tr, te = nb.EMPS(train_test_split=True)
        a0, b0 = D(tr), D(te)
        return a0, [('emps-pulses', *b0)]
    elif bench == 'parwh':
        tr, te = nb.ParWH(train_test_split=True)
        est, val = list(tr), list(te)
        # linear-regime prior: amplitude level 0 only;  field sees levels 0 and 2
        idx0 = [i for i, d in enumerate(est) if d.name.endswith('amp-0') and int(d.name.split('phase-')[1].split('-')[0]) < 5]
        idx2 = [i for i, d in enumerate(est) if d.name.endswith('amp-2') and int(d.name.split('phase-')[1].split('-')[0]) < 5]
        u0 = np.concatenate([np.asarray(est[i].u) for i in idx0])
        y0 = np.concatenate([np.asarray(est[i].y) for i in idx0])
        u2 = np.concatenate([np.asarray(est[i].u) for i in idx2])
        y2 = np.concatenate([np.asarray(est[i].y) for i in idx2])
        u_tr = np.concatenate([u0, u2]); y_tr = np.concatenate([y0, y2])
        tests = [(d.name.replace('Val-', 'val-'), np.asarray(d.u), np.asarray(d.y)) for d in val]
        if dy:
            u_tr, y_tr = u_tr[1:], np.diff(y_tr)
            tests = [(n, u[1:], np.diff(y)) for (n, u, y) in tests]
        return (u_tr, y_tr), tests
    raise ValueError(bench)


def run(bench, args, dy=False):
    (u_tr, y_tr), tests = get(bench, dy)
    su, sy = float(u_tr.std()), float(y_tr.std())
    U, Y = u_tr / su, y_tr / sy
    nlag, _ = pick_nlag(U, Y)
    if args.nlag > 0:
        nlag = args.nlag
    w, _, _ = arx_fit(U, Y, nlag)
    r = np.arange(nlag, Y.size)
    X1 = np.empty((r.size, 2 * nlag))
    for j in range(nlag):
        X1[:, j] = U[r - j]
        X1[:, nlag + j] = Y[r - 1 - j]
    e1 = float(np.sqrt(((Y[r] - X1 @ w) ** 2).mean()) / (Y[r].std() + 1e-12))
    print('%s  su %.4g sy %.4g  nlag %d  train one-step rel %.4g' % (bench, su, sy, nlag, e1), flush=True)

    T, stride = args.T, args.stride
    starts = np.arange(nlag, Y.size - T + 1, stride)
    up, uh, yh, yy = windows(U, Y, starts, T, nlag)

    r = np.arange(nlag, Y.size)
    X1 = np.empty((r.size, 2 * nlag))
    for j in range(nlag):
        X1[:, j] = U[r - j]
        X1[:, nlag + j] = Y[r - 1 - j]
    resid_rms = float(np.sqrt(((Y[r] - X1 @ w) ** 2).mean()))
    guard = args.gm * resid_rms
    w_t = torch.tensor(w, dtype=torch.float32)
    print('  resid_rms %.4g guard %.4g  train windows %d' % (resid_rms, guard, up.shape[0]), flush=True)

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
        torch.save(net.state_dict(), os.path.join(OUT, f'exp36_{bench}{"_dy" if dy else ""}_s{seed}.pt'))

        res = {}
        for (nm, uu, yy2) in tests:
            Ut, Yt = uu / su, yy2 / sy
            ev = min(args.evalT, Yt.size - nlag - 1)
            st = np.arange(nlag, Yt.size - ev + 1, max(1, ev // 2))
            a, b, c, d = windows(Ut, Yt, st, ev, nlag)
            with torch.no_grad():
                pb = free_run(w_t, None, a, b, c, ev).numpy()
                po = free_run(w_t, net, a, b, c, ev).numpy()
            tt = d.numpy()
            rb, ro = rel_l2(pb.ravel(), tt.ravel()), rel_l2(po.ravel(), tt.ravel())
            rmse_b = float(np.sqrt(((pb - tt) ** 2).mean()))
            rmse_o = float(np.sqrt(((po - tt) ** 2).mean()))
            seg = []
            nseg = min(4, tt.shape[0])
            per = tt.shape[0] // nseg
            for k in range(nseg):
                sl = slice(k * per, (k + 1) * per)
                amp = float(np.sqrt((np.stack([Ut[s:s + ev] for s in st[sl]]) ** 2).mean()))
                sb_ = rel_l2(pb[sl].ravel(), tt[sl].ravel())
                so_ = rel_l2(po[sl].ravel(), tt[sl].ravel())
                seg.append(dict(amp=amp, base=sb_, ours=so_, x=sb_ / so_ if so_ > 0 else None))
            res[nm] = dict(base=rb, ours=ro, x=rb / ro, rmse_base=rmse_b, rmse_ours=rmse_o, seg=seg)
        runs.append(dict(seed=seed, test=res))
        print(json.dumps({k: dict(base=v['base'], ours=v['ours'], x=v['x'], rmse_base=v['rmse_base'], rmse_ours=v['rmse_ours']) for k, v in res.items()}), flush=True)

    out = dict(bench=bench, dy=dy, nlag=nlag, train_one_step_rel=e1, resid_rms=resid_rms,
               guard=guard, su=su, sy=sy, runs=runs)
    json.dump(out, open(os.path.join(OUT, f'exp36_{bench}{"_dy" if dy else ""}.json'), 'w'), indent=1)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='ced')
    ap.add_argument('--T', type=int, default=32)
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--evalT', type=int, default=64)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--gm', type=float, default=1.5)
    ap.add_argument('--nlag', type=int, default=0)
    ap.add_argument('--dy', action='store_true')
    a = ap.parse_args()
    run(a.bench, a, dy=a.dy)
