"""Full-length free-run (TNKM protocol: 50-sample warm-up, then simulate the
whole test record) so RMSE is comparable with the nonlinearbenchmark.org board.
Re-uses the trained fields from exp35_bench.py.
"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp34_f16 import Field, arx_fit, rel_l2, OUT
from exp35_bench import get

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fullrun(bench, nlag, guard, seeds=3, warm=50, hidden=64, depth=2):
    (u_tr, y_tr), tests = get(bench)
    su, sy = float(u_tr.std()), float(y_tr.std())
    U, Y = u_tr / su, y_tr / sy
    w, _, _ = arx_fit(U, Y, nlag)
    w_t = torch.tensor(w, dtype=torch.float32)
    out = {}
    for (nm, uu, yy2) in tests:
        Ut, Yt = uu / su, yy2 / sy
        T = Yt.size - warm
        uh = torch.tensor(np.stack([Ut[warm - j - 1: warm - j - 1 + 1] for j in range(nlag)], 1), dtype=torch.float32)
        yh = torch.tensor(np.stack([Yt[warm - j - 1: warm - j - 1 + 1] for j in range(nlag)], 1), dtype=torch.float32)
        up = torch.tensor(Ut[warm: warm + T], dtype=torch.float32).reshape(1, T)
        tt = Yt[warm: warm + T].reshape(1, T)
        uu2, hh2 = uh.repeat(1, 1), yh.repeat(1, 1)
        pred_b = _sim(w_t, None, up, uu2, hh2, T, nlag, guard, hidden, depth)
        rows = []
        for s in range(seeds):
            net = Field(2 * nlag, hidden, depth, guard)
            net.load_state_dict(torch.load(os.path.join(OUT, f'exp35_{bench}_s{s}.pt')))
            net.eval()
            rows.append(_sim(w_t, net, up, uu2, hh2, T, nlag, guard, hidden, depth)[0])
        ours = np.stack(rows)
        rb = float(np.sqrt(((pred_b[0] - tt[0]) ** 2).mean()))
        ro = float(np.median([np.sqrt(((o - tt[0]) ** 2).mean()) for o in ours]))
        xb = float(np.median([rel_l2(pred_b[0], tt[0]) / rel_l2(o, tt[0]) for o in ours]))
        out[nm] = dict(rmse_base=rb, rmse_ours=ro, x_rmse=rb / ro,
                       rel_base=rel_l2(pred_b[0], tt[0]),
                       rel_ours=float(np.median([rel_l2(o, tt[0]) for o in ours])), x=xb)
    return out


def _sim(w_t, net, up, uh, yh, T, nlag, guard, hidden, depth):
    from exp34_f16 import free_run
    if net is None:
        U = up.numpy()[0]; hist_u = uh.numpy()[0].copy(); hist_y = yh.numpy()[0].copy()
        y = np.empty(T)
        wv = w_t.numpy()
        for t in range(T):
            x = np.concatenate([np.concatenate([[U[t]], hist_u[:-1]]), hist_y])
            y[t] = float(x @ wv)
            hist_u = np.concatenate([[U[t]], hist_u])[:nlag]
            hist_y = np.concatenate([[y[t]], hist_y])[:nlag]
        return y.reshape(1, T)
    with torch.no_grad():
        return free_run(w_t, net, up, uh, yh, T).numpy()


if __name__ == '__main__':
    for bench, nlag, guard in [('silverbox', 12, 0.0108), ('tanks', 16, 0.03126)]:
        r = fullrun(bench, nlag, guard)
        print('====', bench)
        for k, v in r.items():
            print('  %-20s RMSE base %.4f ours %.4f (x%.2f) | rel base %.4f ours %.4f (x%.2f)'
                  % (k, v['rmse_base'], v['rmse_ours'], v['x_rmse'],
                     v['rel_base'], v['rel_ours'], v['x']))
        json.dump(r, open(os.path.join(R, 'results', f'exp35_{bench}_fullrun.json'), 'w'), indent=1)
