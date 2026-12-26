"""VCSEL 28-74 GBaud measured waveform: laser/driver dynamic model + correction field.

Data: Zenodo 22754898 DS3, Tektronix/Keysight DCA-X .wfmx (base64 f8, I/Q pair),
PRBS-15 pattern (32768 bits) at 17 samples/bit, B2B and 0.5-27 km SMF.
Task: predict the measured optical waveform from the recovered NRZ symbol stream.
Prior: ideal RRC-shaped NRZ drive -> linearised VCSEL rate equations (2nd-order
resonant low-pass, f_r / gamma / gain fitted on train only).
Correction: field over drive history + prior output predicts the residual.
"""
import argparse, base64, json, os, re
import os
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'vcsel', 'x')
OUT = os.path.join(ROOT, 'results')
SPS = 4          # samples per symbol used in the model
SEG = 256        # symbols per segment


def read_wfmx(path):
    raw = open(path, 'rb').read()
    m = re.search(rb'<Data Lengths="(\d+),\s*(\d+)">', raw)
    n, k = int(m.group(1)), int(m.group(2))
    end = raw.find(b'</Data>', m.end())
    blob = re.sub(rb'\s', b'', raw[m.end():end])
    arr = np.frombuffer(base64.b64decode(blob), dtype='<f8').reshape(n, k)
    head = raw[:m.start()].decode('ascii', 'ignore')
    meta = {}
    for tag in ['XInc', 'BitRate', 'SamplesPerBit', 'PatternLength']:
        mm = re.search(r'<%s>([^<]*)</%s>' % (tag, tag), head)
        meta[tag] = float(mm.group(1)) if mm else None
    return arr, meta


def load_sig(path, sps=SPS):
    a, meta = read_wfmx(path)
    # DCA stores even/odd samples in the two columns; the tail half of the
    # record is zero-filled (unacquired), so keep the first valid half only.
    n = a.shape[0] // 2
    if np.all(np.abs(a[n:, 0]) < 1e-6):
        half = n
    else:
        half = a.shape[0]
    c0, c1 = a[:half, 0], a[:half, 1]
    y = np.empty(2 * half)
    y[0::2] = c0
    y[1::2] = c1
    bad = ~np.isfinite(y)
    if bad.any():
        idx = np.arange(y.size)
        y[bad] = np.interp(idx[bad], idx[~bad], y[~bad])
    nbit = int(round(meta['PatternLength']))
    # resample to exactly `sps` samples per symbol on the symbol-normalised grid
    t_src = np.arange(y.size) / (y.size / nbit)          # in symbols
    t_dst = np.arange(nbit * sps) / sps
    yr = np.interp(t_dst, t_src, y)
    yr = (yr - yr.mean()) / yr.std()
    # slicing: pick the sampling phase with the largest eye opening
    best_phi, best_op = sps // 2, -1
    for phi in range(sps):
        cc = yr[phi::sps][:nbit]
        op = np.percentile(cc, 90) - np.percentile(cc, 10)
        if op > best_op:
            best_op, best_phi = op, phi
    cen = yr[best_phi::sps][:nbit]
    thr = 0.5 * (cen.max() + cen.min())
    sym = (cen > thr).astype(np.float64)
    sym = 2 * sym - 1
    return yr, sym, meta


def rrc(beta, sps, span=8):
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(abs(4 * beta * ti) - 1) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) +
                                        (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                   (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt((h ** 2).sum())


def drive(sym, beta=0.3, sps=SPS):
    up = np.zeros(sym.size * sps)
    up[::sps] = sym
    h = rrc(beta, sps)
    return np.convolve(up, h, mode='same')


def laser_iir(u, fr_ghz, g_ghz, baud, sps=SPS):
    """2nd-order resonant response of a linearised laser (relaxation f_r, damping gamma)."""
    from scipy.signal import bilinear, lfilter
    w = 2 * np.pi * fr_ghz * 1e9
    g = 2 * np.pi * g_ghz * 1e9
    fs = baud * sps
    # continuous H(s) = w^2 / (s^2 + g s + w^2) -> discrete via bilinear
    b, a = bilinear([w ** 2], [1.0, g, w ** 2], fs)
    return lfilter(b, a, u)


def fit_prior(u, y, baud, grid_fr=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
              grid_g=(3, 5, 8, 12, 18, 25, 35, 50)):
    best = (1e9, None)
    for fr in grid_fr:
        for g in grid_g:
            if g < fr * 0.5:
                continue
            p = laser_iir(u, fr, g, baud)
            A = np.stack([p, np.ones_like(p)], 1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = y - A @ coef
            e = (r ** 2).sum() / (y ** 2).sum()
            if e < best[0]:
                best = (e, (fr, g, coef))
    return best


class Field(nn.Module):
    def __init__(self, n_in, hidden=64, depth=2):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def features(u, y0, sym, sps=SPS, taps=6):
    """per-sample features: drive history, prior output history, current symbol, position in symbol."""
    n = y0.size
    F = [u]
    for k in range(1, taps + 1):
        F.append(np.r_[np.zeros(k), u[:-k]])
    F.append(y0)
    F.append(np.r_[0.0, np.diff(y0)])
    sym_up = np.repeat(sym, sps)[:n]
    F.append(sym_up)
    F.append(np.tile(np.arange(sps) / sps, n // sps + 1)[:n])
    return np.stack(F, 1).astype(np.float32)


def run(args):
    torch.set_num_threads(4)
    rows = []
    for baud_tag, fname in args.files:
        path = os.path.join(DATA, 'Back-to-back', fname)
        y, sym, meta = load_sig(path)
        baud = meta['BitRate']
        u = drive(sym)
        nseg = sym.size // SEG
        ntr = int(round(nseg * 0.7))
        nva = int(round(nseg * 0.15))
        seg_id = np.repeat(np.arange(nseg), SEG * SPS)
        tr = seg_id < ntr
        va = (seg_id >= ntr) & (seg_id < ntr + nva)
        te = seg_id >= ntr + nva

        # prior fitted on train only
        e, par = fit_prior(u[tr], y[tr], baud)
        fr, g, coef = par
        p = laser_iir(u, fr, g, baud)
        y0 = coef[0] * p + coef[1]
        rmse_base = np.sqrt(((y[te] - y0[te]) ** 2).sum() / (y[te] ** 2).sum())

        X = features(u, y0, sym)
        r = (y - y0).astype(np.float32)
        Xt = torch.tensor(X[tr]); rt = torch.tensor(r[tr])
        Xv = torch.tensor(X[va]); rv = torch.tensor(r[va])
        Xe = torch.tensor(X[te]); re = torch.tensor(r[te])

        res = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            net = Field(X.shape[1], args.hidden, args.depth)
            opt = torch.optim.Adam(net.parameters(), lr=args.lr)
            lossf = nn.MSELoss()
            for ep in range(args.epochs):
                perm = torch.randperm(Xt.shape[0])
                for i in range(0, Xt.shape[0], args.bs):
                    idx = perm[i:i + args.bs]
                    opt.zero_grad()
                    loss = lossf(net(Xt[idx]), rt[idx])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                pred = y0[te] + net(Xe).numpy()
                rm = np.sqrt(((y[te] - pred) ** 2).sum() / (y[te] ** 2).sum())
                pv = y0[va] + net(Xv).numpy()
                rmv = np.sqrt(((y[va] - pv) ** 2).sum() / (y[va] ** 2).sum())
                prm = np.sqrt(((y[tr] - (y0[tr] + net(Xt).numpy())) ** 2).sum() / (y[tr] ** 2).sum())
            res.append(dict(seed=seed, test=float(rm), val=float(rmv), train=float(prm)))
            torch.save(net.state_dict(), os.path.join(OUT, f'exp33_vcsel_{baud_tag}_s{seed}.pt'))
        row = dict(file=fname, baud=baud, fr=fr, gamma=g, gain=float(coef[0]), bias=float(coef[1]),
                   prior_fit_rel=float(np.sqrt(e)), base=float(rmse_base), runs=res,
                   median=float(np.median([x['test'] for x in res])),
                   gain_x=float(rmse_base / np.median([x['test'] for x in res])))
        rows.append(row)
        print(json.dumps(row, indent=1), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, 'exp33_vcsel.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='+', default=[
        ('28G', 'CH4_28Gbaud_AWG_1V_RRC0.3alpha.wfmx'),
        ('56G', 'CH4_56Gbaud_AWG_1V_RRC0.3alpha.wfmx'),
        ('64G', 'CH4_64Gbaud_AWG_1V_RRC0.3alpha.wfmx'),
    ])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--bs', type=int, default=4096)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--lr', type=float, default=3e-3)
    run(ap.parse_args())
