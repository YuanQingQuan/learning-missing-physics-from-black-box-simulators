"""exp37: RF power amplifier memory effects (real measured DPA, OpenDPD DPA_200MHz).

Story test: the community's 'memoryless' AM/AM polynomial is a model that is
*structurally missing* the PA's memory (electrical matching network + thermal/
trapping).  We ask whether the same bounded correction field recovers that
missing mechanism, and where it lands against a Generalized Memory Polynomial
(GMP) -- the standard tool built specifically for this mechanism.

Because a PA is a *feedforward* system with memory (not a rolled-out dynamical
simulation), we evaluate open-loop: given the true input sequence x[n], predict
y[n].  This is the standard PA protocol and is directly comparable with the
literature NMSE numbers.  It is NOT the same thing as free-run simulation, and
that distinction is reported honestly.
"""
import copy
import os, sys, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp34_f16 import Field, OUT

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, 'data', 'pa')


def load_split(name):
    xi = np.loadtxt(os.path.join(D, f'{name}_input.csv'), delimiter=',', skiprows=1)
    yo = np.loadtxt(os.path.join(D, f'{name}_output.csv'), delimiter=',', skiprows=1)
    x = xi[:, 0] + 1j * xi[:, 1]
    y = yo[:, 0] + 1j * yo[:, 1]
    return x, y


def nmse_db(y, yh):
    return 10 * np.log10(np.sum(np.abs(y - yh) ** 2) / (np.sum(np.abs(y) ** 2) + 1e-30))


def memless_poly(x, K):
    """y ~ sum_{k=0..K} a_{2k+1} x |x|^{2k}   (complex LS)"""
    cols = [x * np.abs(x) ** (2 * k) for k in range(K + 1)]
    A = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(A, y_fit_target, rcond=None)
    return A @ coef


def mp_basis(x, K, L):
    """memory polynomial: sum_{k=0..K} sum_{l=0..L} a_{kl} x[n-l] |x[n-l]|^{2k}"""
    n = x.size
    cols = []
    for l in range(L + 1):
        xs = np.concatenate([np.zeros(l, dtype=complex), x[:n - l]]) if l else x
        for k in range(K + 1):
            cols.append(xs * np.abs(xs) ** (2 * k))
    return np.stack(cols, 1)


def field_feats(x, L):
    """feedforward memory features: Re/Im of x[n-l] and |x[n-l]| for l=0..L"""
    n = x.size
    feats = []
    for l in range(L + 1):
        xs = np.concatenate([np.zeros(l, dtype=complex), x[:n - l]]) if l else x
        feats.append(xs.real); feats.append(xs.imag); feats.append(np.abs(xs))
    return np.stack(feats, 1)


if __name__ == '__main__':
    xtr, ytr = load_split('train')
    xva, yva = load_split('val')
    xte, yte = load_split('test')
    print('train %d val %d test %d' % (xtr.size, xva.size, xte.size))
    print('|x| rms %.4g  |y| rms %.4g' % (np.sqrt((np.abs(xtr) ** 2).mean()),
                                          np.sqrt((np.abs(ytr) ** 2).mean())))

    K, L = 3, int(os.environ.get('PA_L', '32'))
    # ---- prior: memoryless odd-order polynomial (the community no-memory baseline)
    A = mp_basis(xtr, K, 0)
    coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    pred_tr = A @ coef
    Ate = mp_basis(xte, K, 0)
    prior_te = Ate @ coef
    print('\n[prior] memoryless poly K=%d : train NMSE %.2f dB | test NMSE %.2f dB'
          % (K, nmse_db(ytr, pred_tr), nmse_db(yte, prior_te)))

    # ---- reference: memory polynomial with lags (linear-in-params, what GMP does)
    # Depth is chosen on the VALIDATION split, never on test.  The old loop
    # printed test NMSE for every depth and the paper then quoted depth 32 --
    # that is test-set model selection for the baseline.
    mp_rows = {}
    for Lr in (2, 4, 8, 16, 32, 64):
        Ar = mp_basis(xtr, K, Lr)
        cr, *_ = np.linalg.lstsq(Ar, ytr, rcond=None)
        val = float(nmse_db(yva, mp_basis(xva, K, Lr) @ cr))
        test = float(nmse_db(yte, mp_basis(xte, K, Lr) @ cr))
        mp_rows[Lr] = dict(val_nmse_db=val, test_nmse_db=test)
        print('  MP  K=%d L=%2d : val NMSE %.2f dB | test NMSE %.2f dB'
              % (K, Lr, val, test))
    best_L = min(mp_rows, key=lambda k: mp_rows[k]['val_nmse_db'])
    Ar = mp_basis(xtr, K, best_L)
    cr, *_ = np.linalg.lstsq(Ar, ytr, rcond=None)
    mp_test = float(nmse_db(yte, mp_basis(xte, K, best_L) @ cr))
    print('  -> MP depth selected on validation: L=%d (test %.2f dB)'
          % (best_L, mp_test))

    # ---- correction field on top of the memoryless prior
    sy = np.sqrt((np.abs(ytr) ** 2).mean())
    ytr_n = ytr / sy; yte_n = yte / sy
    F = field_feats(xtr, L); Fte = field_feats(xte, L); Fva = field_feats(xva, L)
    Fm, Fs = F.mean(0), F.std(0) + 1e-12
    Fn = (F - Fm) / Fs; Fte_n = (Fte - Fm) / Fs; Fva_n = (Fva - Fm) / Fs
    # target for the field = the residual the memoryless prior cannot explain
    res_tr = (ytr - pred_tr) / sy
    tgt = np.stack([res_tr.real, res_tr.imag], 1)

    pred_va = mp_basis(xva, K, 0) @ coef
    va_prior_n = pred_va / sy

    X = torch.tensor(Fn, dtype=torch.float32)
    Yt = torch.tensor(tgt, dtype=torch.float32)
    Xv = torch.tensor(Fte_n, dtype=torch.float32)
    Xval = torch.tensor(Fva_n, dtype=torch.float32)

    res, val_res = {}, {}
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Fn.shape[1], 128), nn.Tanh(),
                            nn.Linear(128, 128), nn.Tanh(),
                            nn.Linear(128, 128), nn.Tanh(),
                            nn.Linear(128, 2))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        lossf = nn.MSELoss()
        N = X.shape[0]
        best_val, best_state = float('inf'), None
        for ep in range(int(os.environ.get('PA_EPOCHS', '12'))):
            perm = torch.randperm(N)
            for i in range(0, N, 256):
                b = perm[i:i + 256]
                loss = lossf(net(X[b]), Yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
            # validation NMSE on the full predicted voltage (same metric as test)
            with torch.no_grad():
                cva = net(Xval).numpy()
                yhat_va = va_prior_n + (cva[:, 0] + 1j * cva[:, 1])
                v = float(nmse_db(yva, yhat_va * sy))
            if v < best_val:
                best_val = v
                best_state = copy.deepcopy(net.state_dict())
        if best_state is not None:
            net.load_state_dict(best_state)
        with torch.no_grad():
            cor = net(Xv).numpy()
        yhat = prior_te / sy + (cor[:, 0] + 1j * cor[:, 1])
        res[seed] = float(nmse_db(yte, yhat * sy))
        val_res[seed] = float(best_val)
        torch.save(net.state_dict(), os.path.join(OUT, f'exp37_pa_s{seed}.pt'))
        print('  field seed %d : val NMSE %.2f dB | test NMSE %.2f dB'
              % (seed, val_res[seed], res[seed]))

    out = dict(prior_nmse_db=float(nmse_db(yte, prior_te)),
               field_nmse_db=res, field_val_nmse_db=val_res,
               mp_rows=mp_rows, mp_selected_depth=int(best_L),
               mp_selected_test_nmse_db=float(mp_test),
               n_samples=dict(train=int(xtr.size), val=int(xva.size), test=int(xte.size)),
               K=K, L=L,
               note=("MP depth and the field checkpoint are selected on the "
                     "validation split; test is scored once."))
    json.dump(out, open(os.path.join(OUT, 'exp37_pa.json'), 'w'), indent=1)
