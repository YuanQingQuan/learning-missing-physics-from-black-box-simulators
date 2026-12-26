import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ['Microsoft YaHei', 'SimHei']:
    try:
        font_manager.findfont(f, fallback_to_default=False); plt.rcParams['font.sans-serif'] = [f]; break
    except Exception: pass
plt.rcParams['axes.unicode_minus'] = False

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, 'exps'))
from exp37_pa import load_split, mp_basis, field_feats, nmse_db

xte, yte = load_split('test')
xtr, ytr = load_split('train')
K = 3
A = mp_basis(xtr, K, 0); c0, *_ = np.linalg.lstsq(A, ytr, rcond=None)
prior_te = mp_basis(xte, K, 0) @ c0
A32 = mp_basis(xtr, K, 32); c32, *_ = np.linalg.lstsq(A32, ytr, rcond=None)
mp32_te = mp_basis(xte, K, 32) @ c32

d = json.load(open(R + r'\results\exp37_pa.json'))
field_nmse = float(np.median(list(d['field_nmse_db'].values())))

import torch, torch.nn as nn
F = field_feats(xtr, 32); Fte = field_feats(xte, 32)
Fm, Fs = F.mean(0), F.std(0) + 1e-12
Fte_n = (Fte - Fm) / Fs
sy = np.sqrt((np.abs(ytr) ** 2).mean())
net = nn.Sequential(nn.Linear(F.shape[1], 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                    nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 2))
net.load_state_dict(torch.load(os.path.join(R, 'results', 'exp37_pa_s0.pt')))
net.eval()
with torch.no_grad():
    cor = net(torch.tensor(Fte_n, dtype=torch.float32)).numpy()
field_te = prior_te / sy + (cor[:, 0] + 1j * cor[:, 1])
field_te = field_te * sy

fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.6))

# (a) NMSE bars
names = ['memoryless\nprior', '+ correction\nfield', 'memory poly\nL=2', 'memory poly\nL=8', 'memory poly\nL=32']
vals = [d['prior_nmse_db'], field_nmse, -28.33, -31.23, -35.03]
cols = ['#BBBBBB', '#2E6FA7', '#9CC2E0', '#9CC2E0', '#6E8FA8']
ax[0].bar(range(5), vals, color=cols, width=0.6)
for i, v in enumerate(vals):
    ax[0].text(i, v + 0.9, '%.1f' % v, ha='center', fontsize=9.5)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(names, fontsize=8, rotation=18, ha='right')
ax[0].set_ylabel('test NMSE (dB)   [lower is better]')
ax[0].set_title('(a) DPA_200MHz: recovering PA memory', fontsize=10)
ax[0].set_ylim(-38, -16)

# (b) AM/AM scatter, measured vs memoryless vs +field
idx = np.arange(0, xte.size, 3)
ax[1].scatter(np.abs(xte[idx]), np.abs(yte[idx]), s=2, color='#999999', alpha=0.5, label='measured')
ax[1].scatter(np.abs(xte[idx]), np.abs(prior_te[idx]), s=2, color='#CC3333', alpha=0.5, label='memoryless prior')
ax[1].scatter(np.abs(xte[idx]), np.abs(field_te[idx]), s=2, color='#2E6FA7', alpha=0.5, label='+ field')
ax[1].set_xlabel('|x|  (input amplitude)'); ax[1].set_ylabel('|y|  (output amplitude)')
ax[1].set_title('(b) AM/AM: prior is a single curve,\nmeasurement spreads (that spread is memory)', fontsize=9)
ax[1].legend(fontsize=7.5, markerscale=4, loc='upper left')

# (c) output PSD
def psd(z, n=2048):
    nfr = z.size // n
    P = np.mean([np.abs(np.fft.fftshift(np.fft.fft(z[i*n:(i+1)*n])))**2 for i in range(nfr)], 0)
    return 10*np.log10(P / P.max() + 1e-20)
fr = np.linspace(-0.5, 0.5, 2048) * 800
ax[2].plot(fr, psd(yte), color='#333333', lw=1.0, label='measured')
ax[2].plot(fr, psd(prior_te), color='#CC3333', lw=0.9, label='memoryless prior')
ax[2].plot(fr, psd(field_te), color='#2E6FA7', lw=0.9, label='+ field')
ax[2].set_xlabel('frequency offset (MHz)'); ax[2].set_ylabel('PSD (dB, normalized)')
ax[2].set_ylim(-75, 3); ax[2].legend(fontsize=7.5, loc='lower left')
ax[2].set_title('(c) output spectrum / spectral regrowth', fontsize=10)

for a in ax:
    a.grid(alpha=0.25, lw=0.6)
fig.tight_layout()
fig.savefig(R + r'\figs\exp37_pa.png', dpi=170)
print('ok')
