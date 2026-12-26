import json, os, sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp34_f16 import (load, pick_nlag, arx_fit, Field, free_run, windows,
                       rel_l2, DATA, OUT)

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ms = json.load(open(os.path.join(R, 'results', 'exp34_f16_multisine.json')))
sw = json.load(open(os.path.join(R, 'results', 'exp34_f16_sinesw.json')))

lv = ['L2 (24.6 N)', 'L4 (61.4 N)', 'L6 (85.7 N)', 'L7 (97.8 N)']
keys_ms = ['F16Data_FullMSine_Level2_Validation.csv', 'F16Data_FullMSine_Level4_Validation.csv',
           'F16Data_FullMSine_Level6_Validation.csv', 'F16Data_FullMSine_Level7.csv']
keys_sw = ['F16Data_SineSw_Level2_Validation.csv', 'F16Data_SineSw_Level4_Validation.csv',
           'F16Data_SineSw_Level6_Validation.csv', 'F16Data_SineSw_Level7.csv']


def med(js, keys, field):
    out = []
    for k in keys:
        v = [r['test'][k][field] for r in js['runs']]
        out.append(float(np.median(v)))
    return out


gm_ms = [med(ms, keys_ms, 'x')[i] for i in range(4)]
gm_sw = [med(sw, keys_sw, 'x')[i] for i in range(4)]
base_ms = med(ms, keys_ms, 'base')
ours_ms = med(ms, keys_ms, 'ours')

fig = plt.figure(figsize=(11, 4.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.35], wspace=0.32)

# ---- (a) gain vs amplitude ----
ax = fig.add_subplot(gs[0, 0])
x = np.arange(4)
w = 0.38
b1 = ax.bar(x - w / 2, gm_ms, w, color='#2b6cb0', label='multisine (train exc.)')
b2 = ax.bar(x + w / 2, gm_sw, w, color='#c05621', label='sine-sweep (OOD exc.)')
ax.axhline(1.0, color='k', lw=1, ls='--')
ax.set_xticks(x); ax.set_xticklabels(lv, rotation=18, ha='right')
ax.set_ylabel('improvement over prior  (x)')
ax.set_title('(a) gain vs excitation level', fontsize=11)
for bs in (b1, b2):
    for r in bs:
        ax.annotate(f'{r.get_height():.2f}', (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha='center', va='bottom', fontsize=8)
ax.set_ylim(0, 8.2)
ax.legend(fontsize=8, loc='upper left')

# ---- (b) absolute rel-L2 ----
ax = fig.add_subplot(gs[0, 1])
b1 = ax.bar(x - w / 2, base_ms, w, color='#a0aec0', label='linear prior (L1 fit)')
b2 = ax.bar(x + w / 2, ours_ms, w, color='#2f855a', label='+ correction field')
ax.axhline(1.0, color='k', lw=1, ls='--')
ax.set_xticks(x); ax.set_xticklabels(lv, rotation=18, ha='right')
ax.set_ylabel('free-run rel-L2 (0.125 s)')
ax.set_title('(b) absolute simulation error', fontsize=11)
for bs in (b1, b2):
    for r in bs:
        ax.annotate(f'{r.get_height():.2f}', (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha='center', va='bottom', fontsize=8)
ax.legend(fontsize=8)

# ---- (c) level-7 waveform ----
ax = fig.add_subplot(gs[0, 2])
su, sy = ms['su'], ms['sy']
nlag = ms['nlag']
u1, y1 = load('F16Data_FullMSine_Level1.csv', 'Acceleration3')
w_arx, _, _ = arx_fit(u1 / su, y1 / sy, nlag)
w_t = torch.tensor(w_arx, dtype=torch.float32)
net = Field(2 * nlag, 64, 2, ms['guard'])
net.load_state_dict(torch.load(os.path.join(OUT, 'exp34_f16_s0.pt'), weights_only=True))
U, Y = load('F16Data_FullMSine_Level7.csv', 'Acceleration3')
U, Y = U / su, Y / sy
s = nlag + 4096
a, b, c, d = windows(U, Y, [s], 512, nlag)
with torch.no_grad():
    pb = free_run(w_t, None, a, b, c, 512)[0].numpy()
    po = free_run(w_t, net, a, b, c, 512)[0].numpy()
tt = d[0].numpy()
t = np.arange(512) / 400.0
ax.plot(t, tt * sy, color='k', lw=1.1, label='measured')
ax.plot(t, pb * sy, color='#a0aec0', lw=1.0, label='linear prior')
ax.plot(t, po * sy, color='#2f855a', lw=1.0, label='+ correction field')
ax.set_xlabel('time (s)'); ax.set_ylabel('accel. (g)')
ax.set_title('(c) Level 7 free-run, 1.28 s', fontsize=11)
ax.legend(fontsize=8)
ax.set_xlim(0, 512 / 400.0)

fig.suptitle('F-16 ground vibration test — clearance/friction at the wing-to-payload interface', fontsize=11.5, y=1.02)
fig.savefig(os.path.join(R, 'figs', 'exp34_f16.png'), dpi=170, bbox_inches='tight')
print('saved')
print('gain multisine', gm_ms)
print('gain sinesw   ', gm_sw)
print('base', base_ms)
print('ours', ours_ms)
