import json, numpy as np
import os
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
ced = json.load(open(R + r'\results\exp36_ced.json'))
emps = json.load(open(R + r'\results\exp36_emps.json'))

import statistics as st
def med(d, k, f):
    return st.median([r['test'][k][f] for r in d['runs']])

fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.5))

# (a) CED gain vs amplitude label
labels = ['test low\n(amp 0.46)', 'train high\n(amp 1.0-1.6)', 'test high\n(amp 0.65)']
keys = ['ced-test-low', 'ced-train-high', 'ced-test-high']
g = [med(ced, k, 'x') for k in keys]
cols = ['#4C86C6', '#4C86C6', '#2E6FA7']
ax[0].bar(range(3), g, color=cols, width=0.55)
for i, v in enumerate(g):
    ax[0].text(i, v + 0.08, '%.2f' % v, ha='center', fontsize=10)
ax[0].axhline(1.0, color='#CC3333', lw=1.2, ls='--')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(labels, fontsize=8.5)
ax[0].set_ylabel('gain  rel-L2(prior)/rel-L2(ours)')
ax[0].set_title('(a) CED: gain grows with amplitude', fontsize=10)
ax[0].set_ylim(0, 5.6)

# (b) CED absolute rel-L2
b = [ced['runs'][0]['test'][k]['base'] for k in keys]
o = [med(ced, k, 'ours') for k in keys]
x = np.arange(3); w = 0.36
ax[1].bar(x - w / 2, b, w, label='linear ARX prior', color='#BBBBBB')
ax[1].bar(x + w / 2, o, w, label='prior + correction field', color='#2E6FA7')
for i in range(3):
    ax[1].text(i - w / 2, b[i] + 0.03, '%.2f' % b[i], ha='center', fontsize=8.5)
    ax[1].text(i + w / 2, o[i] + 0.03, '%.2f' % o[i], ha='center', fontsize=8.5)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=8.5)
ax[1].set_ylabel('rel-L2 (free-run)')
ax[1].set_title('(b) CED: absolute error', fontsize=10)
ax[1].legend(fontsize=8, loc='upper left')
ax[1].set_ylim(0, 1.35)

# (c) EMPS: the negative
bk = emps['runs'][0]['test']['emps-pulses']['base']
ok = med(emps, 'emps-pulses', 'ours')
ax[2].bar([0, 1], [bk, ok], color=['#BBBBBB', '#CC3333'], width=0.5)
for i, v in enumerate([bk, ok]):
    ax[2].text(i, v + 0.004, '%.3f' % v, ha='center', fontsize=10)
ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(['linear ARX prior', '+ correction field'], fontsize=8.5)
ax[2].set_ylabel('rel-L2 (free-run)')
ax[2].set_title('(c) EMPS: no headroom -> harmful (0.80x)', fontsize=10)
ax[2].set_ylim(0, 0.14)

for a in ax:
    a.grid(alpha=0.25, lw=0.6)
fig.tight_layout()
fig.savefig(R + r'\figs\exp36_ced.png', dpi=170)
print('ok')
