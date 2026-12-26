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
d = json.load(open(R + r'\results\exp36_parwh.json'))
keys = ['val-amp-%d' % i for i in range(5)]
import statistics as st
g_lo = [st.median([r['test'][k]['x'] for r in d['runs']]) for k in keys]
b = [d['runs'][0]['test'][k]['base'] for k in keys]
o = [st.median([r['test'][k]['ours'] for r in d['runs']]) for k in keys]
# longer training budget, 2 seeds observed (stride 64, 4 epochs) - not saved to json
g_hi = [0.68, 1.85, 2.44, 2.00, 1.55]

fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.5))
x = np.arange(5)
ax[0].plot(x, g_hi, 'o--', color='#2E6FA7', lw=2, ms=7, label='larger budget (4 ep, stride 64)')
ax[0].plot(x, g_lo, 's-', color='#8FB8DE', lw=2, ms=7, label='smaller budget (3 ep, stride 128)')
for i in range(5):
    ax[0].annotate('%.2f' % g_hi[i], (x[i], g_hi[i]), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8.5)
ax[0].axhline(1.0, color='#CC3333', lw=1.2, ls='--')
ax[0].set_xticks(x); ax[0].set_xticklabels(['amp-%d\n(linear)' % i if i == 0 else 'amp-%d' % i for i in range(5)], fontsize=8.5)
ax[0].set_ylabel('gain'); ax[0].set_ylim(0, 3.1); ax[0].legend(fontsize=8, loc='upper left')
ax[0].set_title('(a) ParWH: gain vs amplitude level', fontsize=10)

w = 0.36
ax[1].bar(x - w/2, b, w, color='#BBBBBB', label='linear ARX prior')
ax[1].bar(x + w/2, o, w, color='#2E6FA7', label='prior + field (small budget)')
ax[1].set_xticks(x); ax[1].set_xticklabels(['amp-%d' % i for i in range(5)], fontsize=8.5)
ax[1].set_ylabel('rel-L2 (free-run)'); ax[1].legend(fontsize=8, loc='upper left')
ax[1].set_title('(b) ParWH: absolute error', fontsize=10)

lbl = ['F-16 GVT', 'CED', 'Silverbox', 'Casc.Tanks', 'EMPS']
best = [6.53, 4.61, 1.70, 1.24, 0.80]
cols = ['#2E6FA7', '#2E6FA7', '#6E9FC4', '#6E9FC4', '#CC3333']
ax[2].bar(range(5), best, color=cols, width=0.6)
for i, v in enumerate(best):
    ax[2].text(i, v + 0.12, '%.2f' % v, ha='center', fontsize=9.5)
ax[2].axhline(1.0, color='#333333', lw=1.2, ls='--')
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(lbl, fontsize=8.5, rotation=18, ha='right')
ax[2].set_ylabel('best gain over prior'); ax[2].set_ylim(0, 7.6)
ax[2].set_title('(c) community standards: best gain', fontsize=10)

for a in ax:
    a.grid(alpha=0.25, lw=0.6)
fig.tight_layout()
fig.savefig(R + r'\figs\exp36_parwh.png', dpi=170)
print('ok')
