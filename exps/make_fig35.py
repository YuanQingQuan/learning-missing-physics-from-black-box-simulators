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
sb = json.load(open(R + r'\results\exp35_silverbox.json'))
ct = json.load(open(R + r'\results\exp35_tanks.json'))

fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.5))

# (a) Silverbox: three test sets
names = ['interp\n(21 688 pts)', 'arrow\nextrap (40 475)', 'arrow\nno-extrap (32 000)']
keys = ['SB-test-interp', 'SB-arrow-extrap', 'SB-arrow-noextrap']
med = []
for k in keys:
    med.append(np.median([r['test'][k]['x'] for r in sb['runs']]))
b = ax[0].bar(range(3), med, color='#4C86C6', width=0.55)
for i, v in enumerate(med):
    ax[0].text(i, v + 0.04, '%.2f' % v, ha='center', fontsize=9.5)
ax[0].axhline(1.0, color='#CC3333', lw=1.2, ls='--')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(names, fontsize=8.5)
ax[0].set_ylabel('gain  rel-L2(prior)/rel-L2(ours)')
ax[0].set_title('(a) Silverbox  (cubic stiffness)', fontsize=10)
ax[0].set_ylim(0, 2.4)

# (b) Silverbox arrow-extrap: gain vs amplitude
segs = sb['runs'][0]['test']['SB-arrow-extrap']['seg']
amps = [s['amp'] for s in segs]; gains = [np.median([r['test']['SB-arrow-extrap']['seg'][i]['x']
                                                     for r in sb['runs']]) for i in range(4)]
ax[1].plot(amps, gains, 'o-', color='#4C86C6', lw=2, ms=7)
for x, y in zip(amps, gains):
    ax[1].annotate('%.2f' % y, (x, y), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
ax[1].axhline(1.0, color='#CC3333', lw=1.2, ls='--')
ax[1].set_xlabel('input amplitude (rms, normalized units)')
ax[1].set_ylabel('gain')
ax[1].set_title('(b) gain vs amplitude (arrow)', fontsize=10)
ax[1].set_ylim(0, 4.0)

# (c) Cascaded Tanks per-segment
segs = ct['runs'][0]['test']['CT-test']['seg']
amps = [s['amp'] for s in segs]
gains = [np.median([r['test']['CT-test']['seg'][i]['x'] for r in ct['runs']]) for i in range(4)]
cols = ['#4C86C6' if g >= 1 else '#CC3333' for g in gains]
ax[2].bar(range(4), gains, color=cols, width=0.6)
for i, v in enumerate(gains):
    ax[2].text(i, v + 0.03, '%.2f' % v, ha='center', fontsize=9.5)
ax[2].axhline(1.0, color='#333333', lw=1.2, ls='--')
ax[2].set_xticks(range(4))
ax[2].set_xticklabels(['seg1\namp %.1f' % amps[0], 'seg2\namp %.1f' % amps[1],
                       'seg3\namp %.1f' % amps[2], 'seg4\namp %.1f\n(overflow)' % amps[3]], fontsize=8.5)
ax[2].set_ylabel('gain')
ax[2].set_title('(c) Cascaded Tanks (sqrt + overflow)', fontsize=10)
ax[2].set_ylim(0, 2.0)

for a in ax:
    a.grid(alpha=0.25, lw=0.6)
fig.tight_layout()
fig.savefig(R + r'\figs\exp35_bench.png', dpi=170)
print('ok')
