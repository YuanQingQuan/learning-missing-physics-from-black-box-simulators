import json, statistics as st
import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for b in ['ced', 'emps']:
    try:
        d = json.load(open(R + r'\results\exp36_%s.json' % b))
    except Exception as e:
        print(b, 'no json', e); continue
    print('====', b, 'nlag', d['nlag'], 'one-step rel %.4g' % d['train_one_step_rel'], 'guard %.4g' % d['guard'])
    keys = list(d['runs'][0]['test'].keys())
    for k in keys:
        xs = [r['test'][k]['x'] for r in d['runs']]
        rb = d['runs'][0]['test'][k]['base']; ro = [r['test'][k]['ours'] for r in d['runs']]
        rb2 = d['runs'][0]['test'][k]['rmse_base']; ro2 = [r['test'][k]['rmse_ours'] for r in d['runs']]
        print('  %-16s base %.4f ours %.4f | x %.2f/%.2f/%.2f med %.2f | RMSE %.4f -> %.4f' % (
            k, rb, st.median(ro), xs[0], xs[1], xs[2], st.median(xs), rb2, st.median(ro2)))
    for r in d['runs'][:1]:
        for k, v in r['test'].items():
            if v.get('seg'):
                print('   seg', k, [(round(s['amp'], 3), round(s['base'], 3), round(s['ours'], 3),
                                     round(s['x'], 2)) for s in v['seg']])
