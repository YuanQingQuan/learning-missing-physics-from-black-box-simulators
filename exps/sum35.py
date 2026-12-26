import json, statistics as st
import os
for b in ['silverbox','tanks']:
    d=json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'results','exp35_%s.json'%b)))
    print('====',b,'nlag',d['nlag'])
    keys=list(d['runs'][0]['test'].keys())
    for k in keys:
        xs=[r['test'][k]['x'] for r in d['runs']]
        rb=[r['test'][k]['base'] for r in d['runs']][0]
        ro=[r['test'][k]['ours'] for r in d['runs']]
        rb2=[r['test'][k]['rmse_base'] for r in d['runs']][0]
        ro2=[r['test'][k]['rmse_ours'] for r in d['runs']]
        print('  %-20s base %.4f ours %.4f  x %.2f/%.2f/%.2f  med %.2f   RMSEbase %.4f RMSEours %.4f'%(
            k,rb,st.median(ro),xs[0],xs[1],xs[2],st.median(xs),rb2,st.median(ro2)))
    for r in d['runs'][:1]:
        for k,v in r['test'].items():
            if v.get('seg'):
                print('   seg',k,[(round(s['amp'],4),round(s['base'],3),round(s['ours'],3),round(s['x'],2)) for s in v['seg']])
