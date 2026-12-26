import base64, re, glob, os
import os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'vcsel', 'x')


def read_wfmx(path):
    raw = open(path, 'rb').read()
    m = re.search(rb'<Data Lengths="(\d+),\s*(\d+)">', raw)
    n, k = int(m.group(1)), int(m.group(2))
    start = m.end()
    end = raw.find(b'</Data>', start)
    blob = re.sub(rb'\s', b'', raw[start:end])
    b = base64.b64decode(blob)
    arr = np.frombuffer(b, dtype='<f8')
    assert arr.size == n * k, (arr.size, n, k)
    arr = arr.reshape(n, k)
    head = raw[:m.start()].decode('ascii', 'ignore')
    meta = {}
    for tag in ['XInc', 'XOrg', 'BitRate', 'SamplesPerBit', 'PatternLength', 'YUnits', 'SignalType', 'SourceName']:
        mm = re.search(r'<%s>([^<]*)</%s>' % (tag, tag), head)
        meta[tag] = mm.group(1) if mm else None
    return arr, meta


if __name__ == '__main__':
    p = os.path.join(ROOT, 'Back-to-back', 'CH4_28Gbaud_AWG_1V_RRC0.3alpha.wfmx')
    a, meta = read_wfmx(p)
    print(meta)
    print('shape', a.shape)
    for j in range(a.shape[1]):
        c = a[:, j]
        print('col', j, 'min %.4g max %.4g mean %.4g std %.4g' % (c.min(), c.max(), c.mean(), c.std()))
    x = a[:, 0] + 1j * a[:, 1]
    print('complex abs mean %.4g std %.4g' % (np.abs(x).mean(), np.abs(x).std()))
    print('first 12 col0', np.round(a[:12, 0], 4))
    print('first 12 col1', np.round(a[:12, 1], 4))
