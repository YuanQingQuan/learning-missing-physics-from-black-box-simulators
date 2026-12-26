"""Is exp2's lambda_1 mismatch estimation noise or model error?

The v2 report carries lmax rel-err 48%/18%/10% at 20000 steps (T=200).  For a
chaotic attractor the finite-time Lyapunov average converges slowly; T=200 may
simply be too short.  This script recomputes the spectrum with checkpoints at
20k / 100k / 300k steps for the true and reinjected fields from the SAME initial
state, and additionally samples 3 different initial states for the true field
to measure the attractor-average spread.  No training, no json mutation of the
main results; writes results/exp2_lyap_convergence.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from exps.lyap_fix_exp2 import field_true, field_reinj, _rk4_step_jac
from dmech.systems import LS, make_lorenz_stenflo, reference_trajectory


def spectrum_ckpts(f, jf, x0, dt, checkpoints, transient=5000):
    x = np.asarray(x0, float)
    d = len(x)
    Q = np.eye(d)
    for _ in range(transient):
        x, _ = _rk4_step_jac(f, jf, x, dt)
    ssum = np.zeros(d)
    out = {}
    done = 0
    rng = np.random.default_rng(0)
    for target in checkpoints:
        for _ in range(target - done):
            xn, J = _rk4_step_jac(f, jf, x, dt)
            M = J @ Q
            nrm = np.linalg.norm(M, axis=0)
            bad = ~np.isfinite(nrm) | (nrm < 1e-14)
            if bad.any():
                M[:, bad] = rng.standard_normal((d, d))[:, bad]
                nrm = np.linalg.norm(M, axis=0)
            M = M / nrm
            Q, R = np.linalg.qr(M)
            ssum += np.log(np.maximum(np.abs(np.diag(R)), 1e-300)) + np.log(nrm)
            x = xn
        done = target
        out[target] = (ssum / (done * dt)).tolist()
    return out


def main():
    dt = 0.01
    with open(os.path.join(ROOT, "results", "exp2.json"), encoding="utf-8") as f:
        recs = json.load(f)
    ckpts = [20000, 100000, 300000]
    out = []
    for rec in recs:
        seed = rec["seed"]
        rng = np.random.default_rng(seed)
        x0 = rng.uniform([-10, -10, 10, -5], [10, 10, 40, 5], size=(10, 4))
        _, _, f_np = make_lorenz_stenflo(dt)
        warm = reference_trajectory(f_np, x0, dt, 400)[:, -1]
        _ = reference_trajectory(f_np, warm.numpy(), dt, 600)
        x0te = reference_trajectory(f_np, rng.uniform([-10, -10, 10, -5],
                                                      [10, 10, 40, 5], size=(6, 4)),
                                    dt, 400)[:, -1].numpy()
        rc = rec["recovered"]
        f_t, jf_t = field_true()
        f_r, jf_r = field_reinj(rc["a_s"], rc["k_s"], rc["r_s"])
        st = spectrum_ckpts(f_t, jf_t, x0te[0], dt, ckpts)
        sr = spectrum_ckpts(f_r, jf_r, x0te[0], dt, ckpts)
        row = dict(seed=seed, checkpoints=ckpts,
                   lmax_ref={k: v[0] for k, v in st.items()},
                   lmax_reinj={k: v[0] for k, v in sr.items()},
                   relerr={k: abs(sr[k][0] - st[k][0]) / abs(st[k][0]) for k in ckpts})
        # attractor spread of the true field at 100k steps from 3 ICs
        spread = [spectrum_ckpts(f_t, jf_t, x0te[i], dt, [100000])[100000][0]
                  for i in (1, 2, 3)]
        row["lmax_ref_other_ics_100k"] = spread
        out.append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(ROOT, "results", "exp2_lyap_convergence.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
