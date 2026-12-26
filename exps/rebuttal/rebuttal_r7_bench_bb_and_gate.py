"""Rebuttal Exp R7: Pure-Data Nonlinear NARX Baselines + Cross-Benchmark Online Gate & Sensitivity.

Answers Round-2 Major Concern 3 (Table 3 missing pure-data nonlinear baselines)
and Major Concern 4 (online deadzone gate tested only on F-16 + hyperparameter sensitivity):
  1. Same-capacity pure-data nonlinear NARX (no ARX prior) on F-16 GVT, Silverbox, Cascaded Tanks (3 seeds).
  2. Cross-benchmark online causal deadzone gate on ParWH (amp-0..amp-2) and EMPS.
  3. Hyperparameter sensitivity sweep on F-16 GVT over (tau_lo, tau_hi) and W_gate.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exps"))

from exp34_f16 import Field, free_run, windows, arx_fit, rel_l2, load as load_f16, OUT as RES_DIR
import exp35_bench as e35
import exp36_bench2 as e36

OUT = os.path.join(ROOT, "results", "rebuttal_r7_bench_bb_and_gate.json")
torch.set_num_threads(4)
DEV = torch.device("cpu")


class PureNARX(nn.Module):
    """Same-capacity (hidden=64, depth=2) pure-data nonlinear ARX predicting y_t directly."""
    def __init__(self, d_in, hidden=64, depth=2):
        super().__init__()
        layers = [nn.Linear(d_in, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def free_run_narx(net, up, uh, yh, T):
    B = up.shape[0]
    u_buf = uh.clone()
    y_buf = yh.clone()
    preds = []
    for t in range(T):
        u_cur = up[:, t:t + 1]
        u_in = torch.cat([u_cur, u_buf[:, :-1]], 1) if u_buf.shape[1] > 1 else u_cur
        feat = torch.cat([u_in, y_buf], 1)
        yn = net(feat).clamp(-20.0, 20.0)
        preds.append(yn)
        u_buf = u_in
        y_buf = torch.cat([yn.unsqueeze(1), y_buf[:, :-1]], 1)
    return torch.stack(preds, 1)


def run_pure_narx_silverbox_tanks():
    out = {}
    for bench, T, stride, evalT, epochs, nlag_cfg in [
        ("silverbox", 64, 32, 256, 6, 0),
        ("tanks", 64, 16, 256, 30, 0),
    ]:
        meta = json.load(open(os.path.join(RES_DIR, f"exp35_{bench}.json")))
        nlag = meta["nlag"]
        su, sy = meta["su"], meta["sy"]
        (u_tr, y_tr), tests = e35.get(bench)
        U, Y = u_tr / su, y_tr / sy
        starts = np.arange(nlag, Y.size - T + 1, stride)
        up, uh, yh, yy = [t.to(DEV) for t in windows(U, Y, starts, T, nlag)]

        test_res = {nm: [] for (nm, _, _) in tests}
        for seed in range(3):
            torch.manual_seed(seed)
            net = PureNARX(2 * nlag, hidden=64, depth=2).to(DEV)
            opt = torch.optim.Adam(net.parameters(), lr=2e-3)
            lossf = nn.MSELoss()
            for _ in range(epochs):
                perm = torch.randperm(up.shape[0], device=DEV)
                for i in range(0, up.shape[0], 32):
                    b = perm[i:i + 32]
                    pred = free_run_narx(net, up[b], uh[b], yh[b], T)
                    loss = lossf(pred, yy[b])
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            net.eval()
            for (nm, uu, yy2) in tests:
                Ut, Yt = uu / su, yy2 / sy
                st = np.arange(nlag, Yt.size - evalT + 1, evalT)
                a, b, c, d = [t.to(DEV) for t in windows(Ut, Yt, st, evalT, nlag)]
                with torch.no_grad():
                    p = free_run_narx(net, a, b, c, evalT).cpu().numpy()
                test_res[nm].append(rel_l2(p.ravel(), d.cpu().numpy().ravel()))
        out[bench] = {nm: dict(med=float(np.median(v)), all=v) for nm, v in test_res.items()}
        print(f"[Pure-NARX {bench}]", out[bench], flush=True)
    return out


def run_pure_narx_f16():
    meta = json.load(open(os.path.join(RES_DIR, "exp34_f16_multisine.json")))
    nlag, su, sy = meta["nlag"], meta["su"], meta["sy"]
    u3, y3 = load_f16("F16Data_FullMSine_Level3.csv")
    u5, y5 = load_f16("F16Data_FullMSine_Level5.csv")
    T, stride = 50, 72
    ups, uhs, yhs, yys = [], [], [], []
    for u, y in [(u3, y3), (u5, y5)]:
        U, Y = u / su, y / sy
        st = np.arange(nlag, Y.size - T + 1, stride)
        a, b, c, d = windows(U, Y, st, T, nlag)
        ups.append(a); uhs.append(b); yhs.append(c); yys.append(d)
    up = torch.cat(ups).to(DEV); uh = torch.cat(uhs).to(DEV)
    yh = torch.cat(yhs).to(DEV); yy = torch.cat(yys).to(DEV)

    test_files = [
        ("MS-L2", "F16Data_FullMSine_Level2_Validation.csv"),
        ("MS-L4", "F16Data_FullMSine_Level4_Validation.csv"),
        ("MS-L6", "F16Data_FullMSine_Level6_Validation.csv"),
        ("MS-L7", "F16Data_FullMSine_Level7.csv"),
        ("SW-L7", "F16Data_SineSw_Level7.csv"),
    ]
    res = {k: [] for k, _ in test_files}
    for seed in range(3):
        torch.manual_seed(seed)
        net = PureNARX(2 * nlag, hidden=64, depth=2).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        lossf = nn.MSELoss()
        for _ in range(6):
            perm = torch.randperm(up.shape[0], device=DEV)
            for i in range(0, up.shape[0], 64):
                b = perm[i:i + 64]
                pred = free_run_narx(net, up[b], uh[b], yh[b], T)
                loss = lossf(pred, yy[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
        net.eval()
        for nm, fn in test_files:
            u, y = load_f16(fn)
            Ut, Yt = u / su, y / sy
            st = np.arange(nlag, Yt.size - T + 1, T)
            a, b, c, d = [t.to(DEV) for t in windows(Ut, Yt, st, T, nlag)]
            with torch.no_grad():
                p = free_run_narx(net, a, b, c, T).cpu().numpy()
            res[nm].append(rel_l2(p.ravel(), d.cpu().numpy().ravel()))
    out = {k: dict(med=float(np.median(v)), all=v) for k, v in res.items()}
    print("[Pure-NARX F-16]", out, flush=True)
    return out


def causal_past_rms(U, Y, w, nlag, starts, W_gate):
    r = np.arange(nlag, Y.size)
    X1 = np.empty((r.size, 2 * nlag))
    for j in range(nlag):
        X1[:, j] = U[r - j]
        X1[:, nlag + j] = Y[r - 1 - j]
    e1 = Y[r] - X1 @ w  # aligned with index r = nlag .. N-1
    rms = np.zeros(len(starts), dtype=np.float32)
    for i, s in enumerate(starts):
        hi = s - nlag
        lo = max(0, hi - W_gate)
        if hi <= lo:
            rms[i] = float(np.sqrt(np.mean(e1[:max(1, W_gate)] ** 2)))
        else:
            rms[i] = float(np.sqrt(np.mean(e1[lo:hi] ** 2)))
    return rms, e1


def free_run_gated(w_t, net, up, uh, yh, T, alpha_vec):
    B = up.shape[0]
    nlag = uh.shape[1]
    u_buf = uh.clone()
    y_buf = yh.clone()
    a_t = torch.tensor(alpha_vec, dtype=torch.float32)
    preds = []
    for t in range(T):
        u_cur = up[:, t:t + 1]
        u_in = torch.cat([u_cur, u_buf[:, :-1]], 1) if nlag > 1 else u_cur
        feat = torch.cat([u_in, y_buf], 1)
        yb = (feat @ w_t)
        inc = net(feat)
        yn = yb + a_t * inc
        preds.append(yn)
        u_buf = u_in
        y_buf = torch.cat([yn.unsqueeze(1), y_buf[:, :-1]], 1)
    return torch.stack(preds, 1)


def run_cross_benchmark_gate():
    out = {}
    # 1. ParWH
    meta = json.load(open(os.path.join(RES_DIR, "exp36_parwh.json")))
    nlag, su, sy, guard = meta["nlag"], meta["su"], meta["sy"], meta["guard"]
    (u_tr, y_tr), tests = e36.get("parwh", dy=False)
    U_tr, Y_tr = u_tr / su, y_tr / sy
    w, _, _ = arx_fit(U_tr, Y_tr, nlag)
    w_t = torch.tensor(w, dtype=torch.float32)
    # Calibrate linear-regime q95 on the first half of training (amp-0)
    half = Y_tr.size // 2
    _, e1_amp0 = causal_past_rms(U_tr[:half], Y_tr[:half], w, nlag, [nlag + 256], 256)
    # Rolling 256-sample RMS on amp-0 to get q95
    W = 256
    cs = np.concatenate([[0.0], np.cumsum(e1_amp0 ** 2)])
    roll_rms = np.sqrt((cs[W:] - cs[:-W]) / W)
    q95 = float(np.percentile(roll_rms, 95))
    tau_lo, tau_hi = 2.5 * q95, 5.0 * q95

    parwh_res = {}
    for nm, uu, yy2 in tests:
        Ut, Yt = uu / su, yy2 / sy
        ev = min(64, Yt.size - nlag - 1)
        st = np.arange(nlag, Yt.size - ev + 1, max(1, ev // 2))
        a, b, c, d = windows(Ut, Yt, st, ev, nlag)
        past_r, _ = causal_past_rms(Ut, Yt, w, nlag, st, W)
        alpha = np.clip((past_r - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0)
        raw_x, gated_x = [], []
        with torch.no_grad():
            pb = free_run(w_t, None, a, b, c, ev).numpy()
            rb = rel_l2(pb.ravel(), d.numpy().ravel())
            for seed in range(3):
                net = Field(2 * nlag, 64, 2, guard)
                net.load_state_dict(torch.load(os.path.join(RES_DIR, f"exp36_parwh_s{seed}.pt"), map_location="cpu", weights_only=True))
                net.eval()
                po = free_run(w_t, net, a, b, c, ev).numpy()
                pg = free_run_gated(w_t, net, a, b, c, ev, alpha).numpy()
                raw_x.append(rb / rel_l2(po.ravel(), d.numpy().ravel()))
                gated_x.append(rb / rel_l2(pg.ravel(), d.numpy().ravel()))
        parwh_res[nm] = dict(raw_x_med=float(np.median(raw_x)), gated_x_med=float(np.median(gated_x)),
                             alpha_mean=float(alpha.mean()))
    out["parwh"] = dict(q95=q95, tau_lo=tau_lo, tau_hi=tau_hi, tests=parwh_res)
    print("[Gate ParWH]", parwh_res, flush=True)

    # 2. EMPS
    meta_e = json.load(open(os.path.join(RES_DIR, "exp36_emps.json")))
    nlag_e, su_e, sy_e, guard_e = meta_e["nlag"], meta_e["su"], meta_e["sy"], meta_e["guard"]
    (u_tr_e, y_tr_e), tests_e = e36.get("emps", dy=False)
    Ue, Ye = u_tr_e / su_e, y_tr_e / sy_e
    we, _, _ = arx_fit(Ue, Ye, nlag_e)
    we_t = torch.tensor(we, dtype=torch.float32)
    _, e1_e = causal_past_rms(Ue, Ye, we, nlag_e, [nlag_e + 256], 256)
    cs_e = np.concatenate([[0.0], np.cumsum(e1_e ** 2)])
    q95_e = float(np.percentile(np.sqrt((cs_e[W:] - cs_e[:-W]) / W), 95))
    tlo_e, thi_e = 2.5 * q95_e, 5.0 * q95_e
    nm_e, uu_e, yy_e = tests_e[0]
    Ut, Yt = uu_e / su_e, yy_e / sy_e
    ev = min(64, Yt.size - nlag_e - 1)
    st = np.arange(nlag_e, Yt.size - ev + 1, max(1, ev // 2))
    a, b, c, d = windows(Ut, Yt, st, ev, nlag_e)
    past_r, _ = causal_past_rms(Ut, Yt, we, nlag_e, st, W)
    alpha = np.clip((past_r - tlo_e) / (thi_e - tlo_e), 0.0, 1.0)
    raw_x, gated_x = [], []
    with torch.no_grad():
        pb = free_run(we_t, None, a, b, c, ev).numpy()
        rb = rel_l2(pb.ravel(), d.numpy().ravel())
        for seed in range(3):
            net = Field(2 * nlag_e, 64, 2, guard_e)
            net.load_state_dict(torch.load(os.path.join(RES_DIR, f"exp36_emps_s{seed}.pt"), map_location="cpu", weights_only=True))
            net.eval()
            po = free_run(we_t, net, a, b, c, ev).numpy()
            pg = free_run_gated(we_t, net, a, b, c, ev, alpha).numpy()
            raw_x.append(rb / rel_l2(po.ravel(), d.numpy().ravel()))
            gated_x.append(rb / rel_l2(pg.ravel(), d.numpy().ravel()))
    out["emps"] = dict(q95=q95_e, raw_x_med=float(np.median(raw_x)),
                       gated_x_med=float(np.median(gated_x)), alpha_mean=float(alpha.mean()))
    print("[Gate EMPS]", out["emps"], flush=True)
    return out


def run_f16_gate_sensitivity():
    meta = json.load(open(os.path.join(RES_DIR, "exp34_f16_multisine.json")))
    nlag, su, sy, guard = meta["nlag"], meta["su"], meta["sy"], meta["guard"]
    u1, y1 = load_f16("F16Data_FullMSine_Level1.csv")
    U1, Y1 = u1 / su, y1 / sy
    w, _, _ = arx_fit(U1, Y1, nlag)
    w_t = torch.tensor(w, dtype=torch.float32)
    T = 50
    nets = []
    for seed in range(3):
        net = Field(2 * nlag, 64, 2, guard)
        net.load_state_dict(torch.load(os.path.join(RES_DIR, f"exp34_f16_s{seed}.pt"), map_location="cpu", weights_only=True))
        net.eval()
        nets.append(net)

    eval_sets = [
        ("MS-L2", "F16Data_FullMSine_Level2_Validation.csv"),
        ("MS-L7", "F16Data_FullMSine_Level7.csv"),
        ("SW-L2", "F16Data_SineSw_Level2_Validation.csv"),
        ("SW-L7", "F16Data_SineSw_Level7.csv"),
    ]
    loaded = {}
    for nm, fn in eval_sets:
        u, y = load_f16(fn)
        Ut, Yt = u / su, y / sy
        st = np.arange(nlag, Yt.size - T + 1, T)
        a, b, c, d = windows(Ut, Yt, st, T, nlag)
        with torch.no_grad():
            pb = free_run(w_t, None, a, b, c, T).numpy()
        rb = rel_l2(pb.ravel(), d.numpy().ravel())
        loaded[nm] = (Ut, Yt, st, a, b, c, d, rb)

    sweep = {}
    for W in (64, 128, 256, 512):
        _, e1_l1 = causal_past_rms(U1, Y1, w, nlag, [nlag + W], W)
        cs = np.concatenate([[0.0], np.cumsum(e1_l1 ** 2)])
        q95 = float(np.percentile(np.sqrt((cs[W:] - cs[:-W]) / W), 95))
        for m_lo, m_hi in ((2.0, 4.0), (2.5, 5.0), (3.0, 6.0)):
            if W != 256 and (m_lo, m_hi) != (2.5, 5.0):
                continue
            key = f"W{W}_m{m_lo:.1f}-{m_hi:.1f}"
            row = {}
            for nm, (Ut, Yt, st, a, b, c, d, rb) in loaded.items():
                past_r, _ = causal_past_rms(Ut, Yt, w, nlag, st, W)
                alpha = np.clip((past_r - m_lo * q95) / ((m_hi - m_lo) * q95), 0.0, 1.0)
                gx = []
                with torch.no_grad():
                    for net in nets:
                        pg = free_run_gated(w_t, net, a, b, c, T, alpha).numpy()
                        gx.append(rb / rel_l2(pg.ravel(), d.numpy().ravel()))
                row[nm] = float(np.median(gx))
            sweep[key] = row
    print("[F-16 Gate Sensitivity]", sweep, flush=True)
    return sweep


if __name__ == "__main__":
    res = {
        "pure_narx_sb_tanks": run_pure_narx_silverbox_tanks(),
        "pure_narx_f16": run_pure_narx_f16(),
        "cross_benchmark_gate": run_cross_benchmark_gate(),
        "f16_gate_sensitivity": run_f16_gate_sensitivity(),
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", OUT)
