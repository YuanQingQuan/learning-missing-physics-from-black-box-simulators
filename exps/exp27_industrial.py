"""exp27 - industrial process data (DaISy process_industry, real plant records).

Cases
  exchanger    liquid-saturated steam heat exchanger, 4000 samples @1 s, 1 in / 1 out
  evaporator   4-stage evaporator (milk), 6305 samples, 3 in / 3 out
  glassfurnace Philips glass furnace, 1247 samples, 3 in / 6 out

Prior  : linear ARX identified by least squares on the first half of the record
         (the standard SYSID baseline for plant data).  Lag order chosen so the
         AR polynomial stays inside the unit circle.
Missing: valve/actuator nonlinearity, gain drift, unmodelled slow thermal modes.
Metric : free-running rollout over the held-out second half.

run: python exps/exp27_industrial.py --seeds 3
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp25_arm as A
from dmech.realfield import Field, rel_l2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/daisy_ind")


def load_ind(name, nu, ny, drop_time=True):
    return A.load(os.path.join(DATA, f"{name}.dat.gz"), ny, nu=nu, drop_time=drop_time)


def pick_nlag(U, Y, cands=(2, 3, 4, 6, 8)):
    """Select the ARX lag on a validation tail of the TRAINING half.

    The original version scored each candidate on ``range(half+nl, n-1)`` --
    the held-out second half.  That made the prior's lag order test-set-tuned
    and inflated the prior (hence understated the correction gain).  Here the
    last ~20% of the first half is reserved for lag selection; the second half
    is never touched.  The final prior is then refit on the full first half.
    """
    n = len(U); half = n // 2
    va = max(50, (half - max(cands)) // 5)
    tr_end = half - va
    best, best_e = 4, 1e9
    for nl in cands:
        if tr_end - nl < 50:
            continue
        W = A.arx_fit(U[:tr_end], Y[:tr_end], nl)
        rho = A.spectral_radius(W, Y.shape[1], nl)
        S = np.stack([A.make_state(U, Y, k, nl) for k in range(tr_end + nl, half - 1)])
        e = np.sqrt((((S @ W) - Y[tr_end + nl:half - 1]) ** 2).mean()) / (np.sqrt((Y ** 2).mean()) + 1e-9)
        if rho < 0.999 and e < best_e:
            best, best_e = nl, e
    return best


class Bounded(torch.nn.Module):
    """correction bounded to +-scale so a marginal ARX cannot be destabilised."""

    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return self.scale * torch.tanh(self.base(x) / self.scale)


def run_case(name, nu, ny, args, drop_time=True):
    U, Y = load_ind(name, nu, ny, drop_time=drop_time)
    n = len(U); half = n // 2
    nlag = pick_nlag(U, Y)
    W = A.arx_fit(U[:half], Y[:half], nlag)
    rho = A.spectral_radius(W, ny, nlag)
    sim = A.ARXSim(W, U, ny, nlag)
    print(f"[{name}] n={n} in={nu} out={ny} nlag={nlag} rho={rho:.3f} "
          f"|y|rms={np.sqrt((Y ** 2).mean()):.3f}", flush=True)
    starts = list(range(half + nlag, n - args.T - 2, args.T))
    # one-step residual of the prior on the training half -> adaptive bound
    kk = np.arange(nlag + 1, half - 1, 2)
    S = np.stack([A.make_state(U, Y, k, nlag) for k in kk])
    resid_rms = np.sqrt(((S @ W - Y[kk]) ** 2).mean(0))
    bound = np.maximum(0.5 * resid_rms, 1e-9)
    print(f"[{name}] prior one-step resid rms={np.round(resid_rms, 4).tolist()} bound={np.round(bound, 4).tolist()}",
          flush=True)
    res = []
    for sd in range(args.seeds):
        torch.manual_seed(sd)
        fld = Bounded(Field(sim.n_in, ny, hidden=args.hidden, depth=args.depth), bound)
        opt = torch.optim.Adam(fld.parameters(), args.lr)
        rng = np.random.default_rng(sd)
        tr_idx = [k for k in range(nlag + 1, half - 64, 2)]
        for ep in range(args.epochs):
            H = min(48, 2 ** (1 + int(round(5 * ep / max(1, args.epochs - 1)))))
            ks = rng.choice(tr_idx, size=min(48, len(tr_idx)), replace=False)
            X0 = torch.as_tensor(np.stack([np.concatenate([A.make_state(U, Y, k, nlag), [k]])
                                           for k in ks]), dtype=torch.float32)
            Yt = torch.as_tensor(np.stack([Y[k:k + H] for k in ks]), dtype=torch.float32)
            pred = A.rollout_t(sim, fld, X0, H, ny)
            scale = torch.as_tensor(np.sqrt((Yt ** 2).mean(0).numpy() + 1e-9), dtype=torch.float32)
            loss = (((pred - Yt) / scale) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(fld.parameters(), 5.0)
            opt.step()
            if (ep + 1) % max(1, args.epochs // 4) == 0:
                print(f"  [{name} s{sd}] ep{ep+1} H={H} loss={float(loss):.5f}", flush=True)
        cases = []
        for k0 in starts:
            x0 = np.concatenate([A.make_state(U, Y, k0, nlag), [k0]]).astype(np.float32)
            pred = A.rollout(sim, fld, x0, args.T, ny)
            base = A.rollout(sim, None, x0, args.T, ny)
            true = Y[k0:k0 + args.T]
            cases.append({"k0": int(k0), "base": rel_l2(base, true), "ours": rel_l2(pred, true),
                          "rmse_base": float(np.sqrt(((base - true) ** 2).mean())),
                          "rmse_ours": float(np.sqrt(((pred - true) ** 2).mean()))})
        b = np.median([c["base"] for c in cases]); o = np.median([c["ours"] for c in cases])
        rb = np.median([c["rmse_base"] for c in cases]); ro = np.median([c["rmse_ours"] for c in cases])
        print(f"[{name}] seed{sd}: rel {b:.3f}->{o:.3f} ({b/max(o,1e-9):.2f}x)  rmse {rb:.4f}->{ro:.4f} "
              f"({rb/max(ro,1e-9):.2f}x)  n={len(cases)}", flush=True)
        res.append({"seed": sd, "cases": cases, "median_base": b, "median_ours": o})
        torch.save(fld.base.state_dict(), os.path.join(ROOT, f"results/exp27_{name}_s{sd}.pt"))
    return {"name": name, "n": n, "nu": nu, "ny": ny, "nlag": nlag, "rho": rho, "runs": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results/exp27_industrial.json")
    args = ap.parse_args()
    out = [run_case("exchanger", 1, 1, args),
           run_case("evaporator", 3, 3, args, drop_time=False),
           run_case("glassfurnace", 3, 6, args)]
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"args": vars(args), "cases": out}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
