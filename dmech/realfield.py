"""Shared machinery for real-data DeltaMech experiments (exp24-26).

Conventions
-----------
* A simulator object exposes
    - n_state, n_dyn (leading dynamic block), n_in (channels fed to the field)
    - xnames, unames
    - rhs(x) -> dx            (dict/np; used for data prep and reference)
    - step(x) -> x_next       (one RK4 step, inputs refreshed internally)
    - x0/scale helpers
* The correction field maps the *full* state vector x (dynamic + prescribed
  inputs + phase/index channels) to a dense increment on the dynamic block.
* Segments are plain dicts: x0 (n_state,), Y (T,n_state), idx0 (int).
"""
import os
import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# field
# --------------------------------------------------------------------------- #
class Field(nn.Module):
    def __init__(self, n_in, n_out, hidden=64, depth=3, lin=True):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        layers += [nn.Linear(d, n_out)]
        self.mlp = nn.Sequential(*layers)
        self.lin = nn.Linear(n_in, n_out) if lin else None
        if self.lin is not None:
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.lin.bias)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.mlp[-1].weight)      # start exactly at the prior
        nn.init.zeros_(self.mlp[-1].bias)
        self.n_out = n_out

    def forward(self, x):
        out = self.mlp(x)
        if self.lin is not None:
            out = out + self.lin(x)
        return out


def _as_t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


# --------------------------------------------------------------------------- #
# rollout
# --------------------------------------------------------------------------- #
@torch.no_grad()
def rollout(sim, field, x0, n, out_mask=None):
    """Teacher-free rollout of the corrected simulator."""
    x = _as_t(x0).unsqueeze(0)          # (1, n_state)
    xs = [x[0].clone()]
    for _ in range(n):
        x = sim.step_t(x, field)
        xs.append(x[0].clone())
    X = torch.stack(xs, 0)
    if out_mask is not None:
        X = X[:, out_mask]
    return X.numpy()


def rk4_t(sim, x, field, dt, nsub=1):
    """RK4 with the field evaluated once per substep (frozen correction)."""
    h = dt / nsub
    for _ in range(nsub):
        c = field(x.unsqueeze(0)).squeeze(0) if field is not None else 0.0
        k1 = sim.f(x, c)
        k2 = sim.f(x + 0.5 * h * k1, c)
        k3 = sim.f(x + 0.5 * h * k2, c)
        k4 = sim.f(x + h * k3, c)
        x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _batch(segs, H, bs, rng):
    pick = rng.choice(len(segs), size=bs, replace=len(segs) < bs)
    X0, Y = [], []
    for i in pick:
        s = segs[i]
        T = s["Y"].shape[0]
        L = min(H, T - 1)
        X0.append(s.get("x0", s["Y"][0]))
        Y.append(s["Y"][1:L + 1])
    L = min(y.shape[0] for y in Y)
    X0 = _as_t(np.stack(X0))
    Y = _as_t(np.stack([y[:L] for y in Y]))
    return X0, Y


def train_field(sim, field, segs, cfg, log=print, tag=""):
    """Curriculum rollout training with per-channel normalised MSE."""
    rng = np.random.default_rng(cfg.get("seed", 0))
    torch.manual_seed(cfg.get("seed", 0))
    epochs = cfg.get("epochs", 40)
    horizons = cfg.get("horizons", [1, 2, 4, 8])
    Hmax = cfg.get("H", 120)
    bs = cfg.get("bs", 16)
    lr = cfg.get("lr", 3e-3)
    l2 = cfg.get("l2", 1e-4)
    opt = torch.optim.Adam(field.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scale = _as_t(cfg["scale"])            # (n_dyn,)
    w = _as_t(cfg["w"])                    # (n_dyn,)
    nd = sim.n_dyn
    hist = []
    for ep in range(epochs):
        frac = ep / max(1, epochs - 1)
        Hset = [h for h in horizons if h <= max(2, int(2 + frac * (Hmax - 2)))]
        if not Hset:
            Hset = [2]
        tot, nb = 0.0, 0
        for H in Hset:
            x0, Y = _batch(segs, H, bs, rng)
            x = x0
            loss = 0.0
            if os.environ.get("DM_DEBUG"):
                print(f"    [dbg] H={H} x0|max|={float(x0.abs().max()):.3g} "
                      f"Y|max|={float(Y.abs().max()):.3g} scale={scale.tolist()} nd={nd}", flush=True)
            for k in range(Y.shape[1]):
                x = sim.step_t(x, field)
                e = (x[:, :nd] - Y[:, k, :nd]) / scale
                loss = loss + (w * e * e).sum(1).mean()
                if os.environ.get("DM_DEBUG") and k < 2:
                    print(f"      [dbg] H={H} step{k} maxerr={float(e.abs().max()):.3g} "
                          f"x|max|={float(x[:, :nd].abs().max()):.3g}", flush=True)
            loss = loss / Y.shape[1]
            if l2 > 0:
                zin = sim.norm(x0) if hasattr(sim, "norm") else x0
                loss = loss + l2 * (field(zin) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(field.parameters(), 5.0)
            opt.step()
            tot += float(loss)
            if os.environ.get("DM_DEBUG"):
                print(f"    [dbg] H={H} loss={float(loss):.5f} T={Y.shape[1]}", flush=True)
            nb += 1
        sched.step()
        hist.append(tot / max(1, nb))
        if log and (ep % max(1, epochs // 8) == 0 or ep == epochs - 1):
            log(f"  [{tag}] ep{ep:3d} H<={max(Hset):4d} loss={hist[-1]:.5f}")
    return hist


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def rel_l2(pred, true, floor=0.0, mask=None):
    p = np.asarray(pred, float)
    t = np.asarray(true, float)
    if mask is not None:
        p, t = p[:, mask], t[:, mask]
    num = np.sqrt(((p - t) ** 2).mean(0))
    den = np.sqrt((t ** 2).mean(0) + floor ** 2) + 1e-9
    return float(np.mean(num / den))


def per_channel(pred, true):
    p = np.asarray(pred, float)
    t = np.asarray(true, float)
    num = np.sqrt(((p - t) ** 2).mean(0))
    den = np.sqrt((t ** 2).mean(0)) + 1e-9
    return num / den
