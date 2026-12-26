"""Even-order alternating multi-product schemes -- the ANI corrector family.

Why this module exists
----------------------
Our shipped corrector is the *first-order* member of this family:

    x_{k+1} = P_h(x_k) + h * g(x_k)                        additive, 1 prior / 1 net

ANI builds every scheme from a time-symmetric second-order block and then
extrapolates it.  With a callable prior family {P_tau} at the required substep
sizes,

    Psi_2(h)  = P_{h/2} o Phi(h) o P_{h/2}                              (Strang)
    Psi_2n(h) = sum_i c_i [ Psi_2(h/k_i) ]^{k_i},   k_i = i = 1..n

where the c_i are the Vandermonde coefficients solving

    sum_i c_i / k_i^p = 0   (p = 1..n-1),      sum_i c_i = 1,

because the symmetric block has an even-order error expansion so the odd
powers cancel automatically and only every other order needs eliminating:

    n=1:  c = [1]
    n=2:  c = [-1/3, 4/3]                -> Psi_4  = -(1/3)Psi_2(h) + (4/3)Psi_2(h/2)^2
    n=3:  c = [1/24, -16/15, 81/40]      -> Psi_6

Costs per stride h, in the paper's counting convention (prior calls / network
calls, where a network call is one forward pass -- their Phi is a direct flow
map, not an RK substage):

    additive   1 / 1
    Psi_2      2 / 1
    Psi_4      6 / 3
    Psi_6     12 / 6

Two realisations of Phi are provided, both of which the paper uses:

    FLOW   Phi(x, tau) = x + net(x)              1 net call, the paper's default
    FIELD  Phi(x, tau) = rk4_step(net, x, tau)   4 net calls, "residual vector
                                                 field advanced by a classical
                                                 integrator" (Supplementary (ii))

What the corrector has to be *conditioned* on
---------------------------------------------
Psi_2n evaluates Phi at several substep sizes.  A field realisation handles
that automatically (tau scales the RK4 increment).  A flow realisation cannot
infer tau from x alone, so the substep size is passed in as an extra input,
which is the paper's "condition Phi on h" prescription.

Contract
--------
The prior family is still a black box: the scheme only ever calls
``prior(x, tau)``.  For a legacy solver that means the solver's own step-size
knob, which is why the family is an allowed input -- the paper states the same
("implementation only requires callable prior step maps P_tau for the target
and fractional substep sizes tau").  ``PriorFamily`` builds it by re-instantiating
the frozen simulator at the requested tau and caching the result.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .core import MLP
from .systems import rk4_step


def vandermonde_coeffs(n):
    """c for Psi_2n = sum_i c_i [Psi_2(h/i)]^i.

    Derivation, because the exponents are easy to get wrong.  A symmetric
    second-order scheme has a GLOBAL error expansion in EVEN powers of the
    step over a fixed time span:

        [Psi_2(tau)]^{k}  applied over h = k*tau  ->  E(h) + C h^2/k^2 + D h^4/k^4 + ...

    so summing branches with weights c_i gives

        sum_i c_i (E(h) + C h^2/k_i^2 + D h^4/k_i^4 + ...)
          = E(h) sum_i c_i + C h^2 sum_i c_i/k_i^2 + D h^4 sum_i c_i/k_i^4 + ...

    Eliminating the h^2 ... h^{2n-2} terms therefore requires

        sum_i c_i = 1,      sum_i c_i / k_i^{2p} = 0   for p = 1..n-1.

    The exponents are 2,4,...,2(n-1) -- NOT 1,2,...,n-1.  Using the latter
    (an odd-power expansion, valid for a non-symmetric first-order method)
    gives c = [1/3, 2/3] for n=2, which does not cancel anything: check
    1/3 + (2/3)/4 = 1/2 != 0.  The correct coefficients are [-1/3, +4/3],
    i.e. the classical Richardson combination
    Psi_4 = -(1/3)Psi_2(h) + (4/3)Psi_2(h/2)^2, which is Eq. (8) of the paper
    (the leading minus is lost in the plain-text extraction of the PDF).
    """
    k = np.arange(1, n + 1, dtype=np.float64)
    M = np.stack([k ** (-2 * p) for p in range(n)], 0)
    rhs = np.zeros(n)
    rhs[0] = 1.0
    return np.linalg.solve(M, rhs)


class PriorFamily:
    """Cache of frozen-simulator step maps at arbitrary substep sizes.

    ``factory(tau) -> step_fn`` must return a callable that advances the state
    by ``tau``.  Nothing else about the simulator is used, so the prior stays a
    black box; only its step-size argument is exercised.
    """

    def __init__(self, factory, taus=()):
        self.factory = factory
        self._cache = {}
        # Materialise the requested substep sizes here so a factory that cannot
        # produce P_tau fails at construction, not halfway through a rollout.
        # The callable is only CREATED, not called: calling needs a correctly
        # shaped state, which this object does not have.
        for t in taus:
            self._get(float(t))

    def _get(self, tau):
        key = round(float(tau), 12)
        fn = self._cache.get(key)
        if fn is None:
            obj = self.factory(key)
            fn = obj.step if hasattr(obj, "step") else obj
            self._cache[key] = fn
        return fn

    def step(self, x, tau):
        return self._get(tau)(x)

    def calls_per_stride(self, n):
        """Prior calls to advance the full stride h with Psi_2n."""
        return int(sum(2 * i for i in range(1, n + 1)))


class MultiProduct(nn.Module):
    """Psi_2n built from Phi and a frozen prior family.

    Parameters
    ----------
    dim, width, depth : network shape (shared across branches, one Phi)
    order : 2n in {2, 4, 6}
    phi_mode : "flow" (x + net) or "field" (RK4 of net)
    out_scale : the network's output scale in PHYSICAL units; the flow mode
        multiplies net(x) by dt internally so the two modes are dimensionally
        consistent when compared at the same dt.
    """

    def __init__(self, dim, width=64, depth=2, order=2, phi_mode="flow",
                 in_scale=None, out_scale=1.0, zero_init=True):
        super().__init__()
        if order not in (2, 4, 6):
            raise ValueError("order must be 2, 4 or 6")
        self.order = int(order)
        self.n = self.order // 2
        self.phi_mode = phi_mode
        self.dim = dim
        # A flow map must know the substep size, so tau is appended as an input.
        d_in = dim + (1 if phi_mode == "flow" else 0)
        if in_scale is None:
            isc = None
        else:
            parts = [torch.as_tensor(in_scale, dtype=torch.get_default_dtype()).reshape(-1)]
            if phi_mode == "flow":
                # tau is passed raw (already O(dt)); its scale is 1 by design
                parts.append(torch.ones(1, dtype=torch.get_default_dtype()))
            isc = torch.cat(parts)
        self.net = MLP(d_in, dim, width=width, depth=depth, in_scale=isc,
                       out_scale=out_scale, zero_init=zero_init)
        self.register_buffer("coef", torch.tensor(vandermonde_coeffs(self.n),
                                                  dtype=torch.get_default_dtype()))

    # ------------------------------------------------------------------ pieces
    def phi(self, x, tau):
        if self.phi_mode == "field":
            return rk4_step(self.net, x, float(tau))
        t = torch.full((x.shape[0], 1), float(tau), dtype=x.dtype, device=x.device)
        return x + float(tau) * self.net(torch.cat([x, t], 1))

    def psi2(self, x, h, prior):
        """P_{h/2} o Phi(h) o P_{h/2} -- one Strang block of stride h."""
        y = prior.step(x, 0.5 * h)
        y = self.phi(y, h)
        return prior.step(y, 0.5 * h)

    # ------------------------------------------------------------------ scheme
    def step(self, x, h, prior):
        """Psi_2n(h): pointwise weighted sum of the branch outputs."""
        h = float(h)
        if self.n == 1:
            return self.psi2(x, h, prior)
        acc = torch.zeros_like(x)
        for i in range(1, self.n + 1):
            hi = h / i
            y = x
            for _ in range(i):
                y = self.psi2(y, hi, prior)
            acc = acc + float(self.coef[i - 1]) * y
        return acc

    @torch.no_grad()
    def rollout(self, x0, n, h, prior):
        xs, x = [x0], x0
        for _ in range(n):
            x = self.step(x, h, prior)
            xs.append(x)
        return torch.stack(xs, 1)

    def net_calls_per_stride(self):
        return self._calls()

    def _calls(self):
        base = 1 if self.phi_mode == "flow" else 4
        return int(sum(base * i for i in range(1, self.n + 1)))


class AdditiveFirstOrder(nn.Module):
    """Our shipped corrector, as the order-0 control of the same family.

    x -> P_h(x) + h * net(x): one prior call, one network call.  Kept as a
    module with the same interface as MultiProduct so the two differ in exactly
    one thing -- the composition -- and nothing about the training loop.
    """

    def __init__(self, dim, width=64, depth=2, in_scale=None, out_scale=1.0,
                 zero_init=True):
        super().__init__()
        self.net = MLP(dim, dim, width=width, depth=depth, in_scale=in_scale,
                       out_scale=out_scale, zero_init=zero_init)

    def step(self, x, h, prior):
        return prior.step(x, h) + float(h) * self.net(x)

    @torch.no_grad()
    def rollout(self, x0, n, h, prior):
        xs, x = [x0], x0
        for _ in range(n):
            x = self.step(x, h, prior)
            xs.append(x)
        return torch.stack(xs, 1)

    def net_calls_per_stride(self):
        return 1


# ------------------------------------------------------------------ training
def one_step_pairs(Xref, stride=1):
    """(u_in, u_out) pairs one stride apart, exactly ANI's dataset D."""
    return Xref[:, :-stride].reshape(-1, Xref.shape[-1]), \
        Xref[:, stride:].reshape(-1, Xref.shape[-1])


def train_one_step(model, prior, Xref, h, steps=3000, lr=2e-3, batch=512, seed=0,
                   stride=1, log_every=0):
    """ANI's objective: match the one-INTERVAL flow map, nothing else.

    ``stride`` is how many reference samples one training interval spans.  It
    must equal the number of sub-applications of the scheme inside one
    reference interval, otherwise the model is trained on a dt-sized increment
    while being evaluated with an h/dt-times-smaller scheme -- measured as a
    blow-up (additive at 3 substeps went from 2.8e-2 to 1.09 relative error).

    Loss is the *relative* L2 error of the predicted increment, because the
    state magnitude and the increment magnitude differ by orders of magnitude
    here; a plain MSE on the state would be dominated by the part the frozen
    prior already gets right.
    """
    g = torch.Generator().manual_seed(seed)
    X, Y = one_step_pairs(Xref, stride=stride)
    Y = Y - X                      # learn the INCREMENT, not the next state
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for it in range(steps):
        bi = torch.randint(0, len(X), (min(batch, len(X)),), generator=g)
        pred = model.step(X[bi], h, prior) - X[bi]
        loss = ((pred - Y[bi]).pow(2).sum(1).sqrt()
                / Y[bi].pow(2).sum(1).sqrt().clamp_min(1e-12)).mean()
        if not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sch.step()
        if log_every and (it + 1) % log_every == 0:
            print(f"    step {it+1}/{steps} loss {float(loss):.3e}", flush=True)
    return model


@torch.no_grad()
def eval_rollout(model, prior, Xte, h, horizon, nsub=1):
    """Roll out on the reference grid and return rel-L2 over the trajectory.

    ``nsub`` subdivides each reference interval: the scheme advances h/nsub and
    is applied nsub times.  With nsub > 1 the scheme's OWN stride is smaller
    than the data spacing, which is the honest way to spend extra prior calls
    on accuracy at fixed physical time.
    """
    xs = [Xte[:, 0]]
    x = Xte[:, 0]
    hh = h / nsub
    for _ in range(horizon):
        for _ in range(nsub):
            x = model.step(x, hh, prior)
        xs.append(x)
    pred = torch.stack(xs, 1)
    num = (pred[:, 1:] - Xte[:, 1:]).pow(2).sum(-1).sqrt()
    den = Xte[:, 1:].pow(2).sum(-1).sqrt().clamp_min(1e-12)
    return float((num / den).mean())
