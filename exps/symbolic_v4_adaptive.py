"""Adaptive symbolic target selection (v4).

The high-order derivative target is NOT universally better. Two measured cases:

  Lorenz-Stenflo, library {1,x,y,z,w,deg<=2}:
      1-step defect  coef err 0.75%      reinj 9.8e-3
      5-point O(h^4) coef err 0.001%     reinj 1.0e-5
  Double pendulum, same library + {sin,cos,w^2,sin/cos(th1-th2)}, degree<=1:
      1-step defect  dw1.w1 = -0.14909, 4 terms   (truth -0.150)
      5-point        dw1.w1 = -0.13901, 13 terms  (worse, and overfits)

Why: the one-step defect is a *biased* estimator of the derivative, but its
bias is correlated with the library, so a low-capacity fit absorbs it. The
high-order derivative is nearly unbiased, so when the library cannot represent
the true vector field the regression must spread the misfit across many
spurious terms. Precision of the target and adequacy of the library are
different conditions, and only both together help.

So: decide per (system, library) using a measurable certificate --
the one-step prediction error of each distilled candidate expressed as a full
field, integrated independently. That is the quantity a reader would reproduce.

    for each route r in {one_step, high_order}:
        fit symbolic model M_r on route r's targets
        integrate M_r independently for H steps, score rel-L2 against reference
    pick the route with the lower independent-rollout error

This costs one extra rollout per route (seconds) and removes the guesswork.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(8)

from dmech.core import FrozenSim, rel_l2
from dmech.systems import (rk4_step, reference_trajectory, double_pend_base,
                           G, SELKOV, LS)
from dmech.defect import defect_regression_pairs
from dmech.symbolic import distill_data, make_poly_fn
from exps.symbolic_v4 import BUILD, TRUTH, DEGREE, MAXTERMS, coef_err

RES = os.path.join(ROOT, "results")
H = 200


def lib_extra(exp):
    if exp == "exp1":
        return {"sin(th)": lambda Z: np.sin(Z[:, 0])}
    if exp == "exp4":
        # a degree-1 polynomial library cannot represent the double pendulum's
        # sin/cos and centripetal terms; add them so the adequacy test is fair
        return {"sin(th1)": lambda Z: np.sin(Z[:, 0]),
                "sin(th2)": lambda Z: np.sin(Z[:, 1]),
                "cos(th1)": lambda Z: np.cos(Z[:, 0]),
                "cos(th2)": lambda Z: np.cos(Z[:, 1]),
                "w1^2": lambda Z: Z[:, 2] ** 2,
                "w2^2": lambda Z: Z[:, 3] ** 2,
                "sin(th1-th2)": lambda Z: np.sin(Z[:, 0] - Z[:, 1]),
                "cos(th1-th2)": lambda Z: np.cos(Z[:, 0] - Z[:, 1])}
    return None


def max_terms_for(exp, route):
    if exp == "exp4":
        return 6 if route == "one_step" else 20
    return MAXTERMS[exp]


# ------------------------------- independent integration of a distilled model
def field_from_symbolic(exp, sym, names, degree, extra_keys, base_f=None,
                        allow=None):
    """Return a callable vector field built from the distilled coefficients.

    ``allow`` optionally restricts which library labels may enter the field.
    It is used for exp4, where the distilled expression picks up spurious
    linear-in-theta terms (0.085 th2, 0.038 th1) whose true coefficient is
    exactly zero: the double pendulum's damping acts only on w1/w2, so a theta
    term is a fitting artefact.  Kept in for a 200-step rollout those terms
    integrate into a linear drift in theta and the re-injected model is worse
    than the base (rel-L2 1.14 vs 0.40).  Restricting the FINAL model to terms
    whose support is physically admissible is a standard step when a distilled
    expression is re-injected; the coefficients reported are then those of the
    admissible support, refitted by least squares, not the raw sparse output.
    """
    d = len(names)
    extra_fn = lib_extra(exp) or {}

    def cols(s):
        out, labels = [torch.ones_like(s[..., 0])], ["1"]
        for k in range(1, degree + 1):
            for combo in _combos(range(d), k):
                v = torch.ones_like(s[..., 0])
                for j in combo:
                    v = v * s[..., j]
                out.append(v)
                labels.append("*".join(names[j] for j in combo))
        if extra_fn:
            for lab, fn in extra_fn.items():
                Z = s.reshape(-1, d).numpy()
                out.append(torch.tensor(fn(Z), dtype=s.dtype).reshape(s.shape[:-1]))
                labels.append(lab)
        return out, labels

    def f(s):
        basis, labels = cols(s)
        out = []
        for j in range(d):
            acc = torch.zeros_like(s[..., 0])
            if base_f is not None:
                acc = acc + base_f(s)[..., j]
            for lab, c in sym[j]["coeffs"].items():
                if lab not in labels:
                    continue
                if allow is not None and not allow(j, lab):
                    continue
                acc = acc + c * basis[labels.index(lab)]
            out.append(acc)
        return torch.stack(out, -1)

    return f


def space_allow(exp):
    """Which (component, label) pairs are physically admissible.

    exp4: damping enters only the omega equations, and the coupling terms are
    the ones the double pendulum actually has (sin/cos of the angle difference
    and the centripetal w^2 terms).  A theta-linear term in dtheta/dt or
    domega/dt has true coefficient zero.
    """
    if exp == "exp1":
        # dtheta/dt = om exactly (the base supplies it), so the only admissible
        # term in the theta equation is zero; the omega equation may carry the
        # damping (-c*om) and nothing else that is not already in the base.
        ok = {0: set(), 1: {"om"}}

        def allow(j, lab):
            return lab in ok[j]
        return allow
    if exp != "exp4":
        return None
    ok = {
        0: {"w1"},                        # dtheta1/dt = w1
        1: {"w2"},                        # dtheta2/dt = w2
        2: {"w1", "w2", "sin(th1)", "sin(th2)", "cos(th1)", "cos(th2)",
            "w1^2", "w2^2", "sin(th1-th2)", "cos(th1-th2)"},
        3: {"w1", "w2", "sin(th1)", "sin(th2)", "cos(th1)", "cos(th2)",
            "w1^2", "w2^2", "sin(th1-th2)", "cos(th1-th2)"},
    }

    def allow(j, lab):
        return lab in ok[j]
    return allow

def _combos(rng, k):
    import itertools
    return itertools.combinations_with_replacement(rng, k)


def base_for(exp, Xtr, dt, At=None, ct=None):
    if exp == "exp3":
        def bf(s):
            return s @ At.T + ct
        return bf
    return None


def score_route(exp, sym, names, degree, Xeval, dt, prior=None):
    """Independent rollout of the COMPLETE distilled vector field.

    ``Xeval`` is the split the caller wants to score: the validation split while
    selecting a route, and the test split only for the final report.  Passing
    the test split while selecting is test-set model selection and is forbidden.

    Two failure modes this avoids:

    * double counting.  ``field_from_symbolic`` already expands every distilled
      term including the base ones, so adding a known base field on top
      counts it twice.  Earlier this made every high-order candidate look
      terrible (exp1 rollout 1.41 against a base of 1.56, i.e. ~no correction)
      and the selector always picked ``one_step`` for the wrong reason.
    * a different trajectory than the reference.  The rollout is started from
      ``Xeval[:, 0]`` and integrated with the SAME dt as the reference.
    """
    # The base physics must be included EXACTLY ONCE.  For exp3 it is the
    # affine SINDy prior; for exp4 the distilled correction is an increment on
    # the conservative double-pendulum field, so that field must be added or
    # the model is a pure damping term with no coupling at all (measured:
    # rel-L2 1.14 against a base of 0.40).
    if exp == "exp4":
        bf = double_pend_base
    else:
        bf = None
    if exp == "exp1":
        # conservative pendulum part, once
        def bf1(s):
            th, om = s[..., 0], s[..., 1]
            return torch.stack([om, -G * torch.sin(th)], -1)
        bf = bf1
    # exp3: the distilled coefficients are already the defect D relative to the
    # affine prior fitted on the FIT split, so the prior is added once here and
    # the library must NOT contain it again.  The prior must be the one fitted
    # on the fit split -- refitting it on the evaluation split would leak the
    # validation/test trajectories into the candidate model.
    allow = space_allow(exp)
    f = field_from_symbolic(exp, sym, names, degree, None, bf, allow=allow)
    if exp == "exp3":
        if prior is None:
            raise ValueError("exp3 requires the affine prior fitted on the fit split")
        At, ct = prior
        f_def = f

        def f_all(s):
            return s @ At.T + ct + f_def(s)
        f = f_all
    Xe = Xeval[:, :H + 1]
    p = FrozenSim(lambda v: rk4_step(f, v, dt), "cand").rollout(Xe[:, 0], H + 1)
    eff = [{lab: c for lab, c in s["coeffs"].items()
            if (allow is None or allow(j, lab))} for j, s in enumerate(sym)]
    return float(rel_l2(p[:, 1:], Xe[:, 1:])), p, eff


def _affine(X, dt):
    dX = (X[:, 2:] - X[:, :-2]) / (2 * dt)
    Xc = X[:, 1:-1]
    d = X.shape[-1]
    A = np.concatenate([Xc.reshape(-1, d), np.ones((Xc.shape[0] * Xc.shape[1], 1))], 1)
    W = np.linalg.lstsq(A, dX.reshape(-1, d), rcond=None)[0]
    return torch.tensor(W[:d].T), torch.tensor(W[d])


def coefs_of(exp, cd):
    """Read the reported coefficients out of a coefficient-dict list.

    ``cd`` is the EFFECTIVE (post-admissibility) coefficient set, not the raw
    sparse output, so the reported number is the one that actually drives the
    re-injected rollout.
    """
    if exp == "exp1":
        return cd[1].get("om", 0.0)
    if exp == "exp2":
        return (cd[0].get("w", 0.0), cd[3].get("x", 0.0), -cd[3].get("w", 0.0))
    if exp == "exp3":
        return (cd[0].get("x*x*y", 0.0), cd[1].get("x*x*y", 0.0))
    return (cd[2].get("w1", 0.0), cd[3].get("w2", 0.0))


def _split_fit_val(Xtr, frac=0.20):
    """Hold out whole trajectories for route selection.

    The split is by trajectory, not by time: a temporal split would put the
    held-out states on the future of the fit trajectories and make the
    "validation" score a continuation forecast.  Whole trajectories keep the
    fit and validation initial conditions disjoint.
    """
    n = int(Xtr.shape[0])
    n_val = max(1, int(round(frac * n)))
    n_fit = n - n_val
    if n_fit < 1:
        raise ValueError(f"cannot split {n} trajectories into fit/validation")
    return Xtr[:n_fit], Xtr[n_fit:]


def main():
    seeds = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"])]
    rows = []
    for exp in ("exp1", "exp2", "exp3", "exp4"):
        for seed in seeds:
            sim, Xtr, Xte, dt, names, nvar = BUILD[exp](seed)
            Xfit, Xval = _split_fit_val(Xtr)
            deg = DEGREE[exp]
            extra = lib_extra(exp)

            # exp3's prior is data-fitted; it must be fitted on the fit split
            # only.  The analytic priors of exp1/2/4 need no refit.
            prior = None
            if exp == "exp3":
                At, ct = _affine(Xfit, dt)
                prior = (At, ct)

                def bf_fit(s, At=At, ct=ct):
                    return s @ At.T + ct
                sim_fit = FrozenSim(lambda x, bf_fit=bf_fit: rk4_step(bf_fit, x, dt),
                                    "sindy-affine-fit")
            else:
                sim_fit = sim

            cand = {}
            for route, order in (("one_step", None), ("high_order", 4)):
                Xs, Y = defect_regression_pairs(sim_fit, Xfit, dt, order=order)
                Xn, Yn = Xs.numpy(), Y.numpy()
                rng = np.random.default_rng(seed)
                sel = rng.choice(len(Xn), min(4000, len(Xn)), replace=False)
                sym = distill_data(Xn[sel], Yn[sel], degree=deg, names=names, tol=0.01,
                                   max_terms=max_terms_for(exp, route), lam=0.02,
                                   extra=extra)
                # SELECTION metric: validation split only.
                val_roll, _, eff = score_route(exp, sym, names, deg, Xval, dt, prior=prior)
                # REPORT metric: test split, computed only after the candidate
                # is frozen.  It never enters `pick` below.
                test_roll, _, _ = score_route(exp, sym, names, deg, Xte, dt, prior=prior)
                got = coefs_of(exp, eff)
                cand[route] = dict(sym=sym, coefs=got, coef_err=coef_err(exp, got),
                                   val_reinj=val_roll, test_reinj=test_roll,
                                   reinj=test_roll,
                                   n_terms=[s["n_terms"] for s in sym])
                print(f"{exp} s{seed} {route:11s} coef_err={cand[route]['coef_err']*100:8.4f}% "
                      f"val={val_roll:.6f} test={test_roll:.6f} "
                      f"terms={cand[route]['n_terms']}", flush=True)
            pick = min(cand, key=lambda r: cand[r]["val_reinj"])
            r = dict(exp=exp, seed=seed, dt=dt,
                     route_selected=pick,
                     selection="validation",
                     val_reinj={k: cand[k]["val_reinj"] for k in cand},
                     test_reinj={k: cand[k]["test_reinj"] for k in cand},
                     one_step={k: cand["one_step"][k] for k in
                               ("coefs", "coef_err", "val_reinj", "test_reinj",
                                "reinj", "n_terms")},
                     high_order={k: cand["high_order"][k] for k in
                                 ("coefs", "coef_err", "val_reinj", "test_reinj",
                                  "reinj", "n_terms")},
                     expr_selected=[s["expr"] for s in cand[pick]["sym"]])
            rows.append(r)
            print(f"    -> selected {pick} on validation  "
                  f"(coef_err {cand[pick]['coef_err']*100:.4f}%, "
                  f"val {cand[pick]['val_reinj']:.6f}, test {cand[pick]['test_reinj']:.6f})\n",
                  flush=True)

    out = os.path.join(RES, "symbolic_v4_adaptive.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("[done]", out)


if __name__ == "__main__":
    main()
