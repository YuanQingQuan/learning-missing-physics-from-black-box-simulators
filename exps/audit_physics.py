"""Physical self-consistency audit for every reference field.

Checks, per system:
  A. torch field vs numpy twin used by DOP853 (a mismatch silently poisons
     every teacher-forced defect).
  B. analytic invariants via autograd:
     exp1  E = om^2/2 - G cos(th) conserved by the undamped base;
     exp2  div f = -(2a+1+b) = -3.7;
     exp4  E conserved at damp=0, and dE/dt(damp) - dE/dt(0) <= 0
           (the damping quadratic form 2w1^2+w2^2+2w1w2 cos(d) is PD);
     exp3  Sel'kov fixed point (b, b/(a+b^2)) has zero residual;
     exp6  positive-orthant invariance (boundary fields point inward);
     exp5  gates m_inf, n_inf in (0,1), lambda > 0;
     exp8  FHN fixed point residual.
Writes results/physics_audit.json.  No training, no result mutation.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmech.systems import (G, LS, SELKOV, pend_ref, pend_base, ls_ref, selkov_ref,
                           double_pend_ref, ml_rhs, lv_rhs, fhn_rhs,
                           make_pendulum, make_lorenz_stenflo, make_glycolysis,
                           make_double_pendulum, make_morris_lecar,
                           make_foodchain, make_fhn)

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)
report = {}


def twin_check(name, f_torch, f_np, lo, hi, n=200):
    X = rng.uniform(lo, hi, size=(n, len(lo)))
    a = f_torch(torch.tensor(X)).numpy()
    b = np.stack([f_np(x) for x in X])
    err = float(np.max(np.abs(a - b)))
    report[name + "_twin_maxerr"] = err
    return err


def grad_dot(f, E, X):
    X = X.clone().requires_grad_(True)
    e = E(X).sum()
    gE = torch.autograd.grad(e, X)[0]
    return (gE * f(X)).sum(-1)


X2 = torch.tensor(rng.uniform([-3, -4], [3, 4], size=(500, 2)))
X4 = torch.tensor(rng.uniform([-3, -3, -4, -4], [3, 3, 4, 4], size=(500, 4)))

# --- exp1 -------------------------------------------------------------------
_, _, f_np1 = make_pendulum()
twin_check("exp1", pend_ref, f_np1, [-3, -4], [3, 4])
E1 = lambda s: 0.5 * s[..., 1] ** 2 - G * torch.cos(s[..., 0])
report["exp1_base_dEdt_max"] = float(grad_dot(pend_base, E1, X2).abs().max())

# --- exp2 -------------------------------------------------------------------
_, _, f_np2 = make_lorenz_stenflo()
twin_check("exp2", ls_ref, f_np2, [-20, -20, 0, -10], [20, 20, 50, 10])
X = torch.tensor(rng.uniform([-15, -15, 5, -8], [15, 15, 45, 8], size=(64, 4)),
                 requires_grad=True)
f = ls_ref(X)
div = sum(torch.autograd.grad(f[:, i].sum(), X, retain_graph=True)[0][:, i]
          for i in range(4))
report["exp2_div_mean"] = float(div.mean())
report["exp2_div_theory"] = -(2 * LS["a"] + 1 + LS["b"])
report["exp2_div_maxerr"] = float((div - report["exp2_div_theory"]).abs().max())

# --- exp3 -------------------------------------------------------------------
_, _, f_np3 = make_glycolysis()
twin_check("exp3", selkov_ref, f_np3, [0, 0], [3, 3])
a, b = SELKOV["a"], SELKOV["b"]
fp = torch.tensor([b, b / (a + b * b)])
report["exp3_fixed_point_residual"] = float(selkov_ref(fp).abs().max())
Xb = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
fb = selkov_ref(Xb)
report["exp3_orthant_inward_ok"] = bool(fb[0, 0] >= 0 and fb[1, 1] >= 0)

# --- exp4 -------------------------------------------------------------------
_, _, f_np4 = make_double_pendulum()
twin_check("exp4", lambda s: double_pend_ref(s, 0.15), f_np4,
           [-3, -3, -4, -4], [3, 3, 4, 4])
E4 = lambda s: 0.5 * (2 * s[..., 2] ** 2 + s[..., 3] ** 2
                      + 2 * s[..., 2] * s[..., 3] * torch.cos(s[..., 0] - s[..., 1])) \
    - G * (2 * torch.cos(s[..., 0]) + torch.cos(s[..., 1]))
report["exp4_damp0_dEdt_max"] = float(
    grad_dot(lambda s: double_pend_ref(s, 0.0), E4, X4).abs().max())
damp_power = grad_dot(lambda s: double_pend_ref(s, 0.15), E4, X4) \
    - grad_dot(lambda s: double_pend_ref(s, 0.0), E4, X4)
report["exp4_damping_power_max"] = float(damp_power.max())  # must be <= 0

# --- exp5 -------------------------------------------------------------------
_, _, f_np5 = make_morris_lecar()
twin_check("exp5", ml_rhs, f_np5, [-60, 0], [40, 1])
V = torch.linspace(-100, 60, 1000)
m_inf = 0.5 * (1 + torch.tanh((V + 1.2) / 18.0))
n_inf = 0.5 * (1 + torch.tanh((V - 2.0) / 30.0))
lam = 0.04 * torch.cosh((V - 2.0) / 60.0)
report["exp5_gates_in_01_ok"] = bool((m_inf.min() > 0) and (m_inf.max() < 1)
                                     and (n_inf.min() > 0) and (n_inf.max() < 1)
                                     and (lam.min() > 0))

# --- exp6 -------------------------------------------------------------------
_, _, f_np6 = make_foodchain()
twin_check("exp6", lv_rhs, f_np6, [0, 0, 0], [2, 2, 2])
Xb = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
fb = lv_rhs(Xb)
report["exp6_orthant_inward_ok"] = bool(fb[0, 0] >= 0 and fb[1, 1] >= 0 and fb[2, 2] >= 0)

# --- exp8 -------------------------------------------------------------------
_, _, f_np8 = make_fhn()
twin_check("exp8", fhn_rhs, f_np8, [-2, -0.5], [2, 1.5])
from scipy.optimize import brentq
a, b, eps = 0.75, 0.75, 5.0
vstar = brentq(lambda v: v + a - b * (v - v ** 3 / 3), -3, 3)
fp = torch.tensor([vstar, vstar - vstar ** 3 / 3])
report["exp8_fixed_point_residual"] = float(fhn_rhs(fp).abs().max())

verdict = all([
    all(report[k] < 1e-10 for k in report if k.endswith("twin_maxerr")),
    report["exp1_base_dEdt_max"] < 1e-10,
    report["exp2_div_maxerr"] < 1e-10,
    report["exp3_fixed_point_residual"] < 1e-12,
    report["exp3_orthant_inward_ok"],
    report["exp4_damp0_dEdt_max"] < 1e-10,
    report["exp4_damping_power_max"] <= 0.0,
    report["exp5_gates_in_01_ok"],
    report["exp6_orthant_inward_ok"],
    report["exp8_fixed_point_residual"] < 1e-12,
])
report["ALL_PASS"] = bool(verdict)
with open(os.path.join(ROOT, "results", "physics_audit.json"), "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
