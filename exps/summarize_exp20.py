"""Summarise exp20: is the alternating multi-product family worth its cost?

The raw table in results/exp20_alternating.json has one row per (system, scheme).
Reading it correctly requires two comparisons that must NOT be conflated:

  A. vs the ADDITIVE scheme at the SAME prior budget.
     This is the question "is extrapolation a better use of prior calls than
     taking smaller steps?"  It is the only question that decides whether ANI's
     composition is earning its cost, because an additive scheme can always
     buy accuracy by substepping.

  B. vs OUR SHIPPED scheme at its own budget (1 prior / 1 net).
     This is the question a user asks: "should I switch, and what does it cost?"

A scheme can win A and still lose B, or vice versa, and reporting only one of
them would be misleading in opposite directions.

Both are reported, with the caveat that this is ONE seed per cell and the
one-step objective has no curriculum, so the absolute numbers are not
comparable to the exp1-exp4 long-rollout curricula in REPORT.md.

Run: python exps/summarize_exp20.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def order_of(name):
    """Order implied by a scheme name.

    Records recovered from a run log do not carry the ``order`` field (it was
    added to the writer later), so derive it from the name rather than trusting
    a possibly-absent key.  Getting this wrong would silently put a Psi row in
    the additive budget map and corrupt every ratio.
    """
    if name.startswith("additive"):
        return 0
    if name.startswith("Psi2"):
        return 2
    if name.startswith("Psi4"):
        return 4
    if name.startswith("Psi6"):
        return 6
    raise ValueError(name)


def main():
    with open(os.path.join(RES, "exp20_alternating.json"), encoding="utf-8") as f:
        rows = json.load(f)
    for r in rows:
        r["order"] = order_of(r["scheme"])
    exps = sorted({r["exp"] for r in rows})
    print(f"{len(rows)} records over {exps}\n")

    # ---- A: budget-matched comparison --------------------------------------
    print("A. vs ADDITIVE at the same prior-call budget  (ratio < 1 = alternating wins)")
    print(f"{'system':8s} {'budget':>7s} {'additive':>10s} {'Psi2':>10s} {'Psi4':>10s} "
          f"{'Psi6':>10s} {'Psi4f':>10s}")
    verdict_a = {}
    for e in exps:
        recs = [r for r in rows if r["exp"] == e]
        add = {r["prior_calls"]: r["rollout"] for r in recs if r["order"] == 0}
        by = {r["scheme"]: r for r in recs}
        for pc in sorted(add):
            cells = []
            for nm in ("Psi2", "Psi4", "Psi6", "Psi4-field"):
                r = by.get(nm)
                if r and r["prior_calls"] == pc:
                    cells.append(r["rollout"] / add[pc])
                else:
                    cells.append(float("nan"))
            verdict_a[(e, pc)] = cells
            print(f"{e:8s} {pc:7d} {add[pc]:10.3e} " +
                  " ".join(f"{c:10.3f}" for c in cells))

    # ---- B: vs the shipped 1/1 scheme --------------------------------------
    print("\nB. vs OUR SHIPPED scheme at 1 prior / 1 net  (ratio < 1 = switch is worth it)")
    print(f"{'system':8s} {'shipped':>10s} {'best alt':>10s} {'scheme':>10s} "
          f"{'ratio':>7s} {'x prior':>8s} {'x net':>7s}")
    for e in exps:
        recs = [r for r in rows if r["exp"] == e]
        ship = [r for r in recs if r["prior_calls"] == 1 and r["order"] == 0][0]
        alts = [r for r in recs if r["order"] != 0]
        if not alts:
            continue
        b = min(alts, key=lambda r: r["rollout"])
        print(f"{e:8s} {ship['rollout']:10.3e} {b['rollout']:10.3e} {b['scheme']:>10s} "
              f"{b['rollout']/ship['rollout']:7.3f} "
              f"{b['prior_calls']/ship['prior_calls']:8.1f} "
              f"{b['net_calls']/ship['net_calls']:7.1f}")

    # ---- verdict ----------------------------------------------------------
    print("\nVERDICT")
    wins2 = sum(1 for (e, pc), c in verdict_a.items() if c[0] == c[0] and c[0] < 1.0)
    tot2 = sum(1 for (e, pc), c in verdict_a.items() if c[0] == c[0])
    wins4 = sum(1 for (e, pc), c in verdict_a.items() if c[1] == c[1] and c[1] < 1.0)
    tot4 = sum(1 for (e, pc), c in verdict_a.items() if c[1] == c[1])
    wins6 = sum(1 for (e, pc), c in verdict_a.items() if c[2] == c[2] and c[2] < 1.0)
    tot6 = sum(1 for (e, pc), c in verdict_a.items() if c[2] == c[2])
    print(f"  Psi2 beat budget-matched additive in {wins2}/{tot2} cells")
    print(f"  Psi4 beat budget-matched additive in {wins4}/{tot4} cells")
    print(f"  Psi6 beat budget-matched additive in {wins6}/{tot6} cells")
    print("  NOTE one seed per cell; a 1-2 cell margin is not a reliable sign.")
    out = os.path.join(RES, "exp20_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(
            cells=[dict(exp=e, budget=pc, ratio_psi2=c[0], ratio_psi4=c[1],
                        ratio_psi6=c[2], ratio_psi4_field=c[3])
                   for (e, pc), c in verdict_a.items()],
            wins=dict(psi2=[wins2, tot2], psi4=[wins4, tot4], psi6=[wins6, tot6])),
            f, ensure_ascii=False, indent=1)
    print("\n[done]", out)


if __name__ == "__main__":
    main()
