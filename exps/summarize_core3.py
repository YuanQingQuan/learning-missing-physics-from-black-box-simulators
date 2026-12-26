"""Aggregate the three seed-completed core experiments for the paper main table.

Outputs machine-readable summaries next to the raw records:

* ``results/exp8_factorial_3seeds.json`` and ``results/exp8_summary_3seeds.json``
* ``results/exp20_summary_3seeds.json``
* ``results/exp17_summary_3seeds.json``
* ``results/exp21_summary.json`` (when exp21 cells exist)

The script deliberately reports paired comparisons, not just pooled medians:
the factorial claim is about curriculum/coupling effects *within the same
seed and grid*, and the exp20 claim is about schemes at the *same prior-call
budget*.  Pooling across those pairings would answer a weaker question.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics as stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ARMS = ("add_short", "add_long", "alt_short", "alt_long")


def finite(xs):
    return [float(x) for x in xs if x is not None and math.isfinite(float(x))]


def desc(xs):
    v = finite(xs)
    if not v:
        return dict(n=0)
    return dict(n=len(v), median=float(stats.median(v)), mean=float(stats.mean(v)),
                min=float(min(v)), max=float(max(v)),
                q1=float(stats.quantiles(v, n=4)[0]) if len(v) >= 4 else None,
                q3=float(stats.quantiles(v, n=4)[2]) if len(v) >= 4 else None)


def dump(name, payload):
    out = os.path.join(RES, name)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
    print("[summary]", out)
    return out


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------- exp8
def exp8_records():
    recs = []
    legacy = os.path.join(RES, "exp8_factorial_seed0_legacy.json")
    if os.path.exists(legacy):
        old = load_json(legacy)
        # The seed-0 serial file is ordered grid-major, four arms per grid.
        for i, r in enumerate(old):
            r = dict(r)
            r["grid"] = i // 4
            recs.append(r)
    pat = re.compile(r"s(\d+)_g(\d+)_(add_short|add_long|alt_short|alt_long)\.json$")
    for p in sorted(glob.glob(os.path.join(RES, "exp8cells", "*.json"))):
        m = pat.match(os.path.basename(p))
        if not m:
            continue
        seed, grid, arm = int(m.group(1)), int(m.group(2)), m.group(3)
        for r in load_json(p):
            r = dict(r)
            r["grid"] = grid
            if r.get("arm") != arm or int(r.get("seed")) != seed:
                raise ValueError(f"exp8 cell name/content mismatch: {p}")
            recs.append(r)
    # De-duplicate exact logical cells, keeping the first complete record.
    seen = {}
    for r in recs:
        key = (int(r["seed"]), int(r["grid"]), r["arm"])
        seen.setdefault(key, r)
    return list(seen.values())


def summarize_exp8():
    recs = exp8_records()
    if not recs:
        print("[summary] exp8: no records")
        return None
    dump("exp8_factorial_3seeds.json", recs)
    by = {}
    for r in recs:
        by[(int(r["seed"]), int(r["grid"]), r["arm"])] = r

    seeds = sorted({int(r["seed"]) for r in recs})
    grids = sorted({int(r["grid"]) for r in recs})
    complete = [(s, g) for s in seeds for g in grids
                if all((s, g, a) in by for a in ARMS)]

    cur_wins = []
    coup = []
    for s, g in complete:
        row = {"seed": s, "grid": g}
        for cpl in ("add", "alt"):
            sh = by[(s, g, cpl + "_short")]["rel_l2"]
            lo = by[(s, g, cpl + "_long")]["rel_l2"]
            row[cpl] = dict(short=sh, long=lo, ratio=lo / sh, win=lo < sh,
                            improvement=(sh - lo) / sh)
            cur_wins.append((cpl, lo < sh, lo / sh))
        for horizon in ("short", "long"):
            ad = by[(s, g, "add_" + horizon)]["rel_l2"]
            al = by[(s, g, "alt_" + horizon)]["rel_l2"]
            coup.append(dict(seed=s, grid=g, horizon=horizon, additive=ad,
                             alternating=al, ratio=al / ad,
                             alternating_win=al < ad,
                             additive_cost=1, alternating_cost=2))

    per_seed = {}
    for s in seeds:
        cells = [c for c in complete if c[0] == s]
        wins = 0
        total = 0
        for _, g in cells:
            for cpl in ("add", "alt"):
                total += 1
                wins += by[(s, g, cpl + "_long")]["rel_l2"] < by[(s, g, cpl + "_short")]["rel_l2"]
        per_seed[str(s)] = dict(cells=len(cells), curriculum_wins=wins,
                                curriculum_total=total)

    payload = dict(
        n_records=len(recs), seeds=seeds, grids=grids, n_complete_cells=len(complete),
        arm_stats={a: desc([r["rel_l2"] for r in recs if r["arm"] == a]) for a in ARMS},
        curriculum=dict(
            wins=sum(w for _, w, _ in cur_wins), total=len(cur_wins),
            by_coupling={c: dict(wins=sum(w for cc, w, _ in cur_wins if cc == c),
                                 total=sum(1 for cc, _, _ in cur_wins if cc == c),
                                 ratio=desc([rat for cc, _, rat in cur_wins if cc == c]))
                         for c in ("add", "alt")},
            per_seed=per_seed),
        coupling=[dict(horizon=h,
                       alternating_wins=sum(1 for x in coup if x["horizon"] == h and x["alternating_win"]),
                       total=sum(1 for x in coup if x["horizon"] == h),
                       ratio_alt_over_add=desc([x["ratio"] for x in coup if x["horizon"] == h]),
                       rel_improvement_of_alt=desc([(x["additive"] - x["alternating"]) / x["additive"]
                                                    for x in coup if x["horizon"] == h]))
                  for h in ("short", "long")],
        paired_coupling_rows=coup)
    dump("exp8_summary_3seeds.json", payload)
    return payload


# --------------------------------------------------------------------- exp20
def order_of_scheme(name):
    if name.startswith("additive"):
        return 0
    if name.startswith("Psi2"):
        return 2
    if name.startswith("Psi4"):
        return 4
    if name.startswith("Psi6"):
        return 6
    raise ValueError(name)


def summarize_exp20():
    p = os.path.join(RES, "exp20_alternating_3seeds.json")
    if not os.path.exists(p):
        print("[summary] exp20: missing", p)
        return None
    rows = load_json(p)
    seeds = sorted({int(r["seed"]) for r in rows})
    exps = sorted({r["exp"] for r in rows})
    out_rows = []
    scheme_rows = []
    for e in exps:
        for seed in seeds:
            recs = [r for r in rows if r["exp"] == e and int(r["seed"]) == seed]
            add = {int(r["prior_calls"]): r for r in recs if order_of_scheme(r["scheme"]) == 0}
            ship = next((r for r in recs if r["scheme"] == "additive-B1"), None)
            byname = {r["scheme"]: r for r in recs}
            for nm in ("Psi2", "Psi4", "Psi6", "Psi4-field"):
                r = byname.get(nm)
                if not r:
                    continue
                base = add.get(int(r["prior_calls"]))
                row = dict(exp=e, seed=seed, scheme=nm, order=order_of_scheme(nm),
                           prior_calls=int(r["prior_calls"]), net_calls=int(r["net_calls"]),
                           rollout=float(r["rollout"]),
                           budget_additive_rollout=float(base["rollout"]) if base else None,
                           ratio_vs_budget_matched_additive=(float(r["rollout"]) / float(base["rollout"])) if base else None,
                           ratio_vs_shipped_b1=(float(r["rollout"]) / float(ship["rollout"])) if ship else None)
                out_rows.append(row)
                scheme_rows.append(row)

    agg = []
    for e in exps:
        for nm in ("Psi2", "Psi4", "Psi6", "Psi4-field"):
            rs = [r for r in scheme_rows if r["exp"] == e and r["scheme"] == nm]
            if not rs:
                continue
            agg.append(dict(
                exp=e, scheme=nm, prior_calls=rs[0]["prior_calls"], net_calls=rs[0]["net_calls"],
                rollout=desc([r["rollout"] for r in rs]),
                ratio_vs_budget_matched_additive=desc([r["ratio_vs_budget_matched_additive"] for r in rs]),
                wins_vs_budget_matched_additive=sum(r["ratio_vs_budget_matched_additive"] < 1 for r in rs),
                total=len(rs),
                ratio_vs_shipped_b1=desc([r["ratio_vs_shipped_b1"] for r in rs]),
                wins_vs_shipped_b1=sum(r["ratio_vs_shipped_b1"] < 1 for r in rs),
                per_seed_ratios=[dict(seed=r["seed"], ratio=r["ratio_vs_budget_matched_additive"])
                                 for r in sorted(rs, key=lambda z: z["seed"])]))

    mono_exp3 = []
    for seed in seeds:
        vals = []
        for nm in ("Psi2", "Psi4", "Psi6"):
            hit = next((r for r in scheme_rows if r["exp"] == "exp3" and r["seed"] == seed and r["scheme"] == nm), None)
            vals.append(hit["ratio_vs_budget_matched_additive"] if hit else None)
        if all(v is not None for v in vals):
            mono_exp3.append(dict(seed=seed, ratios_psi2_psi4_psi6=vals,
                                  strictly_increasing=vals[0] < vals[1] < vals[2]))

    payload = dict(n_records=len(rows), seeds=seeds, exps=exps,
                   paired_rows=out_rows, aggregate=agg,
                   exp3_monotone_negative_richardson=mono_exp3)
    dump("exp20_summary_3seeds.json", payload)
    return payload


# --------------------------------------------------------------------- exp17
def summarize_exp17():
    p = os.path.join(RES, "exp17.json")
    if not os.path.exists(p):
        p = os.path.join(RES, "exp17_core.json")
    if not os.path.exists(p):
        print("[summary] exp17: missing exp17.json/exp17_core.json")
        return None
    rows = load_json(p)
    seeds = sorted({int(r["seed"]) for r in rows})
    systems = sorted({r["system"] for r in rows})
    summary = dict(n_records=len(rows), seeds=seeds, systems=systems, cells=[])

    for system in systems:
        rs = [r for r in rows if r["system"] == system]
        cell = dict(system=system)
        for W in (2, 4, 8):
            part = [r for r in rs if r["W"] == W and not r["full_obs"] and r["use_alg"]]
            if part:
                cell[f"W{W}"] = dict(
                    rel_obs=desc([r["rel_obs"] for r in part]),
                    rel_base=desc([r["rel_base"] for r in part]),
                    rel_bb=desc([r["rel_bb"] for r in part]),
                    beats_prior_all=all(r["rel_obs"] < r["rel_base"] for r in part),
                    beats_blackbox_all=all(r["rel_obs"] < r["rel_bb"] for r in part),
                    gain_vs_prior=desc([r["rel_base"] / r["rel_obs"] for r in part]),
                    gain_vs_blackbox=desc([r["rel_bb"] / r["rel_obs"] for r in part]),
                    per_seed=[dict(seed=r["seed"], rel_obs=r["rel_obs"], rel_base=r["rel_base"],
                                   rel_bb=r["rel_bb"], rel_hidden=r["rel_hidden"])
                              for r in sorted(part, key=lambda z: z["seed"])])
        full = [r for r in rs if r["full_obs"]]
        if full:
            cell["full_obs_upper"] = dict(rel_obs=desc([r["rel_obs"] for r in full]),
                                          per_seed=[dict(seed=r["seed"], rel_obs=r["rel_obs"])
                                                    for r in sorted(full, key=lambda z: z["seed"])])
        aa = [r for r in rs if r["W"] == 4 and not r["full_obs"] and r["use_alg"]]
        na = [r for r in rs if r["W"] == 4 and not r["full_obs"] and not r["use_alg"]]
        pairs = []
        for r0 in aa:
            r1 = next((x for x in na if x["seed"] == r0["seed"]), None)
            if r1:
                pairs.append(dict(seed=r0["seed"], with_alg=r0["rel_obs"],
                                  without_alg=r1["rel_obs"],
                                  ratio_noalg_over_alg=r1["rel_obs"] / r0["rel_obs"]))
        if pairs:
            cell["no_algebraic_warm_start_ablation"] = dict(
                pairs=pairs, ratio_noalg_over_alg=desc([p["ratio_noalg_over_alg"] for p in pairs]),
                noalg_worse_all=all(p["ratio_noalg_over_alg"] > 1 for p in pairs))
        summary["cells"].append(cell)
    dump("exp17_summary_3seeds.json", summary)
    return summary


# --------------------------------------------------------------------- exp21
def summarize_exp21():
    p = os.path.join(RES, "exp21_grad_through.json")
    if not os.path.exists(p):
        print("[summary] exp21: missing", p)
        return None
    rows = load_json(p)
    out = dict(n_records=len(rows), systems=[])
    for system in sorted({r["system"] for r in rows}):
        rs = [r for r in rows if r["system"] == system]
        cell = dict(system=system)
        for grad in (False, True):
            part = [r for r in rs if bool(r["grad_through"]) == grad]
            cell["intrusive_grad" if grad else "blackbox_oracle"] = desc([r["rel_l2"] for r in part])
        pairs = []
        for r0 in rs:
            if r0["grad_through"]:
                continue
            r1 = next((x for x in rs if x["seed"] == r0["seed"] and x["grad_through"]), None)
            if r1:
                pairs.append(dict(seed=r0["seed"], blackbox=r0["rel_l2"],
                                  intrusive=r1["rel_l2"],
                                  ratio_blackbox_over_intrusive=r0["rel_l2"] / r1["rel_l2"],
                                  blackbox_within_1p25x=r0["rel_l2"] <= 1.25 * r1["rel_l2"]))
        cell["paired"] = pairs
        if pairs:
            cell["ratio_blackbox_over_intrusive"] = desc([p["ratio_blackbox_over_intrusive"] for p in pairs])
        out["systems"].append(cell)
    dump("exp21_summary.json", out)
    return out


def main():
    summarize_exp8()
    summarize_exp20()
    summarize_exp17()
    summarize_exp21()


if __name__ == "__main__":
    main()
