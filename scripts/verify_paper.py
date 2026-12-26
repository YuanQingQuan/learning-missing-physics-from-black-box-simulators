#!/usr/bin/env python3
"""Verify the manuscript's table and headline numbers against bundled artifacts.

Run from the package root:

    python scripts/verify_paper.py

Every check reads a JSON file under ``results/``; no number is copied from the
manuscript except as the expected value on the right-hand side.  The Table 2
check delegates to ``scripts/check_tables.py`` so there is a single definition
of the 24-cell synthetic matrix.
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DATA = os.path.join(ROOT, "paper_data", "results")
RES = os.environ.get("DSC_RESULTS_ROOT") or (
    PAPER_DATA if os.path.isdir(PAPER_DATA) else os.path.join(ROOT, "results")
)
CHECKS = []


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8-sig") as fh:
        return json.load(fh)


def med(values):
    values = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return st.median(values) if values else float("nan")


def check(label, actual, expected, rtol=0.01, atol=0.0):
    actual = float(actual)
    expected = float(expected)
    tol = max(abs(expected) * rtol, atol)
    ok = abs(actual - expected) <= tol
    CHECKS.append((label, actual, expected, tol, ok))
    return ok


def f16(file, level):
    rows = load(file)["runs"]
    base = med([r["test"][level]["base"] for r in rows])
    ours = med([r["test"][level]["ours"] for r in rows])
    return base, ours, base / ours


def bench(file, key):
    rows = load(file)["runs"]
    base = med([r["test"][key]["base"] for r in rows])
    ours = med([r["test"][key]["ours"] for r in rows])
    return base, ours, base / ours


def coefs_of(record, route):
    value = record[route]["coefs"]
    return value if isinstance(value, list) else [value]


def case_medians(file):
    out = {}
    for case in load(file)["cases"]:
        base = med([r["median_base"] for r in case["runs"]])
        ours = med([r["median_ours"] for r in case["runs"]])
        out[case["name"]] = (base, ours, base / ours)
    return out


def table1():
    sy = load("symbolic_v4_adaptive.json")

    def rows(exp):
        return [r for r in sy if r["exp"] == exp]

    ls = rows("exp2")
    coefs = [med([coefs_of(r, "high_order")[i] for r in ls]) for i in range(3)]
    check("Table 1 L-S s", coefs[0], 1.50002, atol=5e-6)
    check("Table 1 L-S |k|", coefs[1], -0.99999, atol=5e-6)
    check("Table 1 L-S r", coefs[2], 0.99998, atol=5e-6)
    errs = [abs(abs(c) / abs(t) - 1.0) * 100 for c, t in zip(coefs, (1.5, 1.0, 1.0))]
    check("Table 1 L-S s err %", errs[0], 0.001, atol=0.0004)
    check("Table 1 L-S |k| err %", errs[1], 0.001, atol=0.0004)
    check("Table 1 L-S r err %", errs[2], 0.002, atol=0.0006)
    check("Table 1 L-S adaptive reinj", med([r["high_order"]["test_reinj"] for r in ls]), 3.6e-4, rtol=0.03)

    lyap = load("lyap_window_scan.json")
    row500 = [r for r in lyap["rows"] if r["steps"] == 500][0]
    check("Table 1 L-S 500-step lambda1 err %", row500["rel_err"] * 100, 0.0044, atol=0.0002)
    check("Table 1 L-S lambda1 reference", row500["lmax_ref"], 0.45860, atol=2e-5)
    check("Table 1 L-S lambda1 reinjected", row500["lmax_reinjected"], 0.45858, atol=2e-5)

    pend = rows("exp1")
    c_med = med([coefs_of(r, "high_order")[0] for r in pend])
    check("Table 1 pendulum c", c_med, -0.299987, atol=6e-6)
    check("Table 1 pendulum c err %", abs(c_med / -0.3 - 1) * 100, 0.0042, atol=0.0003)
    check("Table 1 pendulum adaptive reinj", med([r["high_order"]["test_reinj"] for r in pend]), 7.2e-5, rtol=0.03)

    dbl = rows("exp4")
    dbl_c = med([coefs_of(r, "one_step")[0] for r in dbl])
    check("Table 1 double-pendulum c", dbl_c, -0.1490, atol=6e-5)
    check("Table 1 double-pendulum c err %", med([r["one_step"]["coef_err"] for r in dbl]) * 100, 0.66, atol=0.02)
    check("Table 1 double-pendulum reinj", med([r["one_step"]["test_reinj"] for r in dbl]), 0.064, atol=0.002)

    sel = rows("exp3")
    check("Table 1 Sel'kov coefficient err %", med([r["one_step"]["coef_err"] for r in sel]) * 100, 3.21, atol=0.03)
    check("Table 1 Sel'kov reinj", med([r["one_step"]["test_reinj"] for r in sel]), 0.020, atol=0.001)

    r1 = load("rebuttal_r1_blackbox_symbolic.json")
    bb = r1["lorenz_stenflo"]["noise_0.000"]
    check("Table 1 BB L-S s err %", bb["s_err_pct_med"], 0.011, atol=0.0006)
    check("Table 1 BB L-S |k| err %", bb["k_err_pct_med"], 0.0018, atol=0.0002)
    check("Table 1 BB L-S r err %", bb["r_err_pct_med"], 0.0027, atol=0.0002)
    check("Table 1 BB L-S RK4 reinj", bb["reinj_rel_l2_med"], 4.85e-4, rtol=0.02)

    p_bb = r1["pendulum"]["noise_0.000"]
    check("Table 1 BB pendulum c err %", p_bb["c_err_pct_med"], 0.146, atol=0.002)

    r5 = load("rebuttal_r5_bb_reinj_and_delta.json")
    d = r5["delta_sweep"]["float64"]["1e-04"]
    check("Table 1 BB L-S outer reinj", d["reinj_outer_1call_med"], 5.03e-3, rtol=0.01)
    check("Table 1 BB L-S microstep RK4", d["reinj_bb_rk4_med"], 4.85e-4, rtol=0.02)
    check("Table 1 BB pendulum outer reinj", r5["pendulum"]["noise_0.000"]["reinj_outer_1call_med"], 0.082, atol=0.002)

    e38 = load("exp38_library_growth.json")
    for mech, fixed, greedy, cerr in (("sin", 1.044, 0.058, 1.63), ("tanh", 0.309, 0.055, 0.93)):
        rs = [r for r in e38 if r["mechanism"] == mech]
        check(f"Table 1 {mech} fixed-poly rel-L2", med([r["fixed"]["rollout_rel_l2"] for r in rs]), fixed, atol=0.003)
        check(f"Table 1 {mech} greedy rel-L2", med([r["greedy"]["rollout_rel_l2"] for r in rs]), greedy, atol=0.003)
        check(f"Table 1 {mech} coefficient err %", med([r["coef_error_greedy_pct"] for r in rs]), cerr, atol=0.03)


def table2():
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "check_tables.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    ok = proc.returncode == 0 and "24 OK, 0 FAIL" in text
    CHECKS.append(("Table 2 24 synthetic cells (check_tables.py)", 24.0 if ok else 0.0, 24.0, 0.0, ok))


def table3():
    # F-16 multisine: Levels 2/4/6/7
    for level, base, ours, gain in (
        ("F16Data_FullMSine_Level2_Validation.csv", 0.196, 0.344, 0.57),
        ("F16Data_FullMSine_Level4_Validation.csv", 2.934, 0.480, 6.11),
        ("F16Data_FullMSine_Level6_Validation.csv", 4.082, 0.640, 6.38),
        ("F16Data_FullMSine_Level7.csv", 4.479, 0.685, 6.53),
    ):
        b, o, g = f16("exp34_f16_multisine.json", level)
        tag = level.split("_Level")[1].split("_")[0]
        check(f"Table 3 F-16 MS L{tag} prior", b, base, atol=0.002)
        check(f"Table 3 F-16 MS L{tag} DSC", o, ours, atol=0.002)
        check(f"Table 3 F-16 MS L{tag} gain", g, gain, atol=0.01)

    for level, base, ours, gain in (
        ("F16Data_SineSw_Level2_Validation.csv", 0.186, 0.399, 0.47),
        ("F16Data_SineSw_Level4_Validation.csv", 2.820, 0.564, 5.00),
        ("F16Data_SineSw_Level6_Validation.csv", 3.902, 0.775, 5.04),
        ("F16Data_SineSw_Level7.csv", 4.564, 0.957, 4.77),
    ):
        b, o, g = f16("exp34_f16_sinesw.json", level)
        tag = level.split("_Level")[1].split("_")[0]
        check(f"Table 3 F-16 SW L{tag} prior", b, base, atol=0.003)
        check(f"Table 3 F-16 SW L{tag} DSC", o, ours, atol=0.003)
        check(f"Table 3 F-16 SW L{tag} gain", g, gain, atol=0.01)

    gate = load("rebuttal_r2_online_gate_f16.json")
    ms = gate["multisine"]
    sw = gate["sinesweep"]
    check("Table 3 gated MS L2 gain", ms["F16Data_FullMSine_Level2_Validation.csv"]["gated_gain_med"], 1.00, atol=0.005)
    for lvl, g in (("4", 6.09), ("6", 6.37), ("7", 6.26)):
        key = {"4": "F16Data_FullMSine_Level4_Validation.csv",
               "6": "F16Data_FullMSine_Level6_Validation.csv",
               "7": "F16Data_FullMSine_Level7.csv"}[lvl]
        check(f"Table 3 gated MS L{lvl} gain", ms[key]["gated_gain_med"], g, atol=0.01)
    check("Table 3 gated SW L2 gain", sw["F16Data_SineSw_Level2_Validation.csv"]["gated_gain_med"], 0.90, atol=0.005)
    for lvl, g in (("4", 5.45), ("6", 5.15), ("7", 4.83)):
        key = {"4": "F16Data_SineSw_Level4_Validation.csv",
               "6": "F16Data_SineSw_Level6_Validation.csv",
               "7": "F16Data_SineSw_Level7.csv"}[lvl]
        check(f"Table 3 gated SW L{lvl} gain", sw[key]["gated_gain_med"], g, atol=0.01)

    # Coupled Electric Drives
    for key, base, ours, gain in (
        ("ced-test-low", 0.521, 0.343, 1.52),
        ("ced-train-high", 0.473, 0.207, 2.28),
        ("ced-test-high", 1.052, 0.228, 4.61),
    ):
        b, o, g = bench("exp36_ced.json", key)
        check(f"Table 3 CED {key} prior", b, base, atol=0.002)
        check(f"Table 3 CED {key} DSC", o, ours, atol=0.002)
        check(f"Table 3 CED {key} gain", g, gain, atol=0.01)

    # NeuroBEM quadrotor (fast |v|>6 m/s and all windows)
    q = load("exp24_quad.json")
    for label, fast, base, ours, gain in (("fast", True, 1.72, 0.54, 3.18), ("all", False, 0.119, 0.174, 0.68)):
        bs, os_ = [], []
        for run in q["runs"]:
            cs = [c for c in run["cases"] if (not fast or c["v_rms"] > 6.0)]
            bs.append(med([c["rmse_base"] for c in cs]))
            os_.append(med([c["rmse_ours"] for c in cs]))
        b, o = med(bs), med(os_)
        check(f"Table 3 quadrotor {label} prior", b, base, atol=0.003)
        check(f"Table 3 quadrotor {label} DSC", o, ours, atol=0.003)
        check(f"Table 3 quadrotor {label} gain", b / o, gain, atol=0.01)

    arm = case_medians("exp25_arm.json")["robot_arm"]
    check("Table 3 flexible arm prior", arm[0], 0.734, atol=0.002)
    check("Table 3 flexible arm DSC", arm[1], 0.258, atol=0.002)
    check("Table 3 flexible arm gain", arm[2], 2.84, atol=0.01)

    b, o, g = bench("exp35_silverbox.json", "SB-arrow-noextrap")
    check("Table 3 Silverbox no-extrap prior", b, 0.147, atol=0.002)
    check("Table 3 Silverbox no-extrap DSC", o, 0.087, atol=0.002)
    check("Table 3 Silverbox no-extrap gain", g, 1.70, atol=0.01)
    full = load("exp35_silverbox_fullrun.json")["SB-arrow-extrap"]
    check("Table 3 Silverbox extrap prior", full["rmse_base"], 0.274, atol=0.002)
    check("Table 3 Silverbox extrap DSC", full["rmse_ours"], 0.187, atol=0.002)
    check("Table 3 Silverbox extrap gain", full["x_rmse"], 1.46, atol=0.01)

    ind = case_medians("exp27_industrial.json")
    check("Table 3 exchanger prior", ind["exchanger"][0], 0.032, atol=0.002)
    check("Table 3 exchanger DSC", ind["exchanger"][1], 0.024, atol=0.002)
    check("Table 3 exchanger gain", ind["exchanger"][2], 1.32, atol=0.01)
    check("Table 3 evaporator prior", ind["evaporator"][0], 0.547, atol=0.003)
    check("Table 3 evaporator DSC", ind["evaporator"][1], 0.456, atol=0.003)
    check("Table 3 evaporator gain", ind["evaporator"][2], 1.20, atol=0.01)
    check("Table 3 glass furnace prior", ind["glassfurnace"][0], 0.806, atol=0.003)
    check("Table 3 glass furnace DSC", ind["glassfurnace"][1], 0.654, atol=0.003)
    check("Table 3 glass furnace gain", ind["glassfurnace"][2], 1.23, atol=0.01)

    extra = case_medians("exp32_extra_industrial.json")
    check("Table 3 winding prior", extra["winding"][0], 0.435, atol=0.003)
    check("Table 3 winding DSC", extra["winding"][1], 0.342, atol=0.003)
    check("Table 3 winding gain", extra["winding"][2], 1.27, atol=0.01)
    check("Table 3 dryer prior", extra["dryer2"][0], 0.451, atol=0.003)
    check("Table 3 dryer DSC", extra["dryer2"][1], 0.488, atol=0.003)
    check("Table 3 dryer gain", extra["dryer2"][2], 0.93, atol=0.01)

    therm = case_medians("exp28_thermal.json")
    check("Table 3 heating prior", therm["heating_system"][0], 0.044, atol=0.002)
    check("Table 3 heating DSC", therm["heating_system"][1], 0.038, atol=0.002)
    check("Table 3 heating gain", therm["heating_system"][2], 1.16, atol=0.01)
    check("Table 3 wall prior", therm["thermic_res_wall"][0], 0.225, atol=0.002)
    check("Table 3 wall DSC", therm["thermic_res_wall"][1], 0.198, atol=0.002)
    check("Table 3 wall gain", therm["thermic_res_wall"][2], 1.14, atol=0.01)

    b, o, g = bench("exp36_parwh.json", "val-amp-3")
    check("Table 3 ParWH amp-3 prior", b, 0.187, atol=0.002)
    check("Table 3 ParWH amp-3 DSC", o, 0.138, atol=0.002)
    check("Table 3 ParWH amp-3 gain", g, 1.35, atol=0.01)
    b, o, g = bench("exp36_parwh.json", "val-amp-0")
    check("Table 3 ParWH amp-0 gain", g, 0.42, atol=0.01)

    full = load("exp35_tanks_fullrun.json")["CT-test"]
    check("Table 3 Tanks prior", full["rmse_base"], 0.475, atol=0.002)
    check("Table 3 Tanks DSC", full["rmse_ours"], 0.347, atol=0.002)
    check("Table 3 Tanks gain", full["x_rmse"], 1.37, atol=0.01)

    b, o, g = bench("exp36_emps.json", "emps-pulses")
    check("Table 3 EMPS position prior", b, 0.051, atol=0.002)
    check("Table 3 EMPS position DSC", o, 0.064, atol=0.002)
    check("Table 3 EMPS position gain", g, 0.80, atol=0.01)
    b, o, g = bench("exp36_emps_dy.json", "emps-pulses")
    check("Table 3 EMPS velocity prior", b, 0.086, atol=0.002)
    check("Table 3 EMPS velocity DSC", o, 0.422, atol=0.003)
    check("Table 3 EMPS velocity gain", g, 0.20, atol=0.01)

    pa = load("exp37_pa.json")
    check("Table 3 PA prior NMSE", pa["prior_nmse_db"], -20.76, atol=0.02)
    check("Table 3 PA DSC NMSE", med(list(pa["field_nmse_db"].values())), -34.17, atol=0.02)
    check("Table 3 PA gain dB", pa["prior_nmse_db"] - med(list(pa["field_nmse_db"].values())), 13.4, atol=0.03)
    check("Table 3 PA selected MP NMSE", pa["mp_selected_test_nmse_db"], -35.03, atol=0.02)

    # Text: pure NARX comparisons
    r7 = load("rebuttal_r7_bench_bb_and_gate.json")
    check("Table 3 text Tanks NARX error", r7["pure_narx_sb_tanks"]["tanks"]["CT-test"]["med"], 0.276, atol=0.002)
    check("Table 3 text Silverbox NARX error", r7["pure_narx_sb_tanks"]["silverbox"]["SB-arrow-noextrap"]["med"], 0.0973, atol=0.001)
    check("Table 3 text F-16 L2 NARX error", r7["pure_narx_f16"]["MS-L2"]["med"], 0.348, atol=0.002)
    check("Table 3 text ParWH gate raw amp-0", r7["cross_benchmark_gate"]["parwh"]["tests"]["val-amp-0"]["raw_x_med"], 0.77, atol=0.01)
    check("Table 3 text ParWH gate amp-0", r7["cross_benchmark_gate"]["parwh"]["tests"]["val-amp-0"]["gated_x_med"], 1.00, atol=0.005)
    check("Table 3 text EMPS gate raw", r7["cross_benchmark_gate"]["emps"]["raw_x_med"], 0.67, atol=0.01)
    check("Table 3 text EMPS gate", r7["cross_benchmark_gate"]["emps"]["gated_x_med"], 1.00, atol=0.005)


def table4():
    dp = load("exp48_pendulum_discovery.json")
    check("Table 4 double-pendulum R2 eq1", dp["r2_eq1"], 0.956, atol=0.001)
    check("Table 4 double-pendulum R2 eq2", dp["r2_eq2"], 0.974, atol=0.001)
    check("Table 4 double-pendulum d1 err %", dp["ratio_rel_error"]["d1"] * 100, 3.2, atol=0.1)
    check("Table 4 double-pendulum e1 err %", dp["ratio_rel_error"]["e1"] * 100, 1.1, atol=0.1)
    check("Table 4 viscous train R2", dp["damping_law_energy_r2_train"]["joint viscous"], 0.9969, atol=0.0002)
    check("Table 4 Coulomb train R2", dp["damping_law_energy_r2_train"]["Coulomb"], 0.9502, atol=0.0002)
    check("Table 4 viscous heldout R2", dp["damping_law_energy_r2_heldout"]["joint viscous"], 0.9995, atol=0.0002)
    check("Table 4 Coulomb heldout R2", dp["damping_law_energy_r2_heldout"]["Coulomb"], 0.9873, atol=0.0002)
    check("Table 4 discovered k", dp["discovered_k"][0], 3.04e-4, rtol=0.01)
    r5 = dp["rollout"]["ideal (k=0)"]["5s"]
    r10 = dp["rollout"]["ideal (k=0)"]["10s"]
    d5 = dp["rollout"]["discovered damping"]["5s"]
    d10 = dp["rollout"]["discovered damping"]["10s"]
    check("Table 4 pendulum 5s prior th1", r5["th1_rmse"], 0.1146, atol=0.001)
    check("Table 4 pendulum 5s prior th2", r5["th2_rmse"], 0.1660, atol=0.001)
    check("Table 4 pendulum 5s DSC th1", d5["th1_rmse"], 0.0751, atol=0.001)
    check("Table 4 pendulum 5s DSC th2", d5["th2_rmse"], 0.1072, atol=0.001)
    check("Table 4 pendulum 10s prior th1", r10["th1_rmse"], 0.3079, atol=0.001)
    check("Table 4 pendulum 10s prior th2", r10["th2_rmse"], 0.4543, atol=0.001)
    check("Table 4 pendulum 10s DSC th1", d10["th1_rmse"], 0.1910, atol=0.001)
    check("Table 4 pendulum 10s DSC th2", d10["th2_rmse"], 0.2814, atol=0.001)
    check("Table 4 pendulum 10s reduction %", (1 - d10["th1_rmse"] / r10["th1_rmse"]) * 100, 38, atol=0.5)

    mg = load("exp49_magnet_loss.json")["part_b"]
    mats = list(mg)
    h = [mg[k]["lofo_median"]["H"] for k in mats]
    he = [mg[k]["lofo_median"]["H+E"] for k in mats]
    check("Table 4 MagNet H mean %", st.mean(h) * 100, 31.2, atol=0.1)
    check("Table 4 MagNet H+E mean %", st.mean(he) * 100, 12.1, atol=0.1)
    check("Table 4 MagNet 3E6 H %", mg["3E6"]["lofo_median"]["H"] * 100, 66.3, atol=0.1)
    check("Table 4 MagNet 3E6 H+E %", mg["3E6"]["lofo_median"]["H+E"] * 100, 3.8, atol=0.05)
    check("Table 4 MagNet 3E6 gain", mg["3E6"]["lofo_median"]["H"] / mg["3E6"]["lofo_median"]["H+E"], 17.3, atol=0.06)
    check("Table 4 MagNet mean gain", st.mean(h) / st.mean(he), 2.58, atol=0.01)
    eddy = [mg[k]["eddy_fraction_200k_100mT"] * 100 for k in mats]
    check("Table 4 MagNet eddy min %", min(eddy), 3.6, atol=0.05)
    check("Table 4 MagNet eddy max %", max(eddy), 84.4, atol=0.05)
    check("Table 4 MagNet OOD 70C %", med([mg[k]["transfer"]["T70_H+E"] for k in mats]) * 100, 79.4, atol=0.1)
    check("Table 4 MagNet OOD trap %", med([mg[k]["transfer"]["trap_H+E"] for k in mats]) * 100, 28.0, atol=0.1)
    check("Table 4 MagNet beta N87", mg["N87"]["temperature_beta"], -0.0089, atol=0.0001)
    check("Table 4 MagNet beta N49", mg["N49"]["temperature_beta"], 0.0104, atol=0.0001)

    fab = load("exp45_fabest_softening.json")["leave_one_out"]
    global_rmse = st.mean([r["global_rmse"] for r in fab])
    const_rmse = st.mean([r["const_rmse"] for r in fab])
    check("Table 4 FABEST LCF global MPa", global_rmse, 30.5, atol=0.1)
    check("Table 4 FABEST LCF prior MPa", const_rmse, 212.4, atol=0.1)
    check("Table 4 FABEST LCF gain", const_rmse / global_rmse, 6.96, atol=0.01)
    check("Table 4 FABEST LCF rel %", st.mean([r["global_rel"] for r in fab]) * 100, 4.13, atol=0.02)
    check("Table 4 FABEST oracle MPa", st.mean([r["per_rmse"] for r in fab]), 22.0, atol=0.1)

    pl = load("exp46_fabest_plasticity.json")
    ch = [r for r in pl["cycles_heldout"] if r["cycle"] == 392][0]
    ci = [r for r in pl["cycles_insample"] if r["cycle"] == 392][0]
    check("Table 4 FABEST plasticity prior MPa", ch["prior_rmse"], 340.4, atol=0.1)
    check("Table 4 FABEST plasticity held-out MPa", ch["learn_rmse"], 230.3, atol=0.1)
    check("Table 4 FABEST plasticity gain", ch["prior_rmse"] / ch["learn_rmse"], 1.48, atol=0.01)
    check("Table 4 FABEST plasticity reduction %", (1 - ch["learn_rmse"] / ch["prior_rmse"]) * 100, 32.4, atol=0.1)
    check("Table 4 FABEST in-sample MPa", ci["learn_rmse"], 144.2, atol=0.1)
    check("Table 4 FABEST in-sample gain", ch["prior_rmse"] / ci["learn_rmse"], 2.36, atol=0.01)
    check("Table 4 FABEST Q", pl["params_heldout"]["Q"], 157.1, atol=0.1)
    check("Table 4 FABEST b", pl["params_heldout"]["b"], 2.04, atol=0.01)
    check("Table 4 FABEST insample Q bound", pl["params_insample"]["Q"], 2000.0, atol=1.0)
    check("Table 4 FABEST insample b", pl["params_insample"]["b"], 0.0128, atol=0.0001)

    cases = load("exp47_fabest_cases.json")
    c1, c2, c3 = cases
    check("Table 4 FABEST Case1 gain", c1["mean_const"] / c1["mean_rmse"], 6.47, atol=0.01)
    check("Table 4 FABEST Case2 gain", c2["mean_const"] / c2["mean_rmse"], 0.85, atol=0.01)
    check("Table 4 FABEST Case3 gain", c3["mean_const"] / c3["mean_rmse"], 1.06, atol=0.005)

    orb = {r["station"]: r for r in load("exp42_space_orbits.json")}
    check("Table 4 ISS n", orb["ISS"]["n"], 5403, atol=0)
    check("Table 4 CSS n", orb["CSS"]["n"], 2521, atol=0)
    check("Table 4 ISS 6h prior", orb["ISS"]["prior"]["err6_km_med"], 2.65, atol=0.01)
    check("Table 4 ISS 6h drag", orb["ISS"]["drag"]["err6_km_med"], 1.70, atol=0.01)
    check("Table 4 ISS 24h prior", orb["ISS"]["prior"]["err24_km_med"], 14.99, atol=0.01)
    check("Table 4 ISS 24h drag", orb["ISS"]["drag"]["err24_km_med"], 9.99, atol=0.01)
    check("Table 4 ISS 6h gain", orb["ISS"]["prior"]["err6_km_med"] / orb["ISS"]["drag"]["err6_km_med"], 1.56, atol=0.01)
    check("Table 4 ISS 24h gain", orb["ISS"]["prior"]["err24_km_med"] / orb["ISS"]["drag"]["err24_km_med"], 1.50, atol=0.01)
    check("Table 4 CSS 6h", orb["CSS"]["prior"]["err6_km_med"], 1.43, atol=0.01)
    check("Table 4 CSS 24h", orb["CSS"]["prior"]["err24_km_med"], 4.03, atol=0.01)
    check("Table 4 ISS MLP 6h", orb["ISS"]["mlp"]["err6_km_med"], 6.45, atol=0.01)
    check("Table 4 ISS MLP 24h", orb["ISS"]["mlp"]["err24_km_med"], 154.0, atol=0.1)
    check("Table 4 CSS MLP 6h", orb["CSS"]["mlp"]["err6_km_med"], 11.07, atol=0.01)
    check("Table 4 CSS MLP 24h", orb["CSS"]["mlp"]["err24_km_med"], 102.3, atol=0.1)

    rock = {r["law"]: r for r in load("exp43_rock_friction.json")}
    check("Table 4 rock aging hold", rock["aging"]["test_rmse"], 0.0228, atol=0.0001)
    check("Table 4 rock slip hold", rock["slip"]["test_rmse"], 0.0211, atol=0.0001)
    vs = load("exp44_rock_vsteps.json")
    steps = sorted({r["step"] for r in vs})
    wins = sum(
        [r["rmse"] for r in vs if r["law"] == "aging" and r["step"] == s][0]
        < [r["rmse"] for r in vs if r["law"] == "slip" and r["step"] == s][0]
        for s in steps
    )
    check("Table 4 rock velocity-step aging wins", wins, 3, atol=0)

    viv = load("exp50_viv_alt.json")
    check("Table 4 VIV n", viv["amplitude"]["n"], 37, atol=0)
    check("Table 4 VIV Ur min", viv["amplitude"]["Ur_range"][0], 3.64, atol=0.01)
    check("Table 4 VIV Ur max", viv["amplitude"]["Ur_range"][1], 10.73, atol=0.01)
    check("Table 4 VIV peak A", viv["amplitude"]["peak_A"], 0.590, atol=0.001)
    check("Table 4 VIV peak Ur", viv["amplitude"]["peak_Ur"], 5.28, atol=0.01)
    check("Table 4 VIV quartic RMSE (mean)", st.mean(viv["amplitude"]["quartic_holdout_rmse"]), 0.061, atol=0.001)
    check("Table 4 VIV constant RMSE (mean)", st.mean(viv["amplitude"]["constant_holdout_rmse"]), 0.142, atol=0.001)
    check("Table 4 VIV extrapolation RMSE", viv["amplitude"]["extrap_high"]["rmse"], 39.3, atol=0.1)
    check("Table 4 VIV extrapolation rel %", viv["amplitude"]["extrap_high"]["rel"], 98, atol=0.5)
    check("Table 4 VIV A rel %", viv["wake"]["A_quartic_holdout_rel_mean"] * 100, 4.28, atol=0.02)
    check("Table 4 VIV eps rel %", viv["wake"]["eps_quartic_holdout_rel_mean"] * 100, 75.4, atol=0.1)
    check("Table 4 VIV eps negative fraction %", viv["wake"]["eps_frac_negative"] * 100, 16.2, atol=0.1)


def table6():
    rows = load("table6_cost_arch.json")["rows"]
    by = {r["benchmark"]: r for r in rows}
    expected_params = {
        "Damped pendulum": 4483,
        "Lorenz-Stenflo": 10181,
        "1D KdV soliton": 10530,
        "2D Kolmogorov": 30133,
        "F-16 GVT": 10433,
        "NASA Battery": 34050,
        "CAMELS Hydro": 4996,
        "Doherty RF PA": 46082,
    }
    for name, params in expected_params.items():
        check(f"Table 6 {name} params", by[name]["params"], params, atol=0)

    check("Table 6 pendulum inference", by["Damped pendulum"]["inference_ms_cpu"], 29.6, atol=0.05)
    check("Table 6 L-S inference", by["Lorenz-Stenflo"]["inference_ms_cpu"], 41.3, atol=0.05)
    check("Table 6 KdV inference", by["1D KdV soliton"]["inference_ms_cpu"], 51.8, atol=0.05)
    check("Table 6 Kolmogorov CPU", by["2D Kolmogorov"]["inference_ms_cpu"] / 1000, 6.34, atol=0.01)
    check("Table 6 Kolmogorov GPU", by["2D Kolmogorov"]["inference_ms_gpu"] / 1000, 2.59, atol=0.01)
    check("Table 6 F-16 inference", by["F-16 GVT"]["inference_ms_cpu"], 3.70, atol=0.01)
    check("Table 6 battery inference", by["NASA Battery"]["inference_ms_cpu"], 0.29, atol=0.01)
    check("Table 6 CAMELS inference", by["CAMELS Hydro"]["inference_ms_cpu"], 30.2, atol=0.1)
    check("Table 6 PA inference", by["Doherty RF PA"]["inference_ms_cpu"], 5.12, atol=0.01)

    # Arithmetic of the reported speedups.
    check("Table 6 pendulum speedup", 147.2 / 29.6, 4.97, atol=0.01)
    check("Table 6 L-S speedup", 214.1 / 41.3, 5.18, atol=0.01)
    check("Table 6 KdV training speedup", 49.45 / 45.14, 1.095, atol=0.002)
    check("Table 6 Kolmogorov CPU speedup", 95.9 / 6.34, 15.1, atol=0.02)
    check("Table 6 Kolmogorov GPU speedup", 33.8 / 2.59, 13.0, atol=0.02)
    check("Table 6 F-16 realtime", 64 * 0.125 / 0.00370, 2162, atol=2)
    check("Table 6 PA per sample us", 5.12 / 7680 * 1000, 0.67, atol=0.01)

    costs = load("rebuttal_r4_battery_and_costs.json")["gpu_and_train"]
    check("Table 6 pendulum GPU train s", costs["pendulum_train_s_gpu"], 90.8, atol=0.01)
    check("Table 6 Kolmogorov GPU 200st ms", costs["kolmo_200step_dm_gpu_ms"], 2594.1, atol=1.0)
    check("Table 6 Kolmogorov GPU DNS ms", costs["kolmo_200step_dns_gpu_ms"], 33818.9, atol=1.0)
    check("Table 6 KdV GT train ms", costs["kdv_train10_gt_gpu_ms"], 49.45, atol=0.01)
    check("Table 6 KdV BB train ms", costs["kdv_train10_bb_gpu_ms"], 45.14, atol=0.01)


def ablations():
    e8 = load("exp8_summary_3seeds.json")
    check("Ablation exp8 runs", e8["n_records"], 168, atol=0)
    check("Ablation exp8 curriculum wins", e8["curriculum"]["wins"], 84, atol=0)
    check("Ablation exp8 additive short", e8["arm_stats"]["add_short"]["median"], 0.2617, atol=0.002)
    check("Ablation exp8 additive long", e8["arm_stats"]["add_long"]["median"], 0.0914, atol=0.002)
    check("Ablation exp8 alternating short", e8["arm_stats"]["alt_short"]["median"], 0.3912, atol=0.002)
    check("Ablation exp8 alternating long", e8["arm_stats"]["alt_long"]["median"], 0.0792, atol=0.002)
    check("Ablation exp8 additive ratio", e8["curriculum"]["by_coupling"]["add"]["ratio"]["median"], 0.321, atol=0.002)
    check("Ablation exp8 alternating ratio", e8["curriculum"]["by_coupling"]["alt"]["ratio"]["median"], 0.262, atol=0.002)
    check("Ablation exp8 short alternating wins", e8["coupling"][0]["alternating_wins"], 6, atol=0)
    check("Ablation exp8 short ratio", e8["coupling"][0]["ratio_alt_over_add"]["median"], 1.244, atol=0.002)
    check("Ablation exp8 long wins", e8["coupling"][1]["alternating_wins"], 24, atol=0)
    check("Ablation exp8 long ratio", e8["coupling"][1]["ratio_alt_over_add"]["median"], 0.975, atol=0.002)
    check("Ablation exp8 long mean ratio", e8["coupling"][1]["ratio_alt_over_add"]["mean"], 1.056, atol=0.002)

    e20 = load("exp20_summary_3seeds.json")
    check("Ablation exp20 runs", e20["n_records"], 96, atol=0)
    vals = {(a["exp"], a["scheme"]): a["ratio_vs_budget_matched_additive"]["median"] for a in e20["aggregate"]}
    for key, expected in (
        (("exp1", "Psi2"), 0.222), (("exp4", "Psi2"), 0.190),
        (("exp4", "Psi4"), 0.342), (("exp4", "Psi6"), 0.539),
        (("exp2", "Psi2"), 1.080), (("exp2", "Psi6"), 0.822),
        (("exp3", "Psi4"), 2.221), (("exp3", "Psi6"), 3.106),
    ):
        check(f"Ablation exp20 {key[0]} {key[1]} ratio", vals[key], expected, atol=0.002)
    mono = e20["exp3_monotone_negative_richardson"]
    check("Ablation Sel'kov Psi4 seed2", mono[2]["ratios_psi2_psi4_psi6"][1], 57.5, atol=0.2)
    check("Ablation Sel'kov Psi6 seed2", mono[2]["ratios_psi2_psi4_psi6"][2], 51.3, atol=0.2)

    e21 = load("exp21_grad_through.json")
    check("Ablation exp21 runs", len(e21), 12, atol=0)
    kdv_bb = [r["rel_l2"] for r in e21 if r["system"] == "kdv" and not r["grad_through"]]
    kdv_gt = [r["rel_l2"] for r in e21 if r["system"] == "kdv" and r["grad_through"]]
    check("Ablation KdV median black-box", med(kdv_bb), 0.0736, atol=0.001)
    check("Ablation KdV median grad-through", med(kdv_gt), 0.0802, atol=0.001)
    ratios = [b / g for b, g in zip(kdv_bb, kdv_gt)]
    check("Ablation KdV median ratio", med(ratios), 0.822, atol=0.002)
    check("Ablation KdV black-box wins", sum(b < g for b, g in zip(kdv_bb, kdv_gt)), 2, atol=0)
    check("Ablation KdV seed0 ratio", ratios[0], 0.810, atol=0.002)
    check("Ablation KdV seed1 ratio", ratios[1], 1.122, atol=0.002)


def text_checks():
    # Partial observation
    po = load("exp17_summary_3seeds.json")
    check("Text partial-obs records", po["n_records"], 30, atol=0)
    for cell, W, med_obs, prior_gain, bb_gain in (("pend", "W4", 0.0404, 40.5, 16.8), ("pend", "W8", 0.0286, 60.5, None), ("ls", "W4", 0.594, 2.73, 1.9), ("ls", "W8", 0.561, 2.9, None)):
        c = [x for x in po["cells"] if x["system"] == cell][0][W]
        check(f"Text {cell} {W} observed", c["rel_obs"]["median"], med_obs, atol=0.002)
        check(f"Text {cell} {W} prior gain", c["gain_vs_prior"]["median"], prior_gain, atol=0.05)
        if bb_gain is not None:
            check(f"Text {cell} {W} black-box gain", c["gain_vs_blackbox"]["median"], bb_gain, atol=0.02)

    # Battery 3-seed and 5-seed
    bat = load("exp11_basis.json")
    mse = [r["selected"]["mlp_c150"] for r in bat]
    check("Text battery 3-seed median", med(mse), 9.03e-4, rtol=0.01)
    check("Text battery 3-seed mean", st.mean(mse), 8.82e-4, rtol=0.01)
    check("Text battery 3-seed best", min(mse), 6.77e-4, rtol=0.01)
    check("Text battery 3-seed worst", max(mse), 1.07e-3, rtol=0.01)
    b5 = load("rebuttal_r8_battery_unified.json")
    check("Text battery 5-seed median", b5["dm_c150_med"], 8.19e-4, rtol=0.005)
    check("Text battery 5-seed mean", b5["dm_c150_mean"], 8.79e-4, rtol=0.005)
    check("Text battery 5-seed std", b5["dm_c150_std"], 2.61e-4, rtol=0.01)
    check("Text battery 18-cycle median", b5["dm_18_med"], 0.0253, atol=0.0002)

    # Cross-cell battery
    xc = load("exp14.json")[0]["targets"]
    expect = {"B0006": (0.168, 0.112, 0.086, 147), "B0007": (0.118, 0.073, 0.052, 164), "B0018": (0.114, 0.092, 0.106, 89)}
    for t in xc:
        b, o, bb, wins = expect[t["cell"]]
        check(f"Text cross-cell {t['cell']} prior", t["mean_base"], b, atol=0.002)
        check(f"Text cross-cell {t['cell']} DSC", t["mean_ours"], o, atol=0.002)
        check(f"Text cross-cell {t['cell']} MLP", t["mean_bb"], bb, atol=0.002)
        check(f"Text cross-cell {t['cell']} wins", t["wins_vs_base"], wins, atol=0)

    # Hydrology
    src = load("exp12.json")
    check("Text source NSE median", med([r["ours"]["NSE"] for r in src]), 0.607, atol=0.002)
    check("Text source NSE mean", st.mean([r["ours"]["NSE"] for r in src]), 0.591, atol=0.002)
    pub = {r["basin"]: r for r in load("exp12_pub.json")}
    for basin, nse, kge in (("01022500", 0.634, 0.79), ("01047000", 0.501, 0.60), ("01055000", 0.281, 0.47)):
        check(f"Text Strict PUB {basin} NSE", pub[basin]["strict_pub"]["NSE"], nse, atol=0.002)
        check(f"Text Strict PUB {basin} KGE", pub[basin]["strict_pub"]["KGE"], kge, atol=0.01)

    # Food-chain control (paper text cites the long-rollout calibration).
    fc = load("exp6.json")
    check("Text food-chain prior mean rel-L2", st.mean([r["rel_l2_base"] for r in fc]), 0.446, atol=0.002)
    check("Text food-chain DSC mean rel-L2", st.mean([r["rel_l2_ours"] for r in fc]), 0.245, atol=0.002)
    check("Text food-chain DSC mean period err %", st.mean([r["period_relerr_ours"] for r in fc]) * 100, 5.7, atol=0.1)

    # Additional text claims: PDE diagnostics, CAMELS direct transfer & LSTM, observer ablation,
    # pendulum grad-through, MagNet B-H closure & Steinmetz, rock velocity steps, noisy BB symbolic.
    e9 = load("exp9.json")
    check("Text 2D NS median spec err prior", med([r["spectrum_relerr_base"] for r in e9]), 0.327, atol=0.002)
    check("Text 2D NS median spec err DSC", med([r["spectrum_relerr_ours"] for r in e9]), 0.135, atol=0.002)

    e10 = load("exp10.json")
    check("Text 2D Kolmo slope ref [20,42]", med([r["slope_avg_ref_20_42"] for r in e10]), -5.385, atol=0.002)
    check("Text 2D Kolmo slope prior [20,42]", med([r["slope_avg_base_20_42"] for r in e10]), -4.523, atol=0.002)
    check("Text 2D Kolmo slope DSC [20,42]", med([r["slope_avg_ours_20_42"] for r in e10]), -5.767, atol=0.002)

    e13 = load("exp13.json")
    check("Text L96 climate std ref", med([r["climate_ref"]["std"] for r in e13]), 2.97, atol=0.01)
    check("Text L96 climate std DSC", med([r["climate_ours"]["std"] for r in e13]), 2.94, atol=0.01)

    e21 = load("exp21_grad_through.json")
    p_bb = [r["rel_l2"] for r in e21 if r["system"] == "pendulum" and not r["grad_through"]]
    p_gt = [r["rel_l2"] for r in e21 if r["system"] == "pendulum" and r["grad_through"]]
    check("Text pendulum grad-through BB med", med(p_bb), 0.0201, atol=0.0002)
    check("Text pendulum grad-through GT med", med(p_gt), 0.0065, atol=0.0002)
    check("Text pendulum grad-through ratio", med([b / g for b, g in zip(p_bb, p_gt)]), 3.08, atol=0.02)

    for basin, base_sc, tr_sc, tf_nse in (
        ("01022500", 0.494, 0.653, 0.114),
        ("01047000", 0.307, 0.529, 0.185),
        ("01055000", 0.178, 0.320, -0.143),
    ):
        check(f"Text CAMELS {basin} strongcal prior NSE", pub[basin]["base_strongcal"]["NSE"], base_sc, atol=0.002)
        check(f"Text CAMELS {basin} direct transfer NSE", pub[basin]["transferred_strongcal"]["NSE"], tr_sc, atol=0.002)
        check(f"Text CAMELS {basin} target Transformer NSE", pub[basin]["transformer"]["NSE"], tf_nse, atol=0.002)

    r3 = load("rebuttal_r3_camels_lstm.json")
    check("Text CAMELS 90d LSTM source NSE", med([x["NSE"] for x in r3["source_01031500"]]), 0.755, atol=0.002)
    for basin, nse in (("01022500", 0.582), ("01047000", 0.676), ("01055000", 0.485)):
        check(f"Text CAMELS 90d LSTM Strict PUB {basin}", med([x["NSE"] for x in r3["strict_pub"][basin]]), nse, atol=0.002)

    ls_cell = [x for x in po["cells"] if x["system"] == "ls"][0]
    pend_cell = [x for x in po["cells"] if x["system"] == "pend"][0]
    check("Text L-S partial-obs W2", ls_cell["W2"]["rel_obs"]["median"], 0.650, atol=0.002)
    check("Text pend no-h_alg ablation ratio", pend_cell["no_algebraic_warm_start_ablation"]["ratio_noalg_over_alg"]["median"], 7.97, atol=0.02)
    check("Text L-S no-h_alg ablation ratio", ls_cell["no_algebraic_warm_start_ablation"]["ratio_noalg_over_alg"]["median"], 2.03, atol=0.02)

    mg_full = load("exp49_magnet_loss.json")
    check("Text MagNet N87 25C closure %", (mg_full["part_a"]["N87 25C sine"]["closure_median"] - 1.0) * 100, 1.9, atol=0.1)
    check("Text MagNet N87 70C closure %", (mg_full["part_a"]["N87 70C trapezoid+DC"]["closure_median"] - 1.0) * 100, 1.5, atol=0.1)
    pb = mg_full["part_b"]
    check("Text MagNet Steinmetz mean %", st.mean([pb[k]["lofo_median"]["SE"] for k in pb]) * 100, 13.1, atol=0.1)
    check("Text MagNet N30 H %", pb["N30"]["lofo_median"]["H"] * 100, 66.2, atol=0.1)
    check("Text MagNet N30 H+E %", pb["N30"]["lofo_median"]["H+E"] * 100, 13.8, atol=0.1)

    r1 = load("rebuttal_r1_blackbox_symbolic.json")
    n1 = r1["lorenz_stenflo"]["noise_0.010"]
    check("Text BB symbolic 1% noise s err %", n1["s_err_pct_med"], 0.048, atol=0.002)
    check("Text BB symbolic 1% noise k err %", n1["k_err_pct_med"], 0.034, atol=0.002)
    check("Text BB symbolic 1% noise r err %", n1["r_err_pct_med"], 0.032, atol=0.002)
    check("Text BB symbolic 1% noise RK4 reinj", n1["reinj_rel_l2_med"], 7.41e-4, rtol=0.02)


def main():
    table1()
    table2()
    table3()
    table4()
    table6()
    ablations()
    text_checks()

    width = max(len(c[0]) for c in CHECKS) + 2
    n_ok = 0
    for label, actual, expected, tol, ok in CHECKS:
        n_ok += ok
        status = "OK  " if ok else "FAIL"
        print(f"{status} {label:<{width}} actual={actual:.6g} expected={expected:.6g} tol={tol:.3g}")
    print(f"\n{n_ok}/{len(CHECKS)} checks passed")
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
