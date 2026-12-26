"""Clean reproduction driver.

Core ODE benchmarks (exp1--exp5) MUST go through ``exps/cell_runner.py``: that
is the protocol behind the paper's Table 2 (per-arm construction seed, shared
curriculum snapshot selector, per-seed records).  The legacy
``exp1_pendulum.py`` path is intentionally not used here -- it writes
``results/exp1.json`` with the old RNG-entangled protocol and different numbers.

Usage
-----
    python run_all.py exp1 exp2 exp3 exp4 exp5        # core table, 3 seeds
    python run_all.py exp1 --seeds 0 --quick
    python run_all.py exp13 exp15                     # individual production scripts
    python run_all.py --list

After a core run the driver refreshes ``results/matrix/summary_protocol.json``
and ``BASELINES.md`` from the per-seed records.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RES = os.path.join(ROOT, "results")
LOGS = os.path.join(RES, "run_logs")
CORE = ("exp1", "exp2", "exp3", "exp4", "exp5")

# name -> command line (without the interpreter and script directory)
PROD = {
    "exp6": "exp6_foodchain_kan.py",
    "exp7": "exp7_euler1d.py",
    "exp8": "exp8_factorial.py --seeds 0,1,2",
    "exp9": "exp9_ns2d.py",
    "exp10": "exp10_kolmogorov.py",
    "exp11": "exp11_basis.py seed=0,1,2",
    "exp12": "exp12_camels.py seed=0,1,2",
    "exp12_pub": "exp12_pub.py",
    "exp12_strongcal": "exp12_pub_strongcal.py",
    "exp13": "exp13_l96.py seed=0,1,2",
    "exp14": "exp14_battery_pub.py",
    "exp15": "exp15_kdv.py seed=0,1,2",
    "exp16": "exp16_phase.py",
    "exp17": "exp17_parallel.py --seeds 0,1,2 --workers 8",
    "exp18": "exp18_grayscott.py",
    "exp19": "exp19_drift.py",
    "exp20": "exp20_parallel.py --seeds 0,1,2 --workers 9",
    "exp21": "exp21_grad_through.py --seeds 0,1,2 --workers 6",
    "exp24": "exp24_quad.py",
    "exp25": "exp25_arm.py",
    "exp27": "exp27_industrial.py",
    "exp28": "exp28_thermal.py",
    "exp32": "exp32_extra_industrial.py",
    "exp34": "exp34_f16.py --gm 1.5 --evalT 50 --stride 50 --T 50 --epochs 6",
    "exp34_sw": "exp34_f16.py --gm 1.5 --evalT 50 --stride 50 --T 50 --epochs 6 --all_levels F16Data_FullMSine_Level1.csv F16Data_FullMSine_Level3.csv F16Data_FullMSine_Level5.csv F16Data_SineSw_Level2_Validation.csv F16Data_SineSw_Level4_Validation.csv F16Data_SineSw_Level6_Validation.csv F16Data_SineSw_Level7.csv --test F16Data_SineSw_Level2_Validation.csv F16Data_SineSw_Level4_Validation.csv F16Data_SineSw_Level6_Validation.csv F16Data_SineSw_Level7.csv",
    "exp35": "exp35_bench.py",
    "exp35_tanks": "exp35_bench.py --bench tanks --nlag 16 --epochs 60",
    "exp35_fullrun": "exp35_fullrun.py",
    "exp36": "exp36_bench2.py",
    "exp37": "exp37_pa.py",
    "exp38": "exp38_library_growth.py",
    "exp42": "exp42_space_orbits.py",
    "exp43": "exp43_rock_friction.py",
    "exp44": "exp44_rock_vsteps.py",
    "exp45": "exp45_fabest_softening.py",
    "exp46": "exp46_fabest_plasticity.py",
    "exp47": "exp47_fabest_cases.py",
    "exp48": "exp48_pendulum_discovery.py",
    "exp49": "exp49_magnet_loss.py",
    "exp50": "exp50_viv_alt.py",
    "symbolic": "symbolic_v4_adaptive.py 0,1,2",
    "r1": "rebuttal/rebuttal_r1_blackbox_symbolic.py",
    "r2": "rebuttal/rebuttal_r2_online_gate_f16.py",
    "r3": "rebuttal/rebuttal_r3_camels_lstm.py",
    "r4": "rebuttal/rebuttal_r4_battery_and_costs.py",
    "r5": "rebuttal/rebuttal_r5_bb_reinj_and_delta.py",
    "r6": "rebuttal/rebuttal_r6_pde_bb_baselines.py",
    "r7": "rebuttal/rebuttal_r7_bench_bb_and_gate.py",
    "r8": "rebuttal/rebuttal_r8_battery_unified.py",
}


def _run(cmd, log_name, timeout=24 * 3600):
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, log_name)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                             cwd=ROOT, timeout=timeout)
    print(f"  rc={rc} {time.time() - t0:.0f}s -> {log}", flush=True)
    return rc


def main() -> int:
    argv = sys.argv[1:]
    if "--list" in argv:
        print("core (matrix protocol):", " ".join(CORE))
        for k, v in PROD.items():
            print(f"  {k:6s} {v}")
        return 0
    quick = "--quick" in argv
    seeds = (0, 1, 2)
    if "--seeds" in argv:
        i = argv.index("--seeds")
        seeds = tuple(int(s) for s in argv[i + 1].split(","))
    names = [a for a in argv if a in CORE or a in PROD]
    if not names:
        names = list(CORE)

    ok = True
    core_ran = False
    for name in names:
        if name in CORE:
            core_ran = True
            for seed in seeds:
                out = os.path.join(RES, "matrix", f"{name}_s{seed}.json")
                cmd = [PY, os.path.join(ROOT, "exps", "cell_runner.py"),
                       name, str(seed), out]
                if quick:
                    cmd.append("--quick")
                print(f"[{name}] seed {seed}", flush=True)
                ok &= _run(cmd, f"{name}_s{seed}.log") == 0
        else:
            cmd = [PY, os.path.join(ROOT, "exps", PROD[name].split()[0])]
            cmd += shlex.split(PROD[name])[1:]
            if quick:
                cmd.append("--quick")
            print(f"[{name}] {PROD[name]}", flush=True)
            ok &= _run(cmd, f"{name}.log") == 0

    if core_ran:
        print("[summarize] protocol table", flush=True)
        _run([PY, os.path.join(ROOT, "exps", "summarize_protocol.py")],
             "summarize_protocol.log")
        _run([PY, os.path.join(ROOT, "exps", "baseline_table.py"), "--md"],
             "baseline_table.log")
    print("done:" + (" OK" if ok else " WITH FAILURES"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
