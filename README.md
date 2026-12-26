# DSC (Decoupled Single-call Corrector): Code & Experimental Data Package

Official code and consolidated experimental data for:

> **Learning missing physics from black-box simulators by decoupling trajectory correction and symbolic discovery**

This submission package contains the production source code, experiment scripts, consolidated result artifacts for every table and claim in the manuscript, summary tables, and bundled small public benchmark datasets (~66 MB unpacked, no PDFs).

---

## 1. Directory Layout

```text
dsc_submission/
├── dmech/                     # Core DSC library (non-trainable wrapper, correctors, PDE closures, symbolic, observer)
├── exps/                      # Production experiment scripts (exp1–exp50, symbolic_v4_adaptive, cell_runner)
│   └── rebuttal/              # Controlled validation & sensitivity scripts (BB symbolic, online gate, 5-seed battery)
├── scripts/
│   ├── verify_paper.py        # Full manuscript table & text verifier (all assertions against results/)
│   └── check_tables.py        # Standalone Table 2 cross-checker (24/24 core synthetic cells)
├── results/                   # Consolidated JSON results for all experiments (437 files, per-seed & aggregate)
├── tables/                    # Machine-readable CSV/MD summary tables
│   ├── summary_all_tables.csv # Unified summary of Tables 1, 2, 3, 4, and 6
│   ├── table2_benchmarks.csv  # Table 2 synthetic benchmark matrix
│   ├── table2_check.txt       # Recorded check_tables.py output (24 OK, 0 FAIL)
│   └── table4_5_provenance.md # Artifact-to-table provenance index
├── reference/
│   └── paper_tables.json      # Reference values for automated table verification
├── data/                      # Bundled small public datasets (NASA B0005–B0018, CAMELS, Doherty PA, DaISy, ISS/CSS orbits)
├── run_all.py                 # Unified experiment dispatcher
└── requirements.txt           # Python dependencies
```

---

## 2. Quick Start & Verification

Tested on Python 3.13.0 (4-thread CPU reference path; PyTorch 2.13.0).

```bash
pip install -r requirements.txt

# 1. Verify all manuscript table and text numbers against the bundled JSON artifacts
python scripts/verify_paper.py
# Expected: 348/348 checks passed

# 2. Standalone Table 2 cross-check (24 core synthetic cells)
python scripts/check_tables.py
# Expected: 24 OK, 0 FAIL

# 3. List all experiment entry points
python run_all.py --list
```

### Reproduction fidelity

The JSONs in `results/` are the archived artifacts behind the manuscript tables. Deterministic quantities (priors, symbolic coefficients, closed-form analyses, and derived metrics) reproduce exactly on the CPU path. A few neural-corrector columns depend on training budgets that were not recorded in the original archive (for example F-16 epochs, Cascaded Tanks epochs, and EMPS evaluation windows); re-training those models from scratch can therefore land at slightly different corrector values even though the prior columns still reproduce. The affected rows are flagged in `tables/table4_5_provenance.md`. `exp27/28/32` select the ARX lag on a validation tail of the training half, and Table 3 reports those leak-free numbers directly.

### Reproducing Key Experiments

```bash
# Core ODE matrix (3 seeds; CPU is the reference path for bit-exact Table 2 numbers)
python run_all.py exp1 exp2 exp3 exp4

# Decoupled symbolic discovery (validation-only route selection; test scored once)
python exps/symbolic_v4_adaptive.py 0,1,2

# Community benchmarks (Table 3)
python exps/exp24_quad.py                 # NeuroBEM quadrotor
python exps/exp25_arm.py                  # DaISy flexible arm
python exps/exp27_industrial.py           # DaISy industrial rigs (validation-tail ARX lags)
python exps/exp28_thermal.py              # DaISy heating / wall heat flow
python exps/exp32_extra_industrial.py     # DaISy winding / dryer
python exps/exp35_bench.py --bench silverbox
python exps/exp35_bench.py --bench tanks --nlag 16 --epochs 60
python exps/exp35_fullrun.py              # full-run Silverbox / Cascaded Tanks

# Real-world mechanism discovery & boundary controls
python exps/exp48_pendulum_discovery.py   # Real double pendulum (train-only law selection)
python exps/exp46_fabest_plasticity.py    # FABEST 393-cycle held-out (fit 1-200 -> test 392)
python exps/exp50_viv_alt.py              # VIV relative metrics & cross-branch extrapolation
python exps/exp14_battery_pub.py          # NASA cross-cell transfer (source-lifetime ageing c/168)
python exps/exp37_pa.py                   # Doherty RF PA (validation-selected depth & checkpoint)
```

### Non-Default Protocol Flags for Community Benchmarks

```bash
# F-16 GVT (50-step training/evaluation windows, residual guard gm=1.5)
python exps/exp34_f16.py --gm 1.5 --evalT 50 --stride 50 --T 50 --epochs 6
# F-16 sine-sweep OOD row: same protocol, test on the SineSw levels
python exps/exp34_f16.py --gm 1.5 --evalT 50 --stride 50 --T 50 --epochs 6 \
  --all_levels F16Data_FullMSine_Level1.csv F16Data_FullMSine_Level3.csv \
  F16Data_FullMSine_Level5.csv F16Data_SineSw_Level2_Validation.csv \
  F16Data_SineSw_Level4_Validation.csv F16Data_SineSw_Level6_Validation.csv \
  F16Data_SineSw_Level7.csv \
  --test F16Data_SineSw_Level2_Validation.csv F16Data_SineSw_Level4_Validation.csv \
  F16Data_SineSw_Level6_Validation.csv F16Data_SineSw_Level7.csv
# Each F-16 invocation writes results/exp34_f16.json; rename it to
# exp34_f16_multisine.json or exp34_f16_sinesw.json after the run.

# CED / ParWH / EMPS (fixed ARX lags)
python exps/exp36_bench2.py --bench ced   --nlag 8
python exps/exp36_bench2.py --bench parwh --nlag 48
python exps/exp36_bench2.py --bench emps  --nlag 2
python exps/exp36_bench2.py --bench emps  --nlag 8 --dy
```

---

## 3. Public Datasets: Bundled Files, Download Links & Placement Guide

All **result JSONs** (`results/`, 437 files) for every synthetic and real-world experiment in the manuscript are already included so reviewers can verify every reported number immediately via `python scripts/verify_paper.py`. To re-run individual experiments from scratch:

- **Synthetic ODE / PDE / multiscale / ablation benchmarks (`exp1`–`exp10`, `exp13`, `exp15`, `exp17`, `exp20`, `exp21`, `exp38`, `symbolic`)** require **no external data** (trajectories are generated deterministically by the scripts).
- **Six real-world datasets (~63 MB total)** are **bundled directly inside `data/`** so those scripts run out-of-the-box.
- **Five community nonlinear system-identification benchmarks** (`Silverbox`, `Cascaded Tanks`, `CED`, `ParWH`, `EMPS`) **auto-download on first run** via `pip install nonlinear-benchmarks`.
- **Seven large public datasets (200–700 MB each, ~3.6 GB total)** are omitted from the 58 MB archive to keep upload size compact; download them from the official links below and place them in the exact paths listed in the table.

| Dataset (Manuscript Section / Table) | Status in Package | Exact Path Expected by Script | Scripts | Official Public Source / Direct URL |
|---|---|---|---|---|
| **NASA PCoE Battery** (B0005/06/07/18; §2.5, Fig. 5) | **Bundled** | `data/B0005.mat`, `B0006.mat`, `B0007.mat`, `B0018.mat` | `exp11_basis.py`, `exp14_battery_pub.py`, `rebuttal_r8_battery_unified.py` | NASA Prognostics Data Repository: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ |
| **CAMELS-US Hydrology** (4 basins; §2.6, Fig. 6) | **Bundled** | `data/{01031500,01022500,01047000,01055000}_{daymet_forcing,streamflow}.txt` | `exp12_camels.py`, `exp12_pub.py`, `exp12_pub_strongcal.py`, `rebuttal_r3_camels_lstm.py` | NCAR / Zenodo (Newman et al., 2015): https://gdex.ucar.edu/dataset/camels.html |
| **OpenDPD 200 MHz Doherty RF PA** (§2.7, Table 3, Fig. 7g–h) | **Bundled** | `data/pa/` | `exp37_pa.py` | OpenDPD GitHub (Wu et al., 2024): https://github.com/lab-emi/OpenDPD |
| **DaISy Flexible Robot Arm** (96-009; §2.7, Table 3) | **Bundled** | `data/daisy/robot_arm.dat.gz` | `exp25_arm.py` | KU Leuven DaISy Repository: https://homes.esat.kuleuven.be/~smc/daisy/ |
| **DaISy Industrial & Thermal Rigs** (§2.7, Table 3) | **Bundled** | `data/daisy_ind/*.dat.gz` | `exp27_industrial.py`, `exp28_thermal.py`, `exp32_extra_industrial.py` | KU Leuven DaISy Repository: https://homes.esat.kuleuven.be/~smc/daisy/ |
| **NASA ISS & CMSE Tiangong CSS Orbits** (§2.8, Table 4, Fig. 8g) | **Bundled** | `data/space/ISS.OEM_J2K_EPH.txt`, `data/space/CSS_OEM_20261225002443_0001.dat` | `exp42_space_orbits.py` | NASA JSC SpotTheStation OEM: https://spotthestation.nasa.gov/trajectory_data.cfm ; CMSE Orbital Data: https://www.cmse.gov.cn/ |
| **Silverbox, Cascaded Tanks, CED, ParWH, EMPS** (§2.7, Table 3, Fig. 7c–f) | **Auto-download** (`nonlinear-benchmarks`) | Cached automatically by `nonlinear_benchmarks` | `exp35_bench.py`, `exp35_fullrun.py`, `exp36_bench2.py`, `rebuttal_r7_bench_bb_and_gate.py` | Nonlinear Benchmark Repository: https://www.nonlinearbenchmark.org/ (`pip install nonlinear-benchmarks`) |
| **F-16 Ground Vibration Test (GVT)** (§2.7, Table 3, Fig. 7a–b) | External (~398 MB) | `data/f16/csv/F16Data_*.csv` | `exp34_f16.py`, `rebuttal_r2_online_gate_f16.py`, `rebuttal_r7_bench_bb_and_gate.py` | 4TU.ResearchData DOI: https://doi.org/10.4121/12954911 & https://www.nonlinearbenchmark.org/benchmarks/f-16-ground-vibration-test |
| **NeuroBEM Quadrotor Flight** (§2.7, Table 3) | External (~683 MB) | `data/neurobem/processed_data.zip` | `exp24_quad.py` | UZH Robotics & Perception Group: https://rpg.ifi.uzh.ch/NeuroBEM.html & https://github.com/uzh-rpg/neurobem |
| **Multi-Arm Real Double Pendulum** (§2.8, Table 4, Fig. 8a) | External (~701 MB) | `data/pendulum/ext/MultiArm-Pendulum-main/Datas/DoublePendulum/DoubleDataFreeSwing_*.mat` | `exp48_pendulum_discovery.py` | GitHub: https://github.com/dynamicslab/MultiArm-Pendulum |
| **Princeton MagNet Ferrites** (§2.8, Table 4, Fig. 8b–c) | External (~605 MB) | `data/magnet/ext/magnet-main/src/magnet/data/*_database.h5` and `scripts/data_processing_files_and_example/N87/` | `exp49_magnet_loss.py` | GitHub: https://github.com/PrincetonUniversity/magnet |
| **FABEST Low-Cycle Fatigue & Plasticity** (§2.8, Table 4, Fig. 8d–f) | External (~690 MB) | `data/plasticity/DataFABEST_LCF_ZENODO_update_17072026/` and `data/plasticity/04_Calibration_Set_Cases_1_2_3/` | `exp45_fabest_softening.py`, `exp46_fabest_plasticity.py`, `exp47_fabest_cases.py` | Zenodo Record 21420213: https://zenodo.org/records/21420213 |
| **Laboratory Rock Friction** (§2.8, Table 4, Fig. 8h) | External (~316 MB) | `data/rock_friction/data2/holds_full.txt` and `data/rock_friction/data/*.{txt,cpts}` | `exp43_rock_friction.py`, `exp44_rock_vsteps.py` | Zenodo Record 5596453: https://zenodo.org/records/5596453 |
| **1-DOF Vortex-Induced Vibration (VIV)** (§2.8, Table 4, Fig. 8i) | External (~202 MB) | `data/viv_alt/calib/VIVModelCalibration1DOF-main/dados/dados experimentais/Data*` | `exp50_viv_alt.py` | GitHub: https://github.com/nonlinear-dynamics-in-engineering/VIVModelCalibration1DOF |

---

## 4. Consolidated Experimental Data Summary

All values below are also provided in machine-readable CSV format in `tables/summary_all_tables.csv`.

### Table 1 — Decoupled Symbolic Mechanism Recovery (3-seed medians)

Artifacts: `results/symbolic_v4_adaptive.json`, `results/lyap_window_scan.json`, `results/rebuttal_r5_bb_reinj_and_delta.json`, `results/rebuttal_r1_blackbox_symbolic.json`, `results/exp38_library_growth.json`.

| System / Metric | True | ANI-4 (reported) | DSC (strictly BB $S_\delta$) | DSC (adaptive, val-selected) |
|---|---|---|---|---|
| Lorenz–Stenflo $s$ ($\Delta \dot{x}$) | `1.500` | `1.506` (`0.40%`) | `0.011%` err. | **`1.50002`** (**`0.001%`**) |
| Lorenz–Stenflo $\|k\|$ ($\Delta \dot{w}$) | `1.000` | `1.005` (`0.50%`) | `0.0018%` err. | **`0.99999`** (**`0.001%`**) |
| Lorenz–Stenflo $r$ ($\Delta \dot{w}$) | `1.000` | `0.998` (`0.20%`) | `0.0027%` err. | **`0.99998`** (**`0.002%`**) |
| Lorenz–Stenflo test reinj. rel-$L_2$ | `0` | `5.7e-3` | `4.85e-4` (RK4) / `5.03e-3` (1-call) | **`3.6e-4`** (`15.9×` vs ANI-4) |
| Lorenz–Stenflo finite-time $\lambda_1$ err. (500 st.) | `0%` | `2.1%` | — | **`0.0044%`** |
| Pendulum damping $c$ | `-0.300` | — | `0.146%` err. | **`-0.299987`** (**`0.0042%`**) |
| Pendulum test reinj. rel-$L_2$ | `0` | — | `8.2e-2` (1-call) | **`7.2e-5`** |
| Sel'kov (empirical prior, one-step route) | — | — | — | `3.21%` coef err. / `0.020` test reinj. |
| Double pendulum damping (one-step route) | `-0.150` | — | — | **`-0.1490`** (**`0.66%`**) / `0.064` test reinj. |
| Out-of-library $-c\sin(\omega/\omega_0)$ | `c = 0.450` | — | `1.044` rel-$L_2$ (fixed poly) | **`0.058`** rel-$L_2$ (**`1.63%`** $c$ err.) |
| Out-of-library $-c\tanh(\omega/\omega_0)$ | `c = 0.450` | — | `0.309` rel-$L_2$ (fixed poly) | **`0.055`** rel-$L_2$ (**`0.93%`** $c$ err.) |

### Table 2 — Cross-Regime Synthetic Benchmarks (3-seed median `[min, max]`, rel-$L_2$)

Verified via `python scripts/verify_paper.py` (`348/348`) and `python scripts/check_tables.py` (`24 OK, 0 FAIL`); source CSV: `tables/table2_benchmarks.csv`.

| Benchmark (Regime) | Non-trainable prior | Pure black-box | DSC ($1\times$ prior) | Gain vs. BB | Artifact |
|---|---|---|---|---|---|
| Damped pendulum (ODE) | `1.563 [1.560, 1.632]` | `0.150 [0.143, 0.374]` | **`0.0183 [0.013, 0.047]`** | `8.2×` | `results/matrix/exp1_s*.json` |
| Lorenz–Stenflo (Chaos ODE) | `0.417 [0.365, 0.555]` | `0.0269 [0.012, 0.034]` | **`0.0029 [0.002, 0.005]`** | `6.6×` | `results/matrix/exp2_s*.json` |
| Sel'kov glycolysis (Limit cycle) | `0.460 [0.459, 0.552]` | `0.181 [0.169, 0.871]` | **`0.0515 [0.046, 0.059]`** | `3.9×` | `results/matrix/exp3_s*.json` |
| Double pendulum (Coupled ODE) | `0.399 [0.374, 0.453]` | `0.296 [0.283, 0.506]` | **`0.0071 [0.005, 0.014]`** | `41.8×` | `results/matrix/exp4_s*.json` |
| 2D decaying NS (Dissipative PDE) | `1.049 [1.013, 1.071]` | `0.619 [0.566, 0.636]` | **`0.593 [0.529, 0.606]`** | `1.05×` | `results/exp9.json`, `results/rebuttal_r6_pde_bb_baselines.json` |
| 2D Kolmogorov (Turbulent LES) | `0.227 [0.227, 0.227]` | `0.902 [0.900, 0.911]` | **`0.140 [0.139, 0.149]`** | `6.5×` | `results/exp10.json`, `results/rebuttal_r6_pde_bb_baselines.json` |
| 1D KdV soliton (Dispersive PDE) | `0.875 [0.868, 0.935]` | `1.013 [0.974, 1.056]` | **`0.073 [0.044, 0.085]`** | `13.9×` | `results/exp15.json` |
| 2-scale Lorenz-96 (Sub-grid chaos) | `0.435 [0.335, 0.616]` | `0.517 [0.428, 0.890]` | **`0.120 [0.040, 0.429]`** | `4.3×` | `results/exp13.json` |
| Pendulum partial obs. ($W=4$) | `1.636 [1.555, 1.673]` | `0.678 [0.277, 1.072]` | **`0.0404 [0.021, 0.055]`** | `16.8×` | `results/exp17_summary_3seeds.json` |
| L–S partial obs. ($W=4$) | `1.620 [1.357, 1.679]` | `1.014 [1.006, 1.220]` | **`0.594 [0.453, 0.640]`** | `1.9×` | `results/exp17_summary_3seeds.json` |

### Table 3 — Community Nonlinear Benchmarks & Real-World Telemetry

| System / Benchmark | Prior Error | DSC | Gain | Artifact |
|---|---|---|---|---|
| F-16 GVT Level 7 (multisine) | `4.479` rel-$L_2$ | **`0.685`** | **`6.53×`** | `results/exp34_f16_multisine.json` |
| F-16 GVT Level 6 (sine-sweep OOD) | `3.902` rel-$L_2$ | **`0.775`** | **`5.04×`** | `results/exp34_f16_sinesw.json` |
| F-16 GVT Level 2 (linear / gated) | `0.196` rel-$L_2$ | `0.344` (`0.196` gated) | `0.57×` (`1.00×` gated) | `results/rebuttal_r2_online_gate_f16.json` |
| Coupled Electric Drives (test high) | `1.052` rel-$L_2$ | **`0.228`** | **`4.61×`** | `results/exp36_ced.json` |
| NeuroBEM quadrotor (`|v|>6 m/s` / all) | `1.72` / `0.119 m/s` | **`0.54`** / `0.174 m/s` | **`3.18×`** / `0.68×` | `results/exp24_quad.json` |
| Flexible robot arm (DaISy 96-009) | `0.734` rel-$L_2$ | **`0.258`** | **`2.84×`** | `results/exp25_arm.json` |
| Silverbox (arrow no-extrap / full-run extrap) | `0.147` / `0.274` | **`0.087`** / **`0.187`** | **`1.70×`** / **`1.46×`** | `results/exp35_silverbox*.json` |
| DaISy industrial (4 positive rigs) | `0.032–0.806` | **`0.024–0.654`** | **`1.20–1.32×`** | `results/exp27_industrial.json`, `results/exp32_extra_industrial.json` |
| DaISy thermal & dryer (val-tail lags) | `0.044–0.452` | `0.038–0.488` | `1.16×` / `1.14×` / `0.93×` | `results/exp28_thermal.json`, `results/exp32_extra_industrial.json` |
| ParWH (amp-3, std. 3-seed budget) | `0.187` rel-$L_2$ | **`0.138`** | **`1.35×`** | `results/exp36_parwh.json` |
| Cascaded Tanks (full-run) | `0.475 V` | **`0.347 V`** | **`1.37×`** | `results/exp35_tanks_fullrun.json` |
| EMPS (position / velocity) | `0.051 / 0.086` | `0.064 / 0.422` | `0.80× / 0.20×` (`1.00×` gated) | `results/exp36_emps*.json` |
| Doherty RF PA (open-loop, val-selected) | `-20.76 dB` | **`-34.17 dB`** | **`+13.4 dB`** (`95.4%` lin.) | `results/exp37_pa.json` |

### Table 4 — Real-World Physical Mechanism Discovery & Identifiability Boundaries

| Physical System / Dataset | Prior / Baseline | Discovered / Corrected | Outcome | Artifact |
|---|---|---|---|---|
| Real double pendulum (`10 s` rollout) | `0.308 / 0.454 rad` | **`0.191 / 0.281 rad`** (train $R^2=0.9969$ vs $0.9502$) | **`-38%` (`1.61×`)** | `results/exp48_pendulum_discovery.json` |
| MagNet 10 ferrites (LOFO mean / 3E6) | `31.2% / 66.3%` (H) | **`12.1% / 3.8%`** (H+E; `3.6%–84.4%` eddy) | **`2.58× / 17.3×`** | `results/exp49_magnet_loss.json` |
| FABEST LCF softening (7-fold LOO) | `212.4 MPa` | **`30.5 MPa`** (`4.13%`) | **`6.96×`** | `results/exp45_fabest_softening.json` |
| FABEST plasticity (Exp 1-1H, cyc. 392) | `340.4 MPa` | **`230.3 MPa`** (held-out; in-samp. `144.2 MPa`) | **`1.48×`** (`2.36×` in-samp.) | `results/exp46_fabest_plasticity.json` |
| ISS orbit (`6 h / 24 h` median) | `2.65 / 14.99 km` | **`1.70 / 9.99 km`** | **`1.56× / 1.50×`** | `results/exp42_space_orbits.json` |
| MagNet OOD transfer (`70 °C` / trap.) | — | `79.4% / 28.0%` err. | OOD boundary | `results/exp49_magnet_loss.json` |
| FABEST Cases 2 & 3 (24-exp LOO) | `60.3 MPa / 0.0162` | `70.9 MPa / 0.0154` | `0.85× / 1.06×` | `results/exp47_fabest_cases.json` |
| Rock friction (`1,000 s` hold / v-steps) | `0.0211 MPa` (slip) | `0.0228 MPa` (aging; $b\to 0.2$) | Non-identifiable | `results/exp43_rock_friction.json`, `results/exp44_rock_vsteps.json` |
| VIV 1-DOF ($U_r\in[3.64,10.73]$, disp.) | `0.061 y/D` interp. RMSE | `39.3 y/D` extrap.; $A$: `4.28%`, $\varepsilon$: `75.4%` (`16.2%` neg.) | Sensor boundary | `results/exp50_viv_alt.json` |

The Sel'kov one-step route row in Table 1, the gated F-16 values in Table 3, and the DaISy thermal/dryer row are reported in the manuscript's Results narrative rather than as separate printed table rows; they are included here for completeness.

### Additional Domain & Ablation Data

- **276 Controlled Ablations**: `results/exp8_summary_3seeds.json` (168 factorial runs), `results/exp20_summary_3seeds.json` (96 multi-product runs), `results/exp21_grad_through.json` (12 grad-through runs).
- **NASA Battery Aging & Cross-Cell Transfer**: `results/exp11_basis.json` (`9.03e-4 V²` 3-seed median; `8.19e-4 V²` 5-seed median in `results/rebuttal_r8_battery_unified.json`), `results/exp14.json` (B0006 `0.112 V`, B0007 `0.073 V`, B0018 `0.092 V` vs BB `0.106 V`, `89/132` wins).
- **CAMELS Ungauged Hydrology**: `results/exp12.json` (source NSE `0.607`), `results/exp12_pub.json` (direct transfer `0.653 / 0.529 / 0.320`, Strict PUB `0.634 / 0.501 / 0.281`).
- **Runtime & Parameter Counts (Table 6)**: `results/table6_cost_arch.json` (see `tables/summary_all_tables.csv`).
