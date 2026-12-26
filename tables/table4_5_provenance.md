# Table 3/4/6 provenance

Paper values are in the manuscript (`main.tex`); the files below are the
artifacts that produce them.  Where a clean re-run and the archive disagreed on
rows whose corrector training budget was not recorded, the archive value is
kept.  The exception is `exp27/28/32`, which are reported from the leak-free
validation-tail lag protocol; the archive's test-half-selected values are
historical only (see README, *Reproduction fidelity*).

Trajectory `.npz` archives (about 2.5 GB) are not bundled; the scripts regenerate
them.  Every metric used in Tables 1--4 and 6 is stored in the JSON files below.

| Paper row | Artifact |
|---|---|
| F-16 GVT multisine | `results/exp34_f16_multisine.json` |
| F-16 GVT unseen sine sweep | `results/exp34_f16_sinesw.json` |
| F-16 GVT Level-2 gate | `results/rebuttal_r2_online_gate_f16.json` |
| Coupled Electric Drives | `results/exp36_ced.json` (`--nlag 8`) |
| Parallel Wiener-Hammerstein | `results/exp36_parwh.json` (`--nlag 48`) |
| Silverbox | `results/exp35_silverbox.json`, `exp35_silverbox_fullrun.json` |
| Cascaded Tanks | `results/exp35_tanks.json`, `exp35_tanks_fullrun.json` |
| EMPS | `results/exp36_emps.json` (`--nlag 2`), `exp36_emps_dy.json` (`--nlag 8 --dy`) |
| Doherty RF PA | `results/exp37_pa.json` |
| NeuroBEM quadrotor | `results/exp24_quad.json` |
| DaISy flexible arm | `results/exp25_arm.json` |
| DaISy industrial rigs (val-tail lag, leak-free) | `results/exp27_industrial.json`, `exp28_thermal.json`, `exp32_extra_industrial.json` |
| Real double pendulum | `results/exp48_pendulum_discovery.json` |
| Princeton MagNet | `results/exp49_magnet_loss.json` |
| FABEST LCF | `results/exp45_fabest_softening.json`, `exp46_fabest_plasticity.json`, `exp47_fabest_cases.json` |
| ISS/Tiangong orbits | `results/exp42_space_orbits.json` |
| Rock friction | `results/exp43_rock_friction.json`, `results/exp44_rock_vsteps.json` |
| VIV 1-DOF | `results/exp50_viv_alt.json` |
| Battery B0005 | `results/exp11_basis.json`, `results/exp11_audit.json` |
| Battery 5-seed / costs | `results/rebuttal_r8_battery_unified.json`, `results/rebuttal_r4_battery_and_costs.json` |
| Battery cross-cell | `results/exp14.json` |
| CAMELS source/PUB | `results/exp12.json`, `results/exp12_pub.json` |
| 2D NS / Kolmogorov / KdV / L96 | `results/exp9.json`, `results/exp10.json`, `results/exp15.json`, `results/exp13.json` |
| Partial observation | `results/exp17_summary_3seeds.json` |
| 276 ablations | `results/exp8_summary_3seeds.json`, `results/exp20_summary_3seeds.json`, `results/exp21_grad_through.json` |
| Runtime & parameter counts (Table 6) | `results/table6_cost_arch.json`; GPU training figures in `results/rebuttal_r4_battery_and_costs.json` |
