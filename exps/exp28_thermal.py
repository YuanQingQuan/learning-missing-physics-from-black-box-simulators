"""exp28 - building / thermal physics records (DaISy thermic, real measurements).

Cases
  heating_system    300 W halogen lamp heating a steel plate, 801 samples @2 s, SISO
  thermic_res_wall  heat flux through a two-layer brick+insulation wall, 1680 samples
                    (inputs: internal / external temperature, output: heat flux density)

Prior  : linear ARX (discrete thermal RC network) identified on the first half.
Missing: radiative loss (~T^4), lamp/actuator nonlinearity, moisture and
         convective effects that a linear RC network cannot represent.
Metric : free-running rollout on the held-out second half (same protocol as exp27).

run: python exps/exp28_thermal.py --seeds 3
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp27_industrial as I

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results/exp28_thermal.json")
    args = ap.parse_args()
    out = [I.run_case("heating_system", 1, 1, args, drop_time=False),
           I.run_case("thermic_res_wall", 2, 1, args, drop_time=False)]
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"args": vars(args), "cases": out}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
