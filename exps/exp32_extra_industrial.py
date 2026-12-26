"""exp32 - the two remaining DaISy industrial records, same pipeline as exp27.

winding  : industrial web-winding test rig, 2500 samples @0.1 s, 5 in / 2 out
           (reel speeds + motor current setpoints -> web tensions T1, T3).
dryer2   : industrial dryer, 867 samples @10 s, 3 in / 3 out
           (fuel flow, exhaust fan, feed rate -> dry bulb, wet bulb, moisture).
Prior    : linear ARX identified by LS on the first half (SYSID baseline).
Missing  : web elasticity / friction coupling (winding); wet-bulb and moisture
           nonlinearity (dryer).
Metric   : free-running rollout on the held-out second half.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp27_industrial as I

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="results/exp32_extra_industrial.json")
    args = ap.parse_args()

    out = []
    args.T = 150
    out.append(I.run_case("winding", 5, 2, args, drop_time=False))
    args.T = 60
    out.append(I.run_case("dryer2", 3, 3, args, drop_time=True))
    with open(os.path.join(ROOT, args.out), "w") as fh:
        json.dump({"args": vars(args), "cases": out}, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

