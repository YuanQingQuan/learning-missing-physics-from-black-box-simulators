import json, os, statistics as st
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
KEYS = ["rel_l2_base", "rel_l2_blackbox", "rel_l2_ours", "rel_l2_reinjected",
        "rel_l2_base_v1_full", "rel_l2_blackbox_v1_full", "rel_l2_ours_v1_full"]


def ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)


rows = []
SRC = {"exp8": "exp8_rerun_1seed", "exp10": "exp10_v1", "exp11": "exp11_v2"}
for tag in [f"exp{i}" for i in range(1, 20)]:
    if tag == "exp16":
        p = os.path.join(RES, "exp16_phase.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            clean = [r["rel_l2_reinjected"] for r in d
                     if r["sigma"] == 0.0 and r["m"] == 1 and r["T"] == 600 and r["A"] == 1.0]
            agg = json.load(open(os.path.join(RES, "exp16_phase_agg.json"), encoding="utf-8"))
            frac = st.mean([v["recoverable_cells"] / v["total_cells"] for v in agg.values()])
            print(f"exp16 phase: clean-cell reinj rel={st.mean(clean):.4f}, "
                  f"recoverable fraction={frac:.3f}")
            rows.append(("exp16_clean_reinj", 3, "", "", f"{st.mean(clean):.6f}", "", "", "", ""))
        continue
    if tag == "exp17":
        p = os.path.join(RES, "exp17.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for name in ["ls", "pend"]:
                sub = [r for r in d if r["system"] == name and r["W"] == 4 and not r["full_obs"]]
                if sub:
                    mb = st.mean([r["rel_base"] for r in sub])
                    mbb = st.mean([r["rel_bb"] for r in sub])
                    mo = st.mean([r["rel_obs"] for r in sub])
                    print(f"exp17 {name} W4: base={mb:.4f} bb={mbb:.4f} ours={mo:.4f}")
                    rows.append((f"exp17_{name}_obs", len(sub), f"{mb:.6f}", f"{mbb:.6f}",
                                 f"{mo:.6f}", "", "", "", ""))
        continue
    if tag == "exp18":
        p = os.path.join(RES, "exp18.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            mb = st.mean([r["rel_base"] for r in d])
            mbb = st.mean([r["rel_bb"] for r in d])
            mo = st.mean([r["rel_ours"] for r in d])
            print(f"exp18 gray-scott: base={mb:.4f} bb={mbb:.4f} ours={mo:.4f}")
            rows.append(("exp18", len(d), f"{mb:.6f}", f"{mbb:.6f}", f"{mo:.6f}", "", "", "", ""))
        continue
    if tag == "exp19":
        p = os.path.join(RES, "exp19.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for win, kb, ko in [("early", "rel_base_early", "rel_early"),
                                ("late", "rel_base_late", "rel_late")]:
                sub = [r for r in d if r["use_tau"]]
                sub0 = [r for r in d if not r["use_tau"]]
                mb = st.mean([r[kb] for r in sub])
                mo = st.mean([r[ko] for r in sub])
                mab = st.mean([r[ko] for r in sub0]) if sub0 else float("nan")
                print(f"exp19 {win}: base={mb:.4f} no_tau={mab:.4f} with_tau={mo:.4f}")
                rows.append((f"exp19_{win}", len(sub), f"{mb:.6f}",
                             f"{mab:.6f}" if sub0 else "", f"{mo:.6f}", "", "", "", ""))
        continue
    p = os.path.join(RES, f"{SRC.get(tag, tag)}.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p, encoding="utf-8"))
    if tag == "exp8":
        # selector-protocol seed0 rerun; means stored at top level
        r0 = d[0]
        print("exp8 (selector seed0)", f"base={r0['mean_base']:.4f}",
              f"greybox={r0['mean_greybox']:.4f}", f"ours={r0['mean_ours']:.4f}",
              f"frac={r0['frac_base_over_1']:.4f}")
        rows.append(("exp8", 1, f"{r0['mean_base']:.6f}", f"{r0['mean_greybox']:.6f}",
                     f"{r0['mean_ours']:.6f}", "", "", "", ""))
        continue
    if tag == "exp11":
        r0 = d[0]
        print("exp11", f"base={r0['mean_base']:.4f} bb={r0['mean_bb']:.4f} ours={r0['mean_ours']:.4f}")
        rows.append(("exp11_rmse", len(d), f"{r0['mean_base']:.6f}", f"{r0['mean_bb']:.6f}",
                     f"{r0['mean_ours']:.6f}", "", "", "", ""))
        continue
    if tag in ("exp13", "exp15"):
        mb = ms([r["rel_l2_base"] for r in d])[0]
        mbb = ms([r["rel_l2_bb"] for r in d])[0]
        mo = ms([r["rel_l2_ours"] for r in d])[0]
        print(tag, f"base={mb:.4f} bb={mbb:.4f} ours={mo:.4f}")
        rows.append((tag, len(d), f"{mb:.6f}", f"{mbb:.6f}", f"{mo:.6f}", "", "", "", ""))
        continue
    if tag == "exp14":
        tg = d[0]["targets"]
        mb = float(st.mean([r["mean_base"] for r in tg]))
        mbb = float(st.mean([r["mean_bb"] for r in tg]))
        mo = float(st.mean([r["mean_ours"] for r in tg]))
        print("exp14 cross-cell", f"base={mb:.4f} bb={mbb:.4f} ours={mo:.4f}")
        rows.append(("exp14_rmse", len(tg), f"{mb:.6f}", f"{mbb:.6f}", f"{mo:.6f}", "", "", "", ""))
        continue
    if tag == "exp12":
        # nested: base / transformer / ours each carry NSE, KGE, PBIAS
        keys = ["NSE", "KGE", "PBIAS"]
        for k in keys:
            for role in ("base", "transformer", "ours"):
                v = [r[role][k] for r in d]
                mean, sd = ms(v)
                print(f"exp12 {role} {k}: {mean:.4f} +/- {sd:.4f} (n={len(v)})")
        rows.append(("exp12_nse", len(d),
                     f"{ms([r['base']['NSE'] for r in d])[0]:.6f}",
                     f"{ms([r['transformer']['NSE'] for r in d])[0]:.6f}",
                     f"{ms([r['ours']['NSE'] for r in d])[0]:.6f}",
                     "", "", "", ""))
        continue
    out = {k: ms([r[k] for r in d if isinstance(r.get(k), (int, float))]) for k in KEYS}
    print(tag, "seeds", [r.get("seed") for r in d],
          " | ".join(f"{k}={v[0]:.4f}" for k, v in out.items() if v[0] is not None))
    rows.append((tag, len(d), *[f"{out[k][0]:.6f}" if out[k][0] is not None else "" for k in KEYS]))

with open(os.path.join(RES, "summary_table_v2.csv"), "w", encoding="utf-8") as f:
    f.write("exp,n_seeds," + ",".join(KEYS) + "\n")
    for r in rows:
        f.write(",".join(str(x) for x in r) + "\n")
