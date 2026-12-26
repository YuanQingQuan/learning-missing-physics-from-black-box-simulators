"""Baseline inventory: every experiment's baselines, read from its own artifact.

Why a script and not a hand-written table
-----------------------------------------
A hand-maintained baseline table drifts from the artifacts within a week, and a
wrong baseline number silently rescales every claimed gain.  This script reads
each experiment's own JSON, pulls the baseline fields, and prints them with the
sample count.  Nothing here is typed in from memory.

Run: python exps/baseline_table.py [--md]
     --md writes BASELINES.md as well as printing.
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
REF = os.path.join(ROOT, "reference", "results")


def load(name):
    """Read a result artifact from the clean runs, then from the reference archive."""
    for base in (RES, REF):
        p = os.path.join(base, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    return None


def load_matrix(exp):
    """Per-seed records written by exps/cell_runner.py (the paper protocol)."""
    for base in (RES, REF):
        paths = sorted(glob.glob(os.path.join(base, "matrix", f"{exp}_s*.json")))
        if paths:
            return [json.load(open(p, encoding="utf-8")) for p in paths]
    return None


def stat(rows, key):
    """median [min, max] over rows where the key is a finite number."""
    v = [r[key] for r in rows
         if isinstance(r.get(key), (int, float)) and r[key] == r[key]]
    if not v:
        return None
    return st.median(v), min(v), max(v), len(v)


def fmt(s, p=4):
    if s is None:
        return "--"
    m, lo, hi, n = s
    return f"{m:.{p}f} [{lo:.{p}f},{hi:.{p}f}] n={n}"


def main():
    out = []
    w = out.append

    def head(title):
        w("")
        w("## " + title)
        w("")

    w("# 全部实验的对比基线（自动读自 results/*.json）")
    w("")
    w("所有数字由 `python exps/baseline_table.py` 从各实验自己的产物读出，未手工录入。")
    w("rel-L2 越低越好；NSE 越高越好。")

    # ---------------------------------------------------------------- ODE
    head("ODE：先验 / 黑箱 / 我们 / 符号回注（rel-L2，每格 3 seeds）")
    w("| 实验 | 系统 | 先验 base | 纯黑箱 | 我们 | 符号回注（test） |")
    w("|---|---|---|---|---|---|")
    sym = {}
    sym_path = None
    for base in (RES, REF):
        p = os.path.join(base, "symbolic_v4_adaptive.json")
        if os.path.exists(p):
            sym_path = p
            break
    if sym_path:
        for row in json.load(open(sym_path, encoding="utf-8")):
            pick = row["route_selected"]
            val = row[pick].get("test_reinj", row[pick].get("reinj"))
            sym.setdefault(row["exp"], []).append(val)
    meta = [
        ("exp1", "阻尼摆：先验缺 c·ω", "rel_l2_base", "rel_l2_blackbox",
         "rel_l2_ours", "sym"),
        ("exp2", "Lorenz–Stenflo：先验缺 w 耦合", "rel_l2_base", "rel_l2_blackbox",
         "rel_l2_ours", "sym"),
        ("exp3", "Sel'kov：仿射先验缺 x²y", "rel_l2_base", "rel_l2_blackbox",
         "rel_l2_ours", "sym"),
        ("exp4", "双摆：先验缺阻尼", "rel_l2_base", "rel_l2_blackbox",
         "rel_l2_ours", "sym"),
        ("exp5", "Morris–Lecar", "rel_l2_base", "rel_l2_blackbox",
         "rel_l2_ours", None),
    ]
    for exp, label, kb, kbb, ko, kr in meta:
        # The paper's ODE table is the cell_runner/matrix protocol, not the
        # legacy exp{1..5}.json single-script run (different RNG protocol).
        r = load_matrix(exp)
        if r is None:
            r = load(exp + ".json")
        if r is None:
            w(f"| {exp} | {label} | MISSING | | | |")
            continue
        cells = [fmt(stat(r, k), 4) if k else "--" for k in (kb, kbb, ko)]
        if kr == "sym" and sym.get(exp):
            vals = sym[exp]
            cells.append(fmt((st.median(vals), min(vals), max(vals), len(vals)), 4))
        else:
            cells.append("--")
        w(f"| {exp} | {label} | " + " | ".join(cells) + " |")
    w("")
    w("注：表中为 median [min,max]。exp5 的黑箱是长视界课程（矩阵协议），"
      "短视界结果另见 results/matrix/exp5_s*.json 与 REPORT 的说明；"
      "符号回注取 validation 选路线后的 test 值（symbolic_v4_adaptive.json）。")

    # ---------------------------------------------------------------- exp6-8
    head("exp6–exp8：结构性指标")
    r = load("exp6.json")
    if r:
        w("**exp6 食物链（KAN 先验）**")
        w("")
        w("| 指标 | base | ours |")
        w("|---|---|---|")
        w(f"| rel-L2 | {fmt(stat(r,'rel_l2_base'))} | {fmt(stat(r,'rel_l2_ours'))} |")
        w(f"| 周期相对误差 | {fmt(stat(r,'period_relerr_base'))} | "
          f"{fmt(stat(r,'period_relerr_ours'))} |")
        w("")
    r = load("exp7.json")
    if r:
        w("**exp7 一维 Euler 激波**（TV/激波宽度/极值都应与参考接近，不是越小越好）")
        w("")
        w("| 指标 | 参考 | base | ours |")
        w("|---|---|---|---|")
        for lbl, k, kr in (("rel-L2", "rel_l2", None), ("TV", "tv", "tv_ref"),
                           ("激波宽度", "shock_width", "shock_width_ref"),
                           ("极值", "extrema", "extrema_ref")):
            ref = stat(r, kr)[0] if kr and stat(r, kr) else None
            rs = f"{ref:.4f}" if ref is not None else "--"
            w(f"| {lbl} | {rs} | {fmt(stat(r,k+'_base'))} | {fmt(stat(r,k+'_ours'))} |")
        w("")
    r = load("exp8_summary_3seeds.json")
    if r:
        w("**exp8 FitzHugh–Nagumo 2×2 factorial（3 seeds × 14 grid × 4 arms）**")
        w("")
        w("| 指标 | 数值 |")
        w("|---|---|")
        w(f"| arm-level records | {r['n_records']} |")
        w(f"| curriculum long 优于 short | {r['curriculum']['wins']}/{r['curriculum']['total']} |")
        for c in ("add", "alt"):
            d = r["curriculum"]["by_coupling"][c]["ratio"]
            w(f"| median long/short ratio（{c}） | {d['median']:.4f} [{d['min']:.4f},{d['max']:.4f}] |")
        for c in r["coupling"]:
            w(f"| alternating/additive ratio（{c['horizon']}） | "
              f"{c['ratio_alt_over_add']['median']:.3f}；alt 胜 {c['alternating_wins']}/{c['total']} |")
        w("")
        w("注：ratio <1 表示分子臂误差更低。curriculum 是稳健主效应；alternating coupling 的收益不稳定，seed 1 在 long horizon 反转。")
        w("")

    # ---------------------------------------------------------------- PDE
    head("PDE：exp9 / exp10 / exp13 / exp15")
    r = load("exp9.json")
    if r:
        w("**exp9 二维 NS**")
        w("")
        w("| seed | 配置 | rel-L2 base | rel-L2 ours | 谱误差 base | 谱误差 ours | Z base | Z ours | Z 参考 |")
        w("|---|---|---|---|---|---|---|---|---|")
        for x in r:
            w(f"| {x['seed']} | {x['closure']} aux={x['aux_weight']} | {x['rel_l2_base']:.4f} | "
              f"{x['rel_l2_ours']:.4f} | {x['spectrum_relerr_base']:.4f} | "
              f"{x['spectrum_relerr_ours']:.4f} | {x['enstrophy_base']:.3f} | "
              f"{x['enstrophy_ours']:.3f} | {x['enstrophy_ref']:.3f} |")
        w("")
    r = load("exp10.json")
    if r:
        w("**exp10 Kolmogorov 二维 NS**")
        w("")
        w("| seed | rel-L2 base | rel-L2 ours | avg斜率 ref [5,15] | base | ours | avg斜率 ref [20,42] | base | ours |")
        w("|---|---|---|---|---|---|---|---|---|")
        for x in r:
            def g(k):
                return x.get(k, x.get(k.replace("slope_avg_", "slope_"), float("nan")))
            w(f"| {x['seed']} | {x['rel_l2_base']:.4f} | {x['rel_l2_ours']:.4f} | "
              f"{g('slope_avg_ref_5_15'):.4f} | {g('slope_avg_base_5_15'):.4f} | {g('slope_avg_ours_5_15'):.4f} | "
              f"{g('slope_avg_ref_20_42'):.4f} | {g('slope_avg_base_20_42'):.4f} | {g('slope_avg_ours_20_42'):.4f} |")
        vals = [x['rel_l2_ours'] for x in r]
        base = [x['rel_l2_base'] for x in r]
        w("")
        w(f"rel-L2 median：base {st.median(base):.4f}，ours {st.median(vals):.4f}；n={len(r)}。")
        w("")
        w("注：表内斜率使用 shell-averaged `E(k)`；历史 shell-sum 估计器会把拟合斜率系统性抬高约 +1。`[20,42]` 是 128² 2/3 dealias 限制内的最宽物理带，`[20,50]` 会混入截断壳层，因此不作为主判据。exp10 的三个 seeds 共用同一缓存 DNS 参考实现；seed 变化覆盖网络初始化与 minibatch 顺序，不是独立的湍流 realization。")
        w("")
    r = load("exp13.json")
    if r:
        w("**exp13 Lorenz-96 次网格闭合**")
        w("")
        w("| seed | rel-L2 base | ours | 黑箱 | 气候 std 参考 | base | ours | 黑箱 |")
        w("|---|---|---|---|---|---|---|---|")
        for x in r:
            w(f"| {x['seed']} | {x['rel_l2_base']:.4f} | {x['rel_l2_ours']:.4f} | "
              f"{x['rel_l2_bb']:.4f} | {x['climate_ref']['std']:.3f} | "
              f"{x['climate_base']['std']:.3f} | {x['climate_ours']['std']:.3f} | "
              f"{x['climate_bb']['std']:.3f} |")
        w("")
    r = load("exp15.json")
    if r:
        w("**exp15 KdV 孤子**")
        w("")
        w("| seed | rel-L2 base | ours | 黑箱 |")
        w("|---|---|---|---|")
        for x in r:
            w(f"| {x['seed']} | {x['rel_l2_base']:.4f} | {x['rel_l2_ours']:.4f} | "
              f"{x['rel_l2_bb']:.4f} |")
        w("")

    # ---------------------------------------------------------------- real data
    head("真实数据：电池（MSE，越低越好；rated SoC 口径）")
    v2 = load("exp11_v2.json")
    v4 = load("exp11_v4.json")
    b5 = load("exp11_basis.json")
    if v2:
        w("**exp11 v2**")
        w("")
        w("| seed | cycle150 先验 | 黑箱 | 泄漏黑箱 | 我们 | 18循环 先验 | 黑箱 | 我们 |")
        w("|---|---|---|---|---|---|---|---|")
        for x in v2:
            c = x["cycle150_mse_rated"]
            w(f"| {x['seed']} | {c['base']:.4e} | {c['bb']:.4e} | "
              f"{c.get('bb_leak', float('nan')):.4e} | {c['ours']:.4e} | "
              f"{x['mean_base']:.4f} | {x['mean_bb']:.4f} | {x['mean_ours']:.4f} |")
        w("")
    if v4:
        w("**exp11 v4（显式老化结构）**")
        w("")
        w("| seed | cycle150 先验 | 黑箱 | 我们 | 18循环 我们 | 逐循环胜黑箱 |")
        w("|---|---|---|---|---|---|")
        for x in v4:
            c = x["cycle150_mse_rated"]
            w(f"| {x['seed']} | {c['base']:.4e} | {c['bb']:.4e} | {c['ours']:.4e} | "
              f"{x['mean_ours']:.4f} | {x['wins_vs_bb']}/{len(x['rows'])} |")
        w("")
    if b5:
        w("**exp11 v5（多项式基，次数由验证集选）**")
        w("")
        w("| seed | 选中次数 | cycle150 我们 | 18循环 我们 | 逐循环胜先验 |")
        w("|---|---|---|---|---|")
        for x in b5:
            s = x["selected"]
            w(f"| {x['seed']} | {x['selected_degree']} | {s['mlp_c150']:.4e} | "
              f"{s['mlp_18']:.4f} | {s['wins_vs_prior']}/18 |")
        w("")
    a = load("exp11_audit.json")
    if a:
        w("同一循环上的族容量 oracle（cycle 150，任何方法的上界）：")
        w("")
        o = a["oracle_by_family"]["150"]
        w("| 族 | MSE |")
        w("|---|---|")
        for k, lb in (("affine_in_V", "仿射-in-V（v4 基）"),
                      ("ocv_shift", "OCV 平移"), ("ocv_affine_arg", "OCV 参数仿射"),
                      ("polyV3", "多项式-in-V 3 次"), ("polyV5", "多项式-in-V 5 次")):
            w(f"| {lb} | {o[k]:.3e} |")
        w("")

    head("真实数据：跨电芯零样本（B0005 → 未见电芯）")
    r = load("exp14.json")
    if r:
        w("| 目标电芯 | 先验 | 目标自标定 | 我们 | 纯黑箱 | 后段 我们 | 后段 黑箱 | 胜先验 | 胜黑箱 |")
        w("|---|---|---|---|---|---|---|---|---|")
        for t in r[0]["targets"]:
            w(f"| {t['cell']} | {t['mean_base']:.4f} | {t['mean_selfcal']:.4f} | "
              f"{t['mean_ours']:.4f} | {t['mean_bb']:.4f} | {t['late_ours']:.4f} | "
              f"{t['late_bb']:.4f} | {t['wins_vs_base']} | {t['wins_vs_bb']} |")
        w("")

    head("真实数据：CAMELS 径流（NSE，越高越好）")
    r = load("exp12.json")
    if r:
        w("**同流域**")
        w("")
        w("| 流域 | seed | 物理先验 | Transformer | 我们 |")
        w("|---|---|---|---|---|")
        for x in r:
            w(f"| {x['basin']} | {x['seed']} | {x['base']['NSE']:.3f} | "
              f"{x['transformer']['NSE']:.3f} | {x['ours']['NSE']:.3f} |")
        w("")
    p = load("exp12_pub.json")
    if p:
        w("**跨流域零样本迁移**")
        w("")
        w("| 流域 | 先验 | Transformer | 迁移 | strict-PUB | 强标定先验 | 强标定迁移 |")
        w("|---|---|---|---|---|---|---|")
        for x in p:
            w(f"| {x['basin']} | {x['base']['NSE']:.3f} | {x['transformer']['NSE']:.3f} | "
              f"{x['transferred']['NSE']:.3f} | {x['strict_pub']['NSE']:.3f} | "
              f"{x['base_strongcal']['NSE']:.3f} | {x['transferred_strongcal']['NSE']:.3f} |")
        w("")

    head("核心技术对照：exp20 多乘积外推（3 seeds，同先验预算加性为基准）")
    r = load("exp20_summary_3seeds.json")
    if r:
        w("| 系统 | scheme | prior calls | rollout median | ratio median | 胜同预算加性 |")
        w("|---|---|---|---|---|---|")
        for x in r["aggregate"]:
            w(f"| {x['exp']} | {x['scheme']} | {x['prior_calls']} | "
              f"{x['rollout']['median']:.5f} | {x['ratio_vs_budget_matched_additive']['median']:.3f}× | "
              f"{x['wins_vs_budget_matched_additive']}/{x['total']} |")
        w("")
        w("ratio <1 表示 multi-product 优于同 prior-call budget 的 additive。exp3 的 seed0 单调恶化不能外推成 3-seed 定律；seed2 呈重尾失稳。")
        w("")

    head("部分观测与侵入式上界：exp17 / exp21（3 seeds）")
    r = load("exp17_summary_3seeds.json")
    if r:
        w("**exp17 Observe-then-Correct（corrected protocol）**")
        w("")
        w("| system | window | observer median | WindowAR median | gain vs blackbox | 全胜 |")
        w("|---|---|---|---|---|---|")
        for c in r["cells"]:
            for ww in ("W2", "W4", "W8"):
                d = c[ww]
                w(f"| {c['system']} | {ww} | {d['rel_obs']['median']:.4f} | "
                  f"{d['rel_bb']['median']:.4f} | {d['gain_vs_blackbox']['median']:.2f}× | "
                  f"{'3/3' if d['beats_blackbox_all'] else '否'} |")
        w("")
        w("| system | full-obs median | noalg/alg median ratio | noalg 全部更差 |")
        w("|---|---|---|---|")
        for c in r["cells"]:
            ab = c["no_algebraic_warm_start_ablation"]
            w(f"| {c['system']} | {c['full_obs_upper']['rel_obs']['median']:.5f} | "
              f"{ab['ratio_noalg_over_alg']['median']:.2f}× | {'是' if ab['noalg_worse_all'] else '否'} |")
        w("")
    r = load("exp21_summary.json")
    if r:
        w("**exp21 blackbox vs intrusive grad-through（matched arms）**")
        w("")
        w("| system | blackbox median | intrusive median | blackbox/intrusive | per-seed ratio |")
        w("|---|---|---|---|---|")
        for c in r["systems"]:
            ratios = " / ".join(f"{p['ratio_blackbox_over_intrusive']:.3f}" for p in c["paired"])
            w(f"| {c['system']} | {c['blackbox_oracle']['median']:.5f} | "
              f"{c['intrusive_grad']['median']:.5f} | {c['ratio_blackbox_over_intrusive']['median']:.3f} | {ratios} |")
        w("")
        w("KdV 两臂均为 detach_every=10 的截断反传对照；pendulum 显示侵入式梯度仍有明显优势，不能写成普遍逼近可微上界。")
        w("")

    head("可辨识性相图：exp16（系数误差 <0.10 的格数）")
    a = load("exp16_phase_agg.json")
    if a:
        w("| 条件 | 可恢复格 | 总格 |")
        w("|---|---|---|")
        for k, v in a.items():
            w(f"| {k} | {v['recoverable_cells']} | {v['total_cells']} |")

    txt = "\n".join(out) + "\n"
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(txt.encode("utf-8"))
    else:
        print(txt)
    if "--md" in sys.argv:
        path = os.path.join(ROOT, "BASELINES.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
        print("[done]", path)


if __name__ == "__main__":
    main()
