# -*- coding: utf-8 -*-
"""
精简组合消融（剔除拖后腿的 Method 2）+ v1.5 对齐多原点滚动验证（Rolling-Origin）
严格 4/30 口径 + 零新增外部数据 + 复用 run_literature_methods_test.py 的面板与评测函数
测试组：
  - 0_基准_Compact18: Compact_18项 + balanced + 无单调约束
  - A_单3c: Compact_18项 + 原始先验 + 单调GBDT
  - B_3c+1: Compact_18项 + 截面分位秩 + 原始先验 + 单调GBDT
  - C_3c+4: Compact_18 + Shumway(22项) + 原始先验 + 单调GBDT
  - D_3c+1+4: Compact_18 + Shumway(22项) + 截面分位秩 + 原始先验 + 单调GBDT
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from run_literature_methods_test import (
    SEED,
    COMPACT_CONT,
    COMPACT_BIN,
    EXP4_CONT,
    MONO_SIGN,
    OUT_DIR,
    load_panel,
    prep_standard,
    prep_cs_rank,
    prep_tree_raw,
    top5_stats,
    boot_vs_roa,
    eval_experiment,
)

warnings.filterwarnings("ignore")


def run_rolling_for_configs(df: pd.DataFrame, configs: list[tuple]):
    """Exact v1.5 Rolling-Origin test: W1 (2020-2023), W2 uncond (2020-2022)."""
    schemes = [
        ("W1", "y_w1_roll", "w1_end", 1, [2020, 2021, 2022, 2023]),
        ("W2", "y_w2_roll", "w2_end", 2, [2020, 2021, 2022]),
    ]
    by_year_rows = []
    summary_rows = []

    for exp_name, cont_cols, bin_cols, use_cs_rank, class_weight, use_mono_gbdt in configs:
        feats = cont_cols + bin_cols
        mono_vec = [MONO_SIGN.get(f, 0) for f in feats] if use_mono_gbdt else None
        for win, ycol, end_col, h, origins in schemes:
            sub = df[df[ycol].notna()].copy()
            pooled_parts = []
            for origin in origins:
                cutoff = origin - h - 1
                val_years = [cutoff - 1, cutoff]
                train_max = val_years[0] - h - 1
                train_years = list(range(2012, train_max + 1))

                tr = sub["year"].isin(train_years).to_numpy()
                va = sub["year"].isin(val_years).to_numpy()
                te = (sub["year"] == origin).to_numpy()
                trv = tr | va
                y = sub[ycol].astype(int).to_numpy()
                X = sub[feats].astype(float)

                assert sub.loc[tr, end_col].max() < sub.loc[va, "dt"].min()
                assert sub.loc[va, end_col].max() < sub.loc[te, "dt"].min()

                if use_cs_rank:
                    Xtr_l, Xva_l = prep_cs_rank(sub.iloc[tr], sub.iloc[va], cont_cols, bin_cols)
                    Xtrv_l, Xte_l = prep_cs_rank(sub.iloc[trv], sub.iloc[te], cont_cols, bin_cols)
                    Xtr_t, Xva_t = Xtr_l, Xva_l
                    Xtrv_t, Xte_t = Xtrv_l, Xte_l
                else:
                    Xtr_l, Xva_l = prep_standard(X.iloc[tr], X.iloc[va], cont_cols)
                    Xtrv_l, Xte_l = prep_standard(X.iloc[trv], X.iloc[te], cont_cols)
                    Xtr_t, Xva_t = prep_tree_raw(X.iloc[tr], X.iloc[va])
                    Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])

                s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

                # L2 LR
                best_c, best_ap = 0.05, -1.0
                for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                    ap = average_precision_score(
                        y[va],
                        LogisticRegression(C=C, class_weight=class_weight, max_iter=1000, random_state=SEED)
                        .fit(Xtr_l, y[tr])
                        .predict_proba(Xva_l)[:, 1],
                    )
                    if ap > best_ap:
                        best_ap, best_c = ap, C
                s_lr = (
                    LogisticRegression(C=best_c, class_weight=class_weight, max_iter=1000, random_state=SEED)
                    .fit(Xtrv_l, y[trv])
                    .predict_proba(Xte_l)[:, 1]
                )

                # L1 LR
                best_l1c, best_ap = 0.05, -1.0
                for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
                    ap = average_precision_score(
                        y[va],
                        LogisticRegression(
                            penalty="l1", solver="liblinear", C=C,
                            class_weight=class_weight, max_iter=1000, random_state=SEED,
                        )
                        .fit(Xtr_l, y[tr])
                        .predict_proba(Xva_l)[:, 1],
                    )
                    if ap > best_ap:
                        best_ap, best_l1c = ap, C
                s_l1 = (
                    LogisticRegression(
                        penalty="l1", solver="liblinear", C=best_l1c,
                        class_weight=class_weight, max_iter=1000, random_state=SEED,
                    )
                    .fit(Xtrv_l, y[trv])
                    .predict_proba(Xte_l)[:, 1]
                )

                # HGBDT
                best_gb, best_ap = (2, 20), -1.0
                for d, lf in [(2, 20), (2, 40), (3, 30)]:
                    ap = average_precision_score(
                        y[va],
                        HistGradientBoostingClassifier(
                            max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                            class_weight=class_weight, monotonic_cst=mono_vec, random_state=SEED,
                        )
                        .fit(Xtr_t, y[tr])
                        .predict_proba(Xva_t)[:, 1],
                    )
                    if ap > best_ap:
                        best_ap, best_gb = ap, (d, lf)
                s_gb = (
                    HistGradientBoostingClassifier(
                        max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
                        class_weight=class_weight, monotonic_cst=mono_vec, random_state=SEED,
                    )
                    .fit(Xtrv_t, y[trv])
                    .predict_proba(Xte_t)[:, 1]
                )

                s_blend = 0.5 * pd.Series(s_lr).rank(pct=True).to_numpy() + 0.5 * pd.Series(s_gb).rank(pct=True).to_numpy()

                part = sub.loc[te, ["year", "symbol", ycol]].copy()
                part["M1_-ROA"] = s_roa
                part["M2_L2_LR"] = s_lr
                part["M2b_L1_LR"] = s_l1
                part["M4_GBDT"] = s_gb
                part["M5_Blend_LR_GB"] = s_blend
                pooled_parts.append(part)

                for mname in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M4_GBDT", "M5_Blend_LR_GB"]:
                    by_year_rows.append({
                        "exp": exp_name,
                        "n_feats": len(feats),
                        "window": win,
                        "origin": origin,
                        "n": int(te.sum()),
                        "pos": int(y[te].sum()),
                        "model": mname,
                        "AP": round(float(average_precision_score(y[te], part[mname])), 4),
                        "AUC": round(float(roc_auc_score(y[te], part[mname])), 4),
                    })

            pooled = pd.concat(pooled_parts, ignore_index=True)
            yp = pooled[ycol].astype(int).to_numpy()
            models = ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M4_GBDT", "M5_Blend_LR_GB"]
            scores_p = {m: pooled[m].to_numpy(dtype=float) for m in models}
            boot_p = boot_vs_roa(pooled, scores_p, yp)

            yr_df = pd.DataFrame([r for r in by_year_rows if r["exp"] == exp_name and r["window"] == win])
            for mname in models:
                aps_yr = yr_df.loc[yr_df["model"] == mname, "AP"]
                hits, rec = top5_stats(pooled, scores_p[mname], ycol)
                if mname == "M1_-ROA":
                    d_ap, cilo, cihi, pfmt, padd1, sig05 = 0.0, 0.0, 0.0, "-", np.nan, False
                else:
                    d_ap, cilo, cihi, pfmt, padd1, sig05, _ = boot_p[mname]
                summary_rows.append({
                    "exp": exp_name,
                    "n_feats": len(feats),
                    "window": win,
                    "n_origins": len(origins),
                    "pooled_n": len(pooled),
                    "pooled_pos": int(yp.sum()),
                    "model": mname,
                    "AP_mean": round(float(aps_yr.mean()), 4),
                    "AP_sd": round(float(aps_yr.std(ddof=1)), 4),
                    "AP_min": round(float(aps_yr.min()), 4),
                    "AP_max": round(float(aps_yr.max()), 4),
                    "pooled_AP": round(float(average_precision_score(yp, scores_p[mname])), 4),
                    "pooled_AUC": round(float(roc_auc_score(yp, scores_p[mname])), 4),
                    "pooled_top5_hits": hits,
                    "pooled_top5_rec": rec,
                    "pooled_delta_vs_ROA": d_ap,
                    "ci_low": cilo,
                    "ci_high": cihi,
                    "p_boot_fmt": pfmt,
                    "p_boot_add1": padd1,
                    "sig_005": sig05,
                })

    return pd.DataFrame(by_year_rows), pd.DataFrame(summary_rows)


def main():
    df = load_panel()
    configs = [
        ("0_基准_Compact18", COMPACT_CONT, COMPACT_BIN, False, "balanced", False),
        ("A_单3c_原始先验+单调GBDT", COMPACT_CONT, COMPACT_BIN, False, None, True),
        ("B_3c+1_分位秩+原始先验+单调GBDT", COMPACT_CONT, COMPACT_BIN, True, None, True),
        ("C_3c+4_Shumway+原始先验+单调GBDT", COMPACT_CONT + EXP4_CONT, COMPACT_BIN, False, None, True),
        ("D_3c+1+4_精简全优组合", COMPACT_CONT + EXP4_CONT, COMPACT_BIN, True, None, True),
    ]

    # Part A: v1.5 Original Splits
    v15_rows = []
    for args in configs:
        print("Part A (v1.5 splits):", args[0])
        v15_rows.extend(eval_experiment(df, *args))
    pd.DataFrame(v15_rows).to_csv(OUT_DIR / "pruned_combo_v15_splits.csv", index=False, encoding="utf-8-sig")

    # Part B: Rolling-Origin Validation
    print("Part B (Rolling-Origin)...")
    by_yr, summ = run_rolling_for_configs(df, configs)
    by_yr.to_csv(OUT_DIR / "pruned_combo_rolling_by_year.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(OUT_DIR / "pruned_combo_rolling_summary.csv", index=False, encoding="utf-8-sig")
    print("Done! Saved pruned_combo_*.csv")


if __name__ == "__main__":
    main()
