# -*- coding: utf-8 -*-
"""
严格数据泄露审计与修复验证脚本（针对 B_3c+1 方案）
审计并修复 3 处潜在微泄露点：
  1. roa_ind_adj 行业中位数：原版在过滤 disc_dt < dt 前按 (year, ind_sec) 计算，可能混入 4/30 后晚披露公司。
     修复：仅使用 disc_dt < dt 且 in_main_sample 的 4/30 可见样本计算行业中位数。
  2. W2 条件分析 (y_w2_cond) 的截面分位秩：原版在剔除第1年ST/退市公司后的 sub_te 上算 rank，
     分母略微依赖第1年未来结果。
     修复：统一在 4/30 当日全部可见在险样本 (base_ok) 上计算年内截面分位秩，再按口径取子集。
  3. M5_Blend_LR_GB 在 v1.5 双测试年（如 2022+2023）上的 rank 融合：原版对两年合并做 rank(pct=True)，
     导致 2022 年样本的融合排名依赖 2023 年测试集分数。
     修复：严格按每个测试年内部 groupby('year').rank(pct=True) 融合。
同时对所有时间边界执行硬断言检查。
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from run_literature_methods_test import (
    SEED,
    COMPACT_CONT,
    COMPACT_BIN,
    MONO_SIGN,
    OUT_DIR,
    load_panel,
    top5_stats,
    boot_vs_roa,
)

warnings.filterwarnings("ignore")


def audit_and_fix_panel() -> tuple[pd.DataFrame, dict]:
    df = load_panel()
    stats = {}

    # 1. Check how many rows had disc_dt >= dt when roa_ind_adj was computed
    disc_ok = df["disc_dt"].notna() & (df["disc_dt"] < df["dt"])
    late_rows = int((~disc_ok & df["in_main_sample"]).sum())
    stats["late_or_missing_disc_in_main"] = late_rows

    # Recompute roa_ind_adj strictly using 4/30 observable main-sample firms (disc_dt < dt)
    obs_mask = df["in_main_sample"] & disc_ok
    med_map = (
        df.loc[obs_mask]
        .groupby(["year", "ind_sec"])["roa"]
        .median()
        .rename("_ind_med_strict")
    )
    df = df.merge(med_map, on=["year", "ind_sec"], how="left")
    df["roa_ind_adj_strict"] = df["roa"] - df["_ind_med_strict"]
    diff_max = float((df.loc[obs_mask, "roa_ind_adj"] - df.loc[obs_mask, "roa_ind_adj_strict"]).abs().max())
    diff_mean = float((df.loc[obs_mask, "roa_ind_adj"] - df.loc[obs_mask, "roa_ind_adj_strict"]).abs().mean())
    stats["roa_ind_adj_max_abs_diff"] = round(diff_max, 6)
    stats["roa_ind_adj_mean_abs_diff"] = round(diff_mean, 6)
    df["roa_ind_adj"] = df["roa_ind_adj_strict"]

    # 2. Precompute within-year cross-sectional rank STRICTLY on 4/30 observable at-risk universe (base_roll)
    # Note: base_roll depends ONLY on in_main_sample, timing_status=='正常', disc_dt < dt, and event not <= dt.
    # Zero future outcome (w1_pos / delist_by_d1) is used in the ranking universe!
    timing_ok = df["timing_status"] == "正常"
    left_censor = df["event"].notna() & (df["event"] <= df["dt"])
    univ_430 = df["in_main_sample"] & timing_ok & disc_ok & (~left_censor)
    stats["univ_430_rows"] = int(univ_430.sum())

    for col in COMPACT_CONT:
        rcol = f"_rank_{col}"
        df[rcol] = np.nan
        df.loc[univ_430, rcol] = (
            df.loc[univ_430].groupby("year")[col].rank(pct=True) * 2.0 - 1.0
        ).fillna(0.0)

    # Hard assertion: every labeled row in y_w1 / y_w2_uncond / y_w2_cond has disc_dt < dt and event > dt (if notna)
    for ycol in ["y_w1", "y_w2_uncond", "y_w2_cond", "y_w1_roll", "y_w2_roll"]:
        m = df[ycol].notna()
        assert (df.loc[m, "disc_dt"] < df.loc[m, "dt"]).all(), f"disc_dt violation in {ycol}"
        ev = df.loc[m, "event"]
        dt_m = df.loc[m, "dt"]
        assert (ev.isna() | (ev > dt_m)).all(), f"left_censor violation in {ycol}"

    return df, stats


def get_rank_xy(sub_tr: pd.DataFrame, sub_te: pd.DataFrame):
    rank_cols = [f"_rank_{c}" for c in COMPACT_CONT]
    tr_out = sub_tr[rank_cols + COMPACT_BIN].copy().astype(float)
    te_out = sub_te[rank_cols + COMPACT_BIN].copy().astype(float)
    for c in rank_cols:
        tr_out[c] = tr_out[c].fillna(0.0)
        te_out[c] = te_out[c].fillna(0.0)
    for c in COMPACT_BIN:
        med = float(sub_tr[c].median()) if sub_tr[c].notna().any() else 0.0
        tr_out[c] = tr_out[c].fillna(med)
        te_out[c] = te_out[c].fillna(med)
    return tr_out.to_numpy(dtype=float), te_out.to_numpy(dtype=float)


def within_year_blend(years: pd.Series, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    tmp = pd.DataFrame({"year": years.to_numpy(), "s1": s1, "s2": s2})
    r1 = tmp.groupby("year")["s1"].rank(pct=True).to_numpy()
    r2 = tmp.groupby("year")["s2"].rank(pct=True).to_numpy()
    return 0.5 * r1 + 0.5 * r2


def run_strict_b3c1(df: pd.DataFrame) -> pd.DataFrame:
    feats = COMPACT_CONT + COMPACT_BIN
    mono_vec = [MONO_SIGN.get(f, 0) for f in feats]
    specs = [
        ("W1", "主口径(4/30)", "y_w1", "w1_end", [2015, 2016, 2017, 2018, 2020], [2022, 2023],
         [([2015], [2017]), ([2015, 2016], [2018]), ([2015, 2016, 2017, 2018], [2020])]),
        ("W2", "主口径(未条件)", "y_w2_uncond", "w2_end", [2014, 2015, 2018], [2021, 2022],
         [([2014], [2017]), ([2014, 2015], [2018])]),
        ("W2", "条件分析(条件在险)", "y_w2_cond", "w2_end", [2014, 2015, 2018], [2021, 2022],
         [([2014], [2017]), ([2014, 2015], [2018])]),
    ]
    rows = []
    for win, slabel, ycol, end_col, refit_years, te_years, cv_folds in specs:
        sub = df[df[ycol].notna()].copy()
        trv = sub["year"].isin(refit_years).to_numpy()
        te = sub["year"].isin(te_years).to_numpy()
        y = sub[ycol].astype(int).to_numpy()

        # Hard temporal separation assertions
        assert sub.loc[trv, end_col].max() < sub.loc[te, "dt"].min(), f"refit->test overlap in {win}"
        folds = []
        for f_tr, f_va in cv_folds:
            m_tr = sub["year"].isin(f_tr).to_numpy()
            m_va = sub["year"].isin(f_va).to_numpy()
            assert sub.loc[m_tr, end_col].max() < sub.loc[m_va, "dt"].min(), f"cv fold overlap in {win}"
            assert sub.loc[m_va, end_col].max() < sub.loc[te, "dt"].min(), f"cv val->test overlap in {win}"
            Xtr, Xva = get_rank_xy(sub.iloc[m_tr], sub.iloc[m_va])
            folds.append(((Xtr, Xva), y[m_tr], y[m_va]))

        Xtrv, Xte = get_rank_xy(sub.iloc[trv], sub.iloc[te])
        s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

        # L2 LR
        best_c, best_sc = 0.05, -1.0
        for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
            aps = [
                average_precision_score(
                    yva_f,
                    LogisticRegression(C=C, class_weight=None, max_iter=1000, random_state=SEED)
                    .fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1],
                )
                for (Xtr_f, Xva_f), ytr_f, yva_f in folds
            ]
            if float(np.mean(aps)) > best_sc:
                best_sc, best_c = float(np.mean(aps)), C
        s_lr = LogisticRegression(C=best_c, class_weight=None, max_iter=1000, random_state=SEED).fit(Xtrv, y[trv]).predict_proba(Xte)[:, 1]

        # L1 LR
        best_l1c, best_sc = 0.05, -1.0
        for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
            aps = [
                average_precision_score(
                    yva_f,
                    LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight=None, max_iter=1000, random_state=SEED)
                    .fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1],
                )
                for (Xtr_f, Xva_f), ytr_f, yva_f in folds
            ]
            if float(np.mean(aps)) > best_sc:
                best_sc, best_l1c = float(np.mean(aps)), C
        s_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=best_l1c, class_weight=None, max_iter=1000, random_state=SEED).fit(Xtrv, y[trv]).predict_proba(Xte)[:, 1]

        # Mono HGBDT
        best_gb, best_sc = (2, 20), -1.0
        for d, lf in [(2, 20), (2, 40), (3, 30)]:
            aps = [
                average_precision_score(
                    yva_f,
                    HistGradientBoostingClassifier(
                        max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                        class_weight=None, monotonic_cst=mono_vec, random_state=SEED,
                    ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1],
                )
                for (Xtr_f, Xva_f), ytr_f, yva_f in folds
            ]
            if float(np.mean(aps)) > best_sc:
                best_sc, best_gb = float(np.mean(aps)), (d, lf)
        s_gb = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
            class_weight=None, monotonic_cst=mono_vec, random_state=SEED,
        ).fit(Xtrv, y[trv]).predict_proba(Xte)[:, 1]

        # Fix 3: strictly within-year rank blend (no cross-year test-set pooling)
        s_blend = within_year_blend(sub.iloc[te]["year"], s_lr, s_gb)

        scores_te = {
            "M1_-ROA": s_roa,
            "M2_L2_LR": s_lr,
            "M2b_L1_LR": s_l1,
            "M4_GBDT": s_gb,
            "M5_Blend_LR_GB": s_blend,
        }
        boot = boot_vs_roa(sub.iloc[te], scores_te, y[te])
        for mname, sc in scores_te.items():
            hits, rec = top5_stats(sub.iloc[te], sc, ycol)
            ap = round(float(average_precision_score(y[te], sc)), 4)
            auc = round(float(roc_auc_score(y[te], sc)), 4)
            if mname == "M1_-ROA":
                d_ap, cilo, cihi, pfmt, padd1, sig05, bonf = 0.0, 0.0, 0.0, "-", np.nan, False, False
            else:
                d_ap, cilo, cihi, pfmt, padd1, sig05, bonf = boot[mname]
            rows.append({
                "window": win, "口径": slabel, "model": mname,
                "test_AP": ap, "test_AUC": auc, "top5_hits": hits, "top5_rec": rec,
                "delta_vs_ROA": d_ap, "ci_low": cilo, "ci_high": cihi,
                "p_boot_fmt": pfmt, "p_boot_add1": padd1, "sig_005": sig05, "bonf9_pass": bonf,
            })
    return pd.DataFrame(rows)


def main():
    df, stats = audit_and_fix_panel()
    print("AUDIT_STATS:", stats)
    res = run_strict_b3c1(df)
    out_path = OUT_DIR / "audit_strict_b3c1_zero_leakage.csv"
    res.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
