# -*- coding: utf-8 -*-
"""
v1.6 最终零泄露版（B_3c+1）：Compact_18项 + 年内截面分位秩变换 + 原始先验 + 经济学单调约束 GBDT
=============================================================================================
完全自包含、一键复现脚本（零新增外部数据，只读 ml-for-team-v15/ 数据，绝不修改 v1.5 仓库）。

严格零泄露防线（全部内置硬断言）：
  1. 严格 4/30 时点口径：dt = (year+1)-04-30，强制 disclose_date < dt，排除左删失 (event <= dt)。
  2. 行业中位数零晚披露泄露：roa_ind_adj 仅使用 in_main_sample 且 disclose_date < dt 的当日可见公司计算。
  3. 截面分位秩零未来结果泄露：所有 14 项连续特征统一在 4/30 当日全部可见在险总体 (univ_430) 上按 year 计算
     分位秩并映射至 [-1, 1]，不依赖 W2 第 1 年存活/退市等未来结果。
  4. 融合排位零跨年泄露：M5_Blend_LR_GB 在双测试年上严格按每年内部 groupby('year').rank(pct=True) 融合。
  5. 严格时间隔离：每个内部扩展窗 CV 折与最终切分均硬断言 train_end < val_dt 及 refit_end < test_dt。

输出文件（位于当前目录 results/ 下）：
  - table1_v15_splits_zero_leakage.csv   : v1.5 原切分三口径完整对比（0_基准 vs B_3c+1_零泄露最终版）
  - table2_rolling_origin_summary.csv    : v1.5 对齐多原点滚动验证汇总（W1: 2020-2023; W2未条件: 2020-2022）
  - table3_rolling_origin_by_year.csv    : 多原点滚动验证逐年 AP/AUC 明细
  - table4_lr_coefficients.csv           : 零泄露最终版 L1/L2-LR 在 W1 与 W2 未条件下的特征系数表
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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO_V15 = HERE.parent.parent / "ml-for-team-v15"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DATA_END = pd.Timestamp("2025-12-30")
B_BOOT = 1000
ALPHA_BONF_9 = 0.05 / 9.0

COMPACT_CONT = [
    "roa", "lev", "wc_ta", "aturn", "rev_growth", "ocf_ta", "log_rev",
    "op_roa", "other_rec_ta", "delta_other_rec", "goodwill_ta", "impair_ta",
    "roa_ind_adj", "disc_days_to_430",
]
COMPACT_BIN = ["loss_1yr", "loss_2yr", "rev_lt_3e8", "op_loss"]
ALL_FEATS = COMPACT_CONT + COMPACT_BIN

# 经济学单调约束方向：+1 = 数值越大 ST 风险越高；-1 = 数值越大 ST 风险越低
MONO_SIGN = {
    "roa": -1, "lev": 1, "wc_ta": -1, "aturn": -1, "rev_growth": -1,
    "ocf_ta": -1, "log_rev": -1, "op_roa": -1, "other_rec_ta": 1,
    "delta_other_rec": 1, "goodwill_ta": 1, "impair_ta": 1,
    "roa_ind_adj": -1, "disc_days_to_430": -1,
    "loss_1yr": 1, "loss_2yr": 1, "rev_lt_3e8": 1, "op_loss": 1,
}


def fast_weighted_ap(y: np.ndarray, order: np.ndarray, w: np.ndarray) -> float:
    yo = y[order]
    wo = w[order]
    pos_w = wo * yo
    tot_pos = pos_w.sum()
    if tot_pos <= 0:
        return 0.0
    cum_w = np.cumsum(wo)
    cum_pos = np.cumsum(pos_w)
    return float((pos_w * (cum_pos / np.maximum(cum_w, 1e-12))).sum() / tot_pos)


def load_zero_leakage_panel() -> pd.DataFrame:
    df = pd.read_csv(REPO_V15 / "Code" / "机器学习-lpc-建模表.csv", dtype={"symbol": str}, low_memory=False)
    df["symbol"] = df["symbol"].str.zfill(6)
    df["in_main_sample"] = df["in_main_sample"].astype(bool)
    df["is_excluded_pre2014"] = df["is_excluded_pre2014"].astype(bool)

    p = REPO_V15 / "data" / "processed_v15"
    bas = pd.read_parquet(p / "fs_combas_annual.parquet")
    bas["year"] = bas["accper"].astype(str).str[:4].astype(int)
    bas["symbol"] = bas["stkcd"].astype(str).str.zfill(6)
    bas = bas[["symbol", "year", "other_receivables", "goodwill", "total_assets"]].drop_duplicates(
        ["symbol", "year"], keep="last"
    )

    ins = pd.read_parquet(p / "fs_comins_annual.parquet")
    ins["year"] = ins["accper"].astype(str).str[:4].astype(int)
    ins["symbol"] = ins["stkcd"].astype(str).str.zfill(6)
    ins = ins[[
        "symbol", "year", "revenue", "asset_impairment", "credit_impairment", "operating_profit", "net_profit",
    ]].drop_duplicates(["symbol", "year"], keep="last")

    info = pd.read_parquet(p / "stk_listedcoinfoanl_annual_2012_2025.parquet")
    info["year"] = info["EndDate"].astype(str).str[:4].astype(int)
    info["symbol"] = info["Symbol"].astype(str).str.zfill(6)
    info = info[["symbol", "year", "IndustryCodeC", "IndustryCode"]].drop_duplicates(
        ["symbol", "year"], keep="last"
    ).rename(columns={"IndustryCodeC": "_ind_c", "IndustryCode": "_ind_raw"})

    df = df.merge(bas, on=["symbol", "year"], how="left", suffixes=("", "_bas"))
    df = df.merge(ins, on=["symbol", "year"], how="left", suffixes=("", "_ins"))
    df = df.merge(info, on=["symbol", "year"], how="left")

    df = df.sort_values(["listed_co_id", "year"]).reset_index(drop=True)
    ta = df["total_assets"].where(df["total_assets"] > 0)
    rev_eff = df["revenue"].where(df["revenue"] > 0)

    # 基础与扩展财报特征（全部仅使用当期及严格连续上期年报）
    df["log_rev"] = np.log(rev_eff)
    df["loss_1yr"] = np.where(df["net_profit"].notna(), (df["net_profit"] < 0).astype(float), np.nan)
    df["rev_lt_3e8"] = np.where(df["revenue"].notna(), (df["revenue"] < 3e8).astype(float), np.nan)
    df["op_roa"] = df["operating_profit"] / ta
    df["op_loss"] = np.where(df["operating_profit"].notna(), (df["operating_profit"] < 0).astype(float), np.nan)
    df["other_rec_ta"] = df["other_receivables"].fillna(0) / ta
    df["goodwill_ta"] = df["goodwill"].fillna(0) / ta
    df["impair_ta"] = (df["asset_impairment"].fillna(0).abs() + df["credit_impairment"].fillna(0).abs()) / ta

    g = df.groupby("listed_co_id")
    consec1 = (df["year"] - g["year"].shift(1)) == 1
    df["np_prev"] = np.where(consec1, g["net_profit"].shift(1), np.nan)
    df["other_rec_prev"] = np.where(consec1, g["other_rec_ta"].shift(1), np.nan)
    df["delta_other_rec"] = df["other_rec_ta"] - df["other_rec_prev"]
    df["loss_2yr"] = np.where(
        df["net_profit"].notna() & df["np_prev"].notna(),
        ((df["net_profit"] < 0) & (df["np_prev"] < 0)).astype(float),
        np.nan,
    )

    # 严格 4/30 时点与标签构建
    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)
    df["disc_dt"] = pd.to_datetime(df["disclose_date"], errors="coerce")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")
    df["disc_days_to_430"] = (df["dt"] - df["disc_dt"]).dt.days.astype(float)

    disc_ok = df["disc_dt"].notna() & (df["disc_dt"] < df["dt"])
    timing_ok = df["timing_status"] == "正常"
    left_censor = df["event"].notna() & (df["event"] <= df["dt"])

    # 修复 1：仅使用 4/30 当日已披露主样本计算行业 ROA 中位数（零晚披露泄露）
    ind_raw = df["_ind_c"].fillna(df["_ind_raw"]).fillna("UNK").astype(str)
    df["ind_sec"] = ind_raw.str[:2]
    obs_mask = df["in_main_sample"] & disc_ok
    med_map = df.loc[obs_mask].groupby(["year", "ind_sec"])["roa"].median().rename("_ind_med_strict")
    df = df.merge(med_map, on=["year", "ind_sec"], how="left")
    df["roa_ind_adj"] = df["roa"] - df["_ind_med_strict"]

    # 修复 2：统一在 4/30 当日可见在险总体 (univ_430) 上计算年内截面分位秩（零未来结果泄露）
    univ_430 = df["in_main_sample"] & timing_ok & disc_ok & (~left_censor)
    for col in COMPACT_CONT:
        rcol = f"_rank_{col}"
        df[rcol] = np.nan
        df.loc[univ_430, rcol] = (
            df.loc[univ_430].groupby("year")[col].rank(pct=True) * 2.0 - 1.0
        ).fillna(0.0)

    base_ok = univ_430 & (~df["is_excluded_pre2014"])
    base_roll = univ_430

    w1_complete = df["w1_end"] <= DATA_END
    w2_complete = df["w2_end"] <= DATA_END
    w1_pos = (df["event"] > df["dt"]) & (df["event"] <= df["w1_end"])
    w2_pos = (df["event"] > df["w1_end"]) & (df["event"] <= df["w2_end"])
    delist_by_d1 = df["delist_ts"].notna() & (df["delist_ts"] <= df["w1_end"])

    for col, mask, pos in [
        ("y_w1", base_ok & w1_complete, w1_pos),
        ("y_w2_uncond", base_ok & w2_complete, w2_pos),
        ("y_w2_cond", base_ok & w2_complete & (~w1_pos) & (~delist_by_d1), w2_pos),
        ("y_w1_roll", base_roll & w1_complete, w1_pos),
        ("y_w2_roll", base_roll & w2_complete, w2_pos),
    ]:
        df[col] = np.nan
        df.loc[mask, col] = 0.0
        df.loc[mask & pos, col] = 1.0

    # 硬断言校验
    for col in ["y_w1", "y_w2_uncond", "y_w2_cond", "y_w1_roll", "y_w2_roll"]:
        m = df[col].notna()
        assert (df.loc[m, "disc_dt"] < df.loc[m, "dt"]).all(), f"disclose_date violation in {col}"
        ev = df.loc[m, "event"]
        assert (ev.isna() | (ev > df.loc[m, "dt"])).all(), f"left_censor violation in {col}"

    return df


def prep_standard(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    med = X_tr.median()
    lo = X_tr[COMPACT_CONT].quantile(0.01)
    hi = X_tr[COMPACT_CONT].quantile(0.99)
    tr_f = X_tr.fillna(med).copy()
    te_f = X_te.fillna(med).copy()
    tr_f[COMPACT_CONT] = tr_f[COMPACT_CONT].clip(lo, hi, axis=1)
    te_f[COMPACT_CONT] = te_f[COMPACT_CONT].clip(lo, hi, axis=1)
    sc = StandardScaler().fit(tr_f[COMPACT_CONT])
    tr_f[COMPACT_CONT] = sc.transform(tr_f[COMPACT_CONT])
    te_f[COMPACT_CONT] = sc.transform(te_f[COMPACT_CONT])
    return tr_f.to_numpy(dtype=float), te_f.to_numpy(dtype=float)


def prep_tree_raw(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    med = X_tr.median()
    return X_tr.fillna(med).to_numpy(dtype=float), X_te.fillna(med).to_numpy(dtype=float)


def prep_rank_strict(sub_tr: pd.DataFrame, sub_te: pd.DataFrame):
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
    """修复 3：严格按测试年内部做截面排位融合，杜绝双测试年跨年合并泄露。"""
    tmp = pd.DataFrame({"year": years.to_numpy(), "s1": s1, "s2": s2})
    r1 = tmp.groupby("year")["s1"].rank(pct=True).to_numpy()
    r2 = tmp.groupby("year")["s2"].rank(pct=True).to_numpy()
    return 0.5 * r1 + 0.5 * r2


def top5_stats(sub_te: pd.DataFrame, score: np.ndarray, ycol: str):
    tmp = sub_te[["year", "symbol", ycol]].copy()
    tmp["_s"] = score
    hits, k_tot = 0, 0
    for _, grp in tmp.groupby("year"):
        k = int(np.ceil(len(grp) * 0.05))
        top = grp.sort_values(["_s", "symbol"], ascending=[False, True], kind="stable").head(k)
        hits += int(top[ycol].sum())
        k_tot += k
    pos = int(tmp[ycol].sum())
    return f"{hits}/{k_tot}", round(hits / pos, 4)


def boot_vs_roa(sub_te: pd.DataFrame, scores_te: dict[str, np.ndarray], y: np.ndarray):
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(sub_te["symbol"].to_numpy(), sort=True)
    n_firms = len(uniq)
    models = list(scores_te.keys())
    orders = {m: np.argsort(-scores_te[m], kind="mergesort") for m in models}
    ap_boot = {m: np.empty(B_BOOT, dtype=float) for m in models}
    valid_c = 0
    for _ in range(B_BOOT):
        draw = rng.integers(0, n_firms, size=n_firms)
        w = np.bincount(draw, minlength=n_firms)[codes].astype(float)
        pos_w = float((y * w).sum())
        tot_w = float(w.sum())
        if pos_w == 0 or pos_w == tot_w:
            continue
        for m in models:
            ap_boot[m][valid_c] = fast_weighted_ap(y, orders[m], w)
        valid_c += 1

    out = {}
    ap_roa = average_precision_score(y, scores_te["M1_-ROA"])
    for m in models:
        if m == "M1_-ROA":
            continue
        obs = average_precision_score(y, scores_te[m]) - ap_roa
        diffs = ap_boot[m][:valid_c] - ap_boot["M1_-ROA"][:valid_c]
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        k_min = min(int((diffs <= 0).sum()), int((diffs >= 0).sum()))
        p_raw = 2.0 * k_min / valid_c
        p_add1 = min(1.0, 2.0 * (k_min + 1) / (valid_c + 1))
        p_fmt = f"<{1.0/valid_c:.3f}" if p_raw == 0.0 else f"{p_raw:.3f}"
        out[m] = (
            round(float(obs), 4), round(float(ci_lo), 4), round(float(ci_hi), 4),
            p_fmt, round(float(p_add1), 4), bool(p_raw < 0.05 and obs > 0), bool(p_add1 < ALPHA_BONF_9 and obs > 0),
        )
    return out


def run_v15_splits(df: pd.DataFrame):
    configs = [
        ("0_基准_Compact18", False, "balanced", False),
        ("B_3c+1_零泄露最终版", True, None, True),
    ]
    specs = [
        ("W1", "主口径(4/30)", "y_w1", "w1_end", [2015, 2016, 2017, 2018, 2020], [2022, 2023],
         [([2015], [2017]), ([2015, 2016], [2018]), ([2015, 2016, 2017, 2018], [2020])]),
        ("W2", "主口径(未条件)", "y_w2_uncond", "w2_end", [2014, 2015, 2018], [2021, 2022],
         [([2014], [2017]), ([2014, 2015], [2018])]),
        ("W2", "条件分析(条件在险)", "y_w2_cond", "w2_end", [2014, 2015, 2018], [2021, 2022],
         [([2014], [2017]), ([2014, 2015], [2018])]),
    ]

    rows = []
    coef_rows = []

    for exp_name, use_rank, cw, use_mono in configs:
        mono_vec = [MONO_SIGN[f] for f in ALL_FEATS] if use_mono else None
        for win, slabel, ycol, end_col, refit_years, te_years, cv_folds in specs:
            sub = df[df[ycol].notna()].copy()
            trv = sub["year"].isin(refit_years).to_numpy()
            te = sub["year"].isin(te_years).to_numpy()
            y = sub[ycol].astype(int).to_numpy()
            X = sub[ALL_FEATS].astype(float)

            assert sub.loc[trv, end_col].max() < sub.loc[te, "dt"].min()
            lin_folds, tree_folds = [], []
            for f_tr, f_va in cv_folds:
                m_tr = sub["year"].isin(f_tr).to_numpy()
                m_va = sub["year"].isin(f_va).to_numpy()
                assert sub.loc[m_tr, end_col].max() < sub.loc[m_va, "dt"].min()
                assert sub.loc[m_va, end_col].max() < sub.loc[te, "dt"].min()
                if use_rank:
                    Xtr_l, Xva_l = prep_rank_strict(sub.iloc[m_tr], sub.iloc[m_va])
                    Xtr_t, Xva_t = Xtr_l, Xva_l
                else:
                    Xtr_l, Xva_l = prep_standard(X.iloc[m_tr], X.iloc[m_va])
                    Xtr_t, Xva_t = prep_tree_raw(X.iloc[m_tr], X.iloc[m_va])
                lin_folds.append(((Xtr_l, Xva_l), y[m_tr], y[m_va]))
                tree_folds.append(((Xtr_t, Xva_t), y[m_tr], y[m_va]))

            if use_rank:
                Xtrv_l, Xte_l = prep_rank_strict(sub.iloc[trv], sub.iloc[te])
                Xtrv_t, Xte_t = Xtrv_l, Xte_l
            else:
                Xtrv_l, Xte_l = prep_standard(X.iloc[trv], X.iloc[te])
                Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])

            s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

            # M2 L2 LR
            best_c, best_sc = 0.05, -1.0
            for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                aps = [
                    average_precision_score(
                        yva_f,
                        LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=SEED)
                        .fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1],
                    )
                    for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds
                ]
                if float(np.mean(aps)) > best_sc:
                    best_sc, best_c = float(np.mean(aps)), C
            lr_clf = LogisticRegression(C=best_c, class_weight=cw, max_iter=1000, random_state=SEED).fit(Xtrv_l, y[trv])
            s_lr = lr_clf.predict_proba(Xte_l)[:, 1]

            # M2b L1 LR
            best_l1c, best_sc = 0.05, -1.0
            for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
                aps = [
                    average_precision_score(
                        yva_f,
                        LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight=cw, max_iter=1000, random_state=SEED)
                        .fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1],
                    )
                    for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds
                ]
                if float(np.mean(aps)) > best_sc:
                    best_sc, best_l1c = float(np.mean(aps)), C
            l1_clf = LogisticRegression(penalty="l1", solver="liblinear", C=best_l1c, class_weight=cw, max_iter=1000, random_state=SEED).fit(Xtrv_l, y[trv])
            s_l1 = l1_clf.predict_proba(Xte_l)[:, 1]

            # M4 HGBDT
            best_gb, best_sc = (2, 20), -1.0
            for d, lf in [(2, 20), (2, 40), (3, 30)]:
                aps = [
                    average_precision_score(
                        yva_f,
                        HistGradientBoostingClassifier(
                            max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                            class_weight=cw, monotonic_cst=mono_vec, random_state=SEED,
                        ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1],
                    )
                    for (Xtr_f, Xva_f), ytr_f, yva_f in tree_folds
                ]
                if float(np.mean(aps)) > best_sc:
                    best_sc, best_gb = float(np.mean(aps)), (d, lf)
            gb_clf = HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
                class_weight=cw, monotonic_cst=mono_vec, random_state=SEED,
            ).fit(Xtrv_t, y[trv])
            s_gb = gb_clf.predict_proba(Xte_t)[:, 1]

            # M5 Blend (strictly within-year rank fusion)
            s_blend = within_year_blend(sub.iloc[te]["year"], s_lr, s_gb)

            if exp_name == "B_3c+1_零泄露最终版" and slabel in ("主口径(4/30)", "主口径(未条件)"):
                for fname, c_l1, c_l2 in zip(ALL_FEATS, l1_clf.coef_[0], lr_clf.coef_[0]):
                    coef_rows.append({
                        "window": win, "口径": slabel, "feature": fname,
                        "L1_LR_coef": round(float(c_l1), 4),
                        "L2_LR_coef": round(float(c_l2), 4),
                        "L1_best_C": best_l1c, "L2_best_C": best_c,
                    })

            scores_te = {
                "M1_-ROA": s_roa, "M2_L2_LR": s_lr, "M2b_L1_LR": s_l1,
                "M4_GBDT": s_gb, "M5_Blend_LR_GB": s_blend,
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
                    "exp": exp_name, "n_feats": len(ALL_FEATS), "window": win, "口径": slabel,
                    "model": mname, "test_n": int(te.sum()), "test_pos": int(y[te].sum()),
                    "test_AP": ap, "test_AUC": auc, "top5_hits": hits, "top5_rec": rec,
                    "delta_vs_ROA": d_ap, "ci_low": cilo, "ci_high": cihi,
                    "p_boot_fmt": pfmt, "p_boot_add1": padd1, "sig_005": sig05, "bonf9_pass": bonf,
                })

    return pd.DataFrame(rows), pd.DataFrame(coef_rows)


def run_rolling_origin(df: pd.DataFrame):
    configs = [
        ("0_基准_Compact18", False, "balanced", False),
        ("B_3c+1_零泄露最终版", True, None, True),
    ]
    schemes = [
        ("W1", "y_w1_roll", "w1_end", 1, [2020, 2021, 2022, 2023]),
        ("W2", "y_w2_roll", "w2_end", 2, [2020, 2021, 2022]),
    ]
    by_year_rows, summary_rows = [], []

    for exp_name, use_rank, cw, use_mono in configs:
        mono_vec = [MONO_SIGN[f] for f in ALL_FEATS] if use_mono else None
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
                X = sub[ALL_FEATS].astype(float)

                assert sub.loc[tr, end_col].max() < sub.loc[va, "dt"].min()
                assert sub.loc[va, end_col].max() < sub.loc[te, "dt"].min()

                if use_rank:
                    Xtr_l, Xva_l = prep_rank_strict(sub.iloc[tr], sub.iloc[va])
                    Xtrv_l, Xte_l = prep_rank_strict(sub.iloc[trv], sub.iloc[te])
                    Xtr_t, Xva_t, Xtrv_t, Xte_t = Xtr_l, Xva_l, Xtrv_l, Xte_l
                else:
                    Xtr_l, Xva_l = prep_standard(X.iloc[tr], X.iloc[va])
                    Xtrv_l, Xte_l = prep_standard(X.iloc[trv], X.iloc[te])
                    Xtr_t, Xva_t = prep_tree_raw(X.iloc[tr], X.iloc[va])
                    Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])

                s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

                best_c, best_ap = 0.05, -1.0
                for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                    ap = average_precision_score(
                        y[va],
                        LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=SEED)
                        .fit(Xtr_l, y[tr]).predict_proba(Xva_l)[:, 1],
                    )
                    if ap > best_ap:
                        best_ap, best_c = ap, C
                s_lr = LogisticRegression(C=best_c, class_weight=cw, max_iter=1000, random_state=SEED).fit(Xtrv_l, y[trv]).predict_proba(Xte_l)[:, 1]

                best_l1c, best_ap = 0.05, -1.0
                for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
                    ap = average_precision_score(
                        y[va],
                        LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight=cw, max_iter=1000, random_state=SEED)
                        .fit(Xtr_l, y[tr]).predict_proba(Xva_l)[:, 1],
                    )
                    if ap > best_ap:
                        best_ap, best_l1c = ap, C
                s_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=best_l1c, class_weight=cw, max_iter=1000, random_state=SEED).fit(Xtrv_l, y[trv]).predict_proba(Xte_l)[:, 1]

                best_gb, best_ap = (2, 20), -1.0
                for d, lf in [(2, 20), (2, 40), (3, 30)]:
                    ap = average_precision_score(
                        y[va],
                        HistGradientBoostingClassifier(
                            max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                            class_weight=cw, monotonic_cst=mono_vec, random_state=SEED,
                        ).fit(Xtr_t, y[tr]).predict_proba(Xva_t)[:, 1],
                    )
                    if ap > best_ap:
                        best_ap, best_gb = ap, (d, lf)
                s_gb = HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
                    class_weight=cw, monotonic_cst=mono_vec, random_state=SEED,
                ).fit(Xtrv_t, y[trv]).predict_proba(Xte_t)[:, 1]

                s_blend = within_year_blend(sub.iloc[te]["year"], s_lr, s_gb)

                part = sub.loc[te, ["year", "symbol", ycol]].copy()
                part["M1_-ROA"] = s_roa
                part["M2_L2_LR"] = s_lr
                part["M2b_L1_LR"] = s_l1
                part["M4_GBDT"] = s_gb
                part["M5_Blend_LR_GB"] = s_blend
                pooled_parts.append(part)

                for mname in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M4_GBDT", "M5_Blend_LR_GB"]:
                    by_year_rows.append({
                        "exp": exp_name, "window": win, "origin": origin,
                        "n": int(te.sum()), "pos": int(y[te].sum()), "model": mname,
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
                    "exp": exp_name, "window": win, "n_origins": len(origins),
                    "pooled_n": len(pooled), "pooled_pos": int(yp.sum()), "model": mname,
                    "AP_mean": round(float(aps_yr.mean()), 4),
                    "AP_sd": round(float(aps_yr.std(ddof=1)), 4),
                    "AP_min": round(float(aps_yr.min()), 4),
                    "AP_max": round(float(aps_yr.max()), 4),
                    "pooled_AP": round(float(average_precision_score(yp, scores_p[mname])), 4),
                    "pooled_AUC": round(float(roc_auc_score(yp, scores_p[mname])), 4),
                    "pooled_top5_hits": hits, "pooled_top5_rec": rec,
                    "pooled_delta_vs_ROA": d_ap, "ci_low": cilo, "ci_high": cihi,
                    "p_boot_fmt": pfmt, "p_boot_add1": padd1, "sig_005": sig05,
                })

    return pd.DataFrame(by_year_rows), pd.DataFrame(summary_rows)


def main():
    df = load_zero_leakage_panel()
    t1, t4 = run_v15_splits(df)
    t3, t2 = run_rolling_origin(df)

    t1.to_csv(OUT_DIR / "table1_v15_splits_zero_leakage.csv", index=False, encoding="utf-8-sig")
    t2.to_csv(OUT_DIR / "table2_rolling_origin_summary.csv", index=False, encoding="utf-8-sig")
    t3.to_csv(OUT_DIR / "table3_rolling_origin_by_year.csv", index=False, encoding="utf-8-sig")
    t4.to_csv(OUT_DIR / "table4_lr_coefficients.csv", index=False, encoding="utf-8-sig")
    print("All 4 zero-leakage tables generated successfully!")


if __name__ == "__main__":
    main()
