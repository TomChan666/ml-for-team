# -*- coding: utf-8 -*-
"""
经典文献四类方法独立对照实验（严格 4/30 口径 + v1.5 原切分 + 零新增外部数据）
基准：Compact_18项 + 1%/99%缩尾标准化 + class_weight='balanced' + 内部扩展窗 CV
独立测试 4 项经典文献方法及组合：
  Exp1: 截面分位秩变换（Gu-Kelly-Xiu 2020 / Campbell et al. 2008）
  Exp2: Ohlson (1980) CHIN + Beneish (1999) 毛利/应收/应计 + Altman EBIT 正交因子
  Exp3: 取消 class_weight='balanced'（原始先验 / 温和权重 1:5）+ 经济单调约束 GBDT（King & Zeng 2001 / AP 排序对齐）
  Exp4: Shumway (2001) 离散时间风险特征（ln(上市年龄) + 近3年累计亏损/主业亏损/负现金流计数）
  Exp5: 1+2+3+4 组合检验 + 多原点滚动时间外测试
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

# Monotonic sign for each feature (+1 = higher value -> higher ST risk, -1 = higher value -> lower ST risk, 0 = unconstrained)
MONO_SIGN = {
    "roa": -1, "lev": 1, "wc_ta": -1, "aturn": -1, "rev_growth": -1,
    "ocf_ta": -1, "log_rev": -1, "op_roa": -1, "other_rec_ta": 1,
    "delta_other_rec": 1, "goodwill_ta": 1, "impair_ta": 1,
    "roa_ind_adj": -1, "disc_days_to_430": -1,
    "loss_1yr": 1, "loss_2yr": 1, "rev_lt_3e8": 1, "op_loss": 1,
    # Method 2
    "chin_ni": -1, "chin_rev": -1, "ebit_ta": -1, "gm_chg": -1, "dsri_chg": 1, "tata": 1,
    # Method 4
    "log_list_age": 1, "loss_cnt_3yr": 1, "op_loss_cnt_3yr": 1, "ocf_neg_cnt_3yr": 1,
}

EXP2_CONT = ["chin_ni", "chin_rev", "ebit_ta", "gm_chg", "dsri_chg", "tata"]
EXP4_CONT = ["log_list_age", "loss_cnt_3yr", "op_loss_cnt_3yr", "ocf_neg_cnt_3yr"]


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


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(REPO_V15 / "Code" / "机器学习-lpc-建模表.csv", dtype={"symbol": str}, low_memory=False)
    df["symbol"] = df["symbol"].str.zfill(6)
    df["in_main_sample"] = df["in_main_sample"].astype(bool)
    df["is_excluded_pre2014"] = df["is_excluded_pre2014"].astype(bool)

    p = REPO_V15 / "data" / "processed_v15"
    bas = pd.read_parquet(p / "fs_combas_annual.parquet")
    bas["year"] = bas["accper"].astype(str).str[:4].astype(int)
    bas["symbol"] = bas["stkcd"].astype(str).str.zfill(6)
    bas = bas[["symbol", "year", "accounts_receivable", "other_receivables", "goodwill", "total_assets"]].drop_duplicates(
        ["symbol", "year"], keep="last"
    )

    ins = pd.read_parquet(p / "fs_comins_annual.parquet")
    ins["year"] = ins["accper"].astype(str).str[:4].astype(int)
    ins["symbol"] = ins["stkcd"].astype(str).str.zfill(6)
    ins = ins[[
        "symbol", "year", "revenue", "cost_of_sales", "finance_expense",
        "asset_impairment", "credit_impairment", "operating_profit", "pretax_profit", "net_profit",
    ]].drop_duplicates(["symbol", "year"], keep="last")

    scf = pd.read_parquet(p / "fs_comscfd_annual.parquet")
    scf["year"] = scf["accper"].astype(str).str[:4].astype(int)
    scf["symbol"] = scf["stkcd"].astype(str).str.zfill(6)
    scf = scf[["symbol", "year", "cfo_net"]].drop_duplicates(["symbol", "year"], keep="last")

    info = pd.read_parquet(p / "stk_listedcoinfoanl_annual_2012_2025.parquet")
    info["year"] = info["EndDate"].astype(str).str[:4].astype(int)
    info["symbol"] = info["Symbol"].astype(str).str.zfill(6)
    info = info[["symbol", "year", "IndustryCodeC", "IndustryCode", "LISTINGDATE"]].drop_duplicates(
        ["symbol", "year"], keep="last"
    ).rename(columns={"IndustryCodeC": "_ind_c", "IndustryCode": "_ind_raw", "LISTINGDATE": "_list_dt"})

    df = df.merge(bas, on=["symbol", "year"], how="left", suffixes=("", "_bas"))
    df = df.merge(ins, on=["symbol", "year"], how="left", suffixes=("", "_ins"))
    df = df.merge(scf, on=["symbol", "year"], how="left", suffixes=("", "_scf"))
    df = df.merge(info, on=["symbol", "year"], how="left")

    df = df.sort_values(["listed_co_id", "year"]).reset_index(drop=True)
    ta = df["total_assets"].where(df["total_assets"] > 0)
    rev_eff = df["revenue"].where(df["revenue"] > 0)

    # Compact_18 base features
    df["log_rev"] = np.log(rev_eff)
    df["loss_1yr"] = np.where(df["net_profit"].notna(), (df["net_profit"] < 0).astype(float), np.nan)
    df["rev_lt_3e8"] = np.where(df["revenue"].notna(), (df["revenue"] < 3e8).astype(float), np.nan)
    df["op_roa"] = df["operating_profit"] / ta
    df["op_loss"] = np.where(df["operating_profit"].notna(), (df["operating_profit"] < 0).astype(float), np.nan)
    df["other_rec_ta"] = df["other_receivables"].fillna(0) / ta
    df["goodwill_ta"] = df["goodwill"].fillna(0) / ta
    df["impair_ta"] = (df["asset_impairment"].fillna(0).abs() + df["credit_impairment"].fillna(0).abs()) / ta

    g = df.groupby("listed_co_id")
    prev_y1 = g["year"].shift(1)
    prev_y2 = g["year"].shift(2)
    consec1 = (df["year"] - prev_y1) == 1
    consec2 = (df["year"] - prev_y2) == 2

    df["np_prev"] = np.where(consec1, g["net_profit"].shift(1), np.nan)
    df["rev_prev"] = np.where(consec1, g["revenue"].shift(1), np.nan)
    df["other_rec_prev"] = np.where(consec1, g["other_rec_ta"].shift(1), np.nan)
    df["delta_other_rec"] = df["other_rec_ta"] - df["other_rec_prev"]
    df["loss_2yr"] = np.where(
        df["net_profit"].notna() & df["np_prev"].notna(),
        ((df["net_profit"] < 0) & (df["np_prev"] < 0)).astype(float),
        np.nan,
    )

    # Method 2: Ohlson (1980) CHIN + Beneish (1999) + Altman EBIT
    df["chin_ni"] = (df["net_profit"] - df["np_prev"]) / (df["net_profit"].abs() + df["np_prev"].abs() + 1e-6)
    df["chin_rev"] = (df["revenue"] - df["rev_prev"]) / (df["revenue"].abs() + df["rev_prev"].abs() + 1e-6)
    df["ebit_ta"] = (df["pretax_profit"] + df["finance_expense"].fillna(0)) / ta
    gm = (df["revenue"] - df["cost_of_sales"]) / rev_eff
    gm_prev = np.where(consec1, gm.groupby(df["listed_co_id"]).shift(1), np.nan)
    df["gm_chg"] = gm - gm_prev
    ar_rev = df["accounts_receivable"].fillna(0) / rev_eff
    ar_rev_prev = np.where(consec1, ar_rev.groupby(df["listed_co_id"]).shift(1), np.nan)
    df["dsri_chg"] = ar_rev - ar_rev_prev
    df["tata"] = (df["net_profit"] - df["cfo_net"]) / ta

    # Method 4: Shumway (2001) discrete-time hazard baseline & 3-yr distress counts
    list_yr = pd.to_datetime(df["_list_dt"], errors="coerce").dt.year
    list_age = (df["year"] - list_yr).clip(lower=0)
    df["log_list_age"] = np.log1p(list_age)

    l1 = (df["net_profit"] < 0).astype(float).where(df["net_profit"].notna())
    l1_p1 = np.where(consec1, l1.groupby(df["listed_co_id"]).shift(1), 0.0)
    l1_p2 = np.where(consec2, l1.groupby(df["listed_co_id"]).shift(2), 0.0)
    df["loss_cnt_3yr"] = l1.fillna(0) + np.nan_to_num(l1_p1) + np.nan_to_num(l1_p2)

    ol = (df["operating_profit"] < 0).astype(float).where(df["operating_profit"].notna())
    ol_p1 = np.where(consec1, ol.groupby(df["listed_co_id"]).shift(1), 0.0)
    ol_p2 = np.where(consec2, ol.groupby(df["listed_co_id"]).shift(2), 0.0)
    df["op_loss_cnt_3yr"] = ol.fillna(0) + np.nan_to_num(ol_p1) + np.nan_to_num(ol_p2)

    on = (df["ocf_ta"] < 0).astype(float).where(df["ocf_ta"].notna())
    on_p1 = np.where(consec1, on.groupby(df["listed_co_id"]).shift(1), 0.0)
    on_p2 = np.where(consec2, on.groupby(df["listed_co_id"]).shift(2), 0.0)
    df["ocf_neg_cnt_3yr"] = on.fillna(0) + np.nan_to_num(on_p1) + np.nan_to_num(on_p2)

    # Dates & strict 4/30 labels
    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)
    df["disc_dt"] = pd.to_datetime(df["disclose_date"], errors="coerce")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")
    df["disc_days_to_430"] = (df["dt"] - df["disc_dt"]).dt.days.astype(float)

    ind_raw = df["_ind_c"].fillna(df["_ind_raw"]).fillna("UNK").astype(str)
    df["ind_sec"] = ind_raw.str[:2]
    df["roa_ind_adj"] = df["roa"] - df.groupby(["year", "ind_sec"])["roa"].transform("median")

    disc_ok = df["disc_dt"].notna() & (df["disc_dt"] < df["dt"])
    timing_ok = df["timing_status"] == "正常"
    left_censor = df["event"].notna() & (df["event"] <= df["dt"])
    base_ok = df["in_main_sample"] & (~df["is_excluded_pre2014"]) & timing_ok & disc_ok & (~left_censor)
    base_roll = df["in_main_sample"] & timing_ok & disc_ok & (~left_censor)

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

    for col in ["y_w1", "y_w2_uncond", "y_w2_cond", "y_w1_roll", "y_w2_roll"]:
        ent = df[col].notna()
        assert (df.loc[ent, "disc_dt"] < df.loc[ent, "dt"]).all()

    return df


def prep_standard(X_tr: pd.DataFrame, X_te: pd.DataFrame, cont_cols: list[str]):
    med = X_tr.median()
    lo = X_tr[cont_cols].quantile(0.01)
    hi = X_tr[cont_cols].quantile(0.99)
    tr_f = X_tr.fillna(med).copy()
    te_f = X_te.fillna(med).copy()
    tr_f[cont_cols] = tr_f[cont_cols].clip(lo, hi, axis=1)
    te_f[cont_cols] = te_f[cont_cols].clip(lo, hi, axis=1)
    sc = StandardScaler().fit(tr_f[cont_cols])
    tr_f[cont_cols] = sc.transform(tr_f[cont_cols])
    te_f[cont_cols] = sc.transform(te_f[cont_cols])
    return tr_f.to_numpy(dtype=float), te_f.to_numpy(dtype=float)


def prep_cs_rank(sub_tr: pd.DataFrame, sub_te: pd.DataFrame, cont_cols: list[str], bin_cols: list[str]):
    """Cross-sectional within-year percentile rank mapped to [-1, 1] (zero future leakage)."""
    feats = cont_cols + bin_cols
    tr_out = sub_tr[feats].copy().astype(float)
    te_out = sub_te[feats].copy().astype(float)
    for col in cont_cols:
        tr_out[col] = (sub_tr.groupby("year")[col].rank(pct=True) * 2.0 - 1.0).fillna(0.0)
        te_out[col] = (sub_te.groupby("year")[col].rank(pct=True) * 2.0 - 1.0).fillna(0.0)
    for col in bin_cols:
        med = float(sub_tr[col].median()) if sub_tr[col].notna().any() else 0.0
        tr_out[col] = tr_out[col].fillna(med)
        te_out[col] = te_out[col].fillna(med)
    return tr_out.to_numpy(dtype=float), te_out.to_numpy(dtype=float)


def prep_tree_raw(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    med = X_tr.median()
    return X_tr.fillna(med).to_numpy(dtype=float), X_te.fillna(med).to_numpy(dtype=float)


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


def eval_experiment(
    df: pd.DataFrame, exp_name: str, cont_cols: list[str], bin_cols: list[str],
    use_cs_rank: bool, class_weight, use_mono_gbdt: bool,
):
    feats = cont_cols + bin_cols
    mono_vec = [MONO_SIGN.get(f, 0) for f in feats] if use_mono_gbdt else None
    specs = [
        ("W1", "主口径(4/30)", "y_w1", [2015, 2016, 2017, 2018, 2020], [2022, 2023],
         [([2015], [2017]), ([2015, 2016], [2018]), ([2015, 2016, 2017, 2018], [2020])]),
        ("W2", "主口径(未条件)", "y_w2_uncond", [2014, 2015, 2018], [2021, 2022],
         [([2014], [2017]), ([2014, 2015], [2018])]),
        ("W2", "条件分析(条件在险)", "y_w2_cond", [2014, 2015, 2018], [2021, 2022],
         [([2014], [2017]), ([2014, 2015], [2018])]),
    ]
    rows = []
    for win, slabel, ycol, refit_years, te_years, cv_folds in specs:
        sub = df[df[ycol].notna()].copy()
        trv = sub["year"].isin(refit_years).to_numpy()
        te = sub["year"].isin(te_years).to_numpy()
        y = sub[ycol].astype(int).to_numpy()
        X = sub[feats].astype(float)

        lin_folds, tree_folds = [], []
        for f_tr, f_va in cv_folds:
            m_tr = sub["year"].isin(f_tr).to_numpy()
            m_va = sub["year"].isin(f_va).to_numpy()
            if use_cs_rank:
                Xtr_l, Xva_l = prep_cs_rank(sub.iloc[m_tr], sub.iloc[m_va], cont_cols, bin_cols)
                Xtr_t, Xva_t = Xtr_l, Xva_l
            else:
                Xtr_l, Xva_l = prep_standard(X.iloc[m_tr], X.iloc[m_va], cont_cols)
                Xtr_t, Xva_t = prep_tree_raw(X.iloc[m_tr], X.iloc[m_va])
            lin_folds.append(((Xtr_l, Xva_l), y[m_tr], y[m_va]))
            tree_folds.append(((Xtr_t, Xva_t), y[m_tr], y[m_va]))

        if use_cs_rank:
            Xtrv_l, Xte_l = prep_cs_rank(sub.iloc[trv], sub.iloc[te], cont_cols, bin_cols)
            Xtrv_t, Xte_t = Xtrv_l, Xte_l
        else:
            Xtrv_l, Xte_l = prep_standard(X.iloc[trv], X.iloc[te], cont_cols)
            Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])

        s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

        # L2 LR
        best_c, best_sc = 0.05, -1.0
        for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
            aps = [
                average_precision_score(yva_f, LogisticRegression(
                    C=C, class_weight=class_weight, max_iter=1000, random_state=SEED
                ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds
            ]
            if float(np.mean(aps)) > best_sc:
                best_sc, best_c = float(np.mean(aps)), C
        s_lr = LogisticRegression(
            C=best_c, class_weight=class_weight, max_iter=1000, random_state=SEED
        ).fit(Xtrv_l, y[trv]).predict_proba(Xte_l)[:, 1]

        # L1 LR
        best_l1c, best_sc = 0.05, -1.0
        for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
            aps = [
                average_precision_score(yva_f, LogisticRegression(
                    penalty="l1", solver="liblinear", C=C, class_weight=class_weight, max_iter=1000, random_state=SEED
                ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds
            ]
            if float(np.mean(aps)) > best_sc:
                best_sc, best_l1c = float(np.mean(aps)), C
        s_l1 = LogisticRegression(
            penalty="l1", solver="liblinear", C=best_l1c, class_weight=class_weight, max_iter=1000, random_state=SEED
        ).fit(Xtrv_l, y[trv]).predict_proba(Xte_l)[:, 1]

        # HGBDT (with or without monotonic constraints)
        best_gb, best_sc = (2, 20), -1.0
        for d, lf in [(2, 20), (2, 40), (3, 30)]:
            aps = [
                average_precision_score(yva_f, HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                    class_weight=class_weight, monotonic_cst=mono_vec, random_state=SEED,
                ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                for (Xtr_f, Xva_f), ytr_f, yva_f in tree_folds
            ]
            if float(np.mean(aps)) > best_sc:
                best_sc, best_gb = float(np.mean(aps)), (d, lf)
        s_gb = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
            class_weight=class_weight, monotonic_cst=mono_vec, random_state=SEED,
        ).fit(Xtrv_t, y[trv]).predict_proba(Xte_t)[:, 1]

        # Equal rank blend of L2_LR + HGBDT
        s_blend = 0.5 * pd.Series(s_lr).rank(pct=True).to_numpy() + 0.5 * pd.Series(s_gb).rank(pct=True).to_numpy()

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
                "exp": exp_name, "n_feats": len(feats), "window": win, "口径": slabel,
                "model": mname, "test_AP": ap, "test_AUC": auc,
                "top5_hits": hits, "top5_rec": rec,
                "delta_vs_ROA": d_ap, "ci_low": cilo, "ci_high": cihi,
                "p_boot_fmt": pfmt, "p_boot_add1": padd1, "sig_005": sig05, "bonf9_pass": bonf,
            })
    return rows


def main():
    df = load_panel()
    exps = [
        ("0_基准_Compact18", COMPACT_CONT, COMPACT_BIN, False, "balanced", False),
        ("1_截面分位秩变换", COMPACT_CONT, COMPACT_BIN, True, "balanced", False),
        ("2_Ohlson+Beneish因子", COMPACT_CONT + EXP2_CONT, COMPACT_BIN, False, "balanced", False),
        ("3a_去Balanced(原始先验)", COMPACT_CONT, COMPACT_BIN, False, None, False),
        ("3b_温和权重(1:5)+单调GBDT", COMPACT_CONT, COMPACT_BIN, False, {0: 1, 1: 5}, True),
        ("3c_原始先验+单调GBDT", COMPACT_CONT, COMPACT_BIN, False, None, True),
        ("4_Shumway动态风险特征", COMPACT_CONT + EXP4_CONT, COMPACT_BIN, False, "balanced", False),
        ("5_全组合(1+2+3c+4)", COMPACT_CONT + EXP2_CONT + EXP4_CONT, COMPACT_BIN, True, None, True),
    ]
    all_rows = []
    for args in exps:
        print("Running:", args[0])
        all_rows.extend(eval_experiment(df, *args))

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(OUT_DIR / "literature_methods_1to4_test.csv", index=False, encoding="utf-8-sig")
    print("Saved literature_methods_1to4_test.csv!")


if __name__ == "__main__":
    main()
