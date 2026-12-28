# -*- coding: utf-8 -*-
"""
v1.6 精选 18 项扩展版（严格 4/30 口径 + v1.5 原切分 + 内部扩展窗 CV + 多原点滚动验证）
定位：零新增外部数据的事后探索性特征扩展；只读 ml-for-team-v15/ 数据，不修改 main、v1.5 或 report/。

核心设计：
  1. 严格口径：dt = (year+1)-04-30，disclose_date < dt，样本与 v1.5 逐行一致：
     - W1 主口径：4,569 行 / 66 正例（1.44%）；W2 主口径（未条件）：4,553 行 / 77 正例（1.69%）；W2 条件分析：4,498 行 / 77 正例（1.71%）。
  2. 精选 18 项高信噪比特征（全部来自本地 processed_v15 现成表，dt 前可得，零时间泄露）：
     - 基础财务核心（7）：roa, lev, wc_ta, aturn, rev_growth, ocf_ta, log_rev
     - 退市规则阈值（3）：loss_1yr, loss_2yr, rev_lt_3e8
     - 盈余质量/占款减值/行业与披露行为（8）：op_roa, op_loss, other_rec_ta, delta_other_rec, goodwill_ta, impair_ta, roa_ind_adj, disc_days_to_430
  3. 内部时间序列扩展窗 CV 选参（缓解单年验证集 19 正例选参过拟合），并保留单年验证对照。
  4. 多原点滚动时间外测试（严格对齐 v1.5 步骤 13：W1 2020-2023 四原点；W2 2020-2022 三原点）。
  5. 公司聚类 Bootstrap B=1,000，规范输出 <0.001、p_boot_add1 与 9 次 Bonferroni (alpha=0.0056)。

用法：
  python run_v16_compact18.py
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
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

V15_CONT = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size", "ocf_ta", "ocf_td"]
V15_BIN: list[str] = []

STEP2_CONT = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size", "ocf_ta", "log_rev", "roa_prev"]
STEP2_BIN = ["ocf_neg", "loss_1yr", "loss_2yr", "rev_lt_1e8", "rev_lt_3e8", "loss_x_small_rev"]

COMPACT_CONT = [
    "roa", "lev", "wc_ta", "aturn", "rev_growth", "ocf_ta", "log_rev",
    "op_roa", "other_rec_ta", "delta_other_rec", "goodwill_ta", "impair_ta",
    "roa_ind_adj", "disc_days_to_430",
]
COMPACT_BIN = ["loss_1yr", "loss_2yr", "rev_lt_3e8", "op_loss"]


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
    bas = bas[["symbol", "year", "other_receivables", "goodwill", "total_assets"]].drop_duplicates(
        ["symbol", "year"], keep="last"
    )

    ins = pd.read_parquet(p / "fs_comins_annual.parquet")
    ins["year"] = ins["accper"].astype(str).str[:4].astype(int)
    ins["symbol"] = ins["stkcd"].astype(str).str.zfill(6)
    ins = ins[[
        "symbol", "year", "revenue", "asset_impairment", "credit_impairment",
        "operating_profit", "net_profit",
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

    df["log_rev"] = np.log(rev_eff)
    df["ocf_neg"] = np.where(df["ocf_ta"].notna(), (df["ocf_ta"] < 0).astype(float), np.nan)
    df["loss_1yr"] = np.where(df["net_profit"].notna(), (df["net_profit"] < 0).astype(float), np.nan)
    df["rev_lt_1e8"] = np.where(df["revenue"].notna(), (df["revenue"] < 1e8).astype(float), np.nan)
    df["rev_lt_3e8"] = np.where(df["revenue"].notna(), (df["revenue"] < 3e8).astype(float), np.nan)
    df["loss_x_small_rev"] = np.where(
        df["loss_1yr"].notna() & df["rev_lt_3e8"].notna(),
        ((df["loss_1yr"] == 1) & (df["rev_lt_3e8"] == 1)).astype(float),
        np.nan,
    )

    df["op_roa"] = df["operating_profit"] / ta
    df["op_loss"] = np.where(df["operating_profit"].notna(), (df["operating_profit"] < 0).astype(float), np.nan)
    df["other_rec_ta"] = df["other_receivables"].fillna(0) / ta
    df["goodwill_ta"] = df["goodwill"].fillna(0) / ta
    df["impair_ta"] = (df["asset_impairment"].fillna(0).abs() + df["credit_impairment"].fillna(0).abs()) / ta

    prev_year = df.groupby("listed_co_id")["year"].shift(1)
    consec = (df["year"] - prev_year) == 1
    df["roa_prev"] = np.where(consec, df.groupby("listed_co_id")["roa"].shift(1), np.nan)
    df["np_prev"] = np.where(consec, df.groupby("listed_co_id")["net_profit"].shift(1), np.nan)
    df["other_rec_prev"] = np.where(consec, df.groupby("listed_co_id")["other_rec_ta"].shift(1), np.nan)
    df["delta_other_rec"] = df["other_rec_ta"] - df["other_rec_prev"]
    df["loss_2yr"] = np.where(
        df["net_profit"].notna() & df["np_prev"].notna(),
        ((df["net_profit"] < 0) & (df["np_prev"] < 0)).astype(float),
        np.nan,
    )

    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)
    df["disc_dt"] = pd.to_datetime(df["disclose_date"], errors="coerce")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")
    df["disc_days_to_430"] = (df["dt"] - df["disc_dt"]).dt.days.astype(float)

    ind_raw = df["_ind_c"].fillna(df["_ind_raw"]).fillna("UNK").astype(str)
    df["ind_sec"] = ind_raw.str[:2]
    med_iy = df.groupby(["year", "ind_sec"])["roa"].transform("median")
    df["roa_ind_adj"] = df["roa"] - med_iy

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

    # 窄口径财务类标记
    reason_df = pd.read_csv(REPO_V15 / "Code" / "机器学习-lpc-原因分组.csv")
    if "symbol" in reason_df.columns and "reason_group" in reason_df.columns:
        reason_df["symbol"] = reason_df["symbol"].astype(str).str.zfill(6)
        fin_syms = set(reason_df.loc[reason_df["reason_group"] == "财务类", "symbol"])
        df["is_fin_st"] = df["symbol"].isin(fin_syms)
    else:
        df["is_fin_st"] = df["first_st_reason"].astype(str).str.contains("财务|亏损|净资产|营业收入|审计", na=False)

    # 严格早于与严格错期断言
    for col in ["y_w1", "y_w2_uncond", "y_w2_cond", "y_w1_roll", "y_w2_roll"]:
        ent = df[col].notna()
        assert (df.loc[ent, "disc_dt"] < df.loc[ent, "dt"]).all()
        assert (df.loc[ent, "disc_days_to_430"] >= 1).all()

    assert df.loc[df["year"].between(2015, 2018), "w1_end"].max() < df.loc[df["year"] == 2020, "dt"].min()
    assert df.loc[df["year"] == 2020, "w1_end"].max() < df.loc[df["year"].isin([2022, 2023]), "dt"].min()
    assert df.loc[df["year"].between(2014, 2015), "w2_end"].max() < df.loc[df["year"] == 2018, "dt"].min()
    assert df.loc[df["year"] == 2018, "w2_end"].max() < df.loc[df["year"].isin([2021, 2022]), "dt"].min()

    return df


def prep_linear(X_tr: pd.DataFrame, X_te: pd.DataFrame, cont_cols: list[str]):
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


def prep_tree_raw(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    med = X_tr.median()
    return X_tr.fillna(med).to_numpy(dtype=float), X_te.fillna(med).to_numpy(dtype=float)


def rank_pct(arr: np.ndarray) -> np.ndarray:
    return pd.Series(arr).rank(pct=True).to_numpy()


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
    n = len(tmp)
    prec = hits / k_tot if k_tot else 0.0
    rec = hits / pos if pos else 0.0
    lift = prec / (pos / n) if pos and n else 0.0
    return f"{hits}/{k_tot}", round(rec, 4), round(lift, 2)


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
            round(float(obs), 4),
            round(float(ci_lo), 4),
            round(float(ci_hi), 4),
            p_fmt,
            round(float(p_add1), 4),
            bool(p_add1 < ALPHA_BONF_9 and obs > 0),
        )
    return out


def run_fixed_splits(df: pd.DataFrame):
    fixed_rows, narrow_rows, coef_rows = [], [], []
    fsets = [
        ("v15_9项", V15_CONT, V15_BIN),
        ("Step2_16项", STEP2_CONT, STEP2_BIN),
        ("Compact_18项", COMPACT_CONT, COMPACT_BIN),
    ]
    for fs_name, cont_cols, bin_cols in fsets:
        feats = cont_cols + bin_cols
        for cv_mode in ["single_val", "expanding_cv"]:
            specs = [
                (
                    "W1", "主口径(4/30)", "y_w1",
                    [2015, 2016, 2017, 2018, 2020], [2022, 2023],
                    [([2015, 2016, 2017, 2018], [2020])] if cv_mode == "single_val" else [
                        ([2015], [2017]), ([2015, 2016], [2018]), ([2015, 2016, 2017, 2018], [2020]),
                    ],
                ),
                (
                    "W2", "主口径(未条件)", "y_w2_uncond",
                    [2014, 2015, 2018], [2021, 2022],
                    [([2014, 2015], [2018])] if cv_mode == "single_val" else [
                        ([2014], [2017]), ([2014, 2015], [2018]),
                    ],
                ),
                (
                    "W2", "条件分析(条件在险)", "y_w2_cond",
                    [2014, 2015, 2018], [2021, 2022],
                    [([2014, 2015], [2018])] if cv_mode == "single_val" else [
                        ([2014], [2017]), ([2014, 2015], [2018]),
                    ],
                ),
            ]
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
                    lin_folds.append((prep_linear(X.iloc[m_tr], X.iloc[m_va], cont_cols), y[m_tr], y[m_va]))
                    tree_folds.append((prep_tree_raw(X.iloc[m_tr], X.iloc[m_va]), y[m_tr], y[m_va]))

                Xtrv_l, Xte_l = prep_linear(X.iloc[trv], X.iloc[te], cont_cols)
                Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])
                s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

                # M2 L2 LR
                best_c, best_sc = 0.05, -1.0
                for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                    aps = [
                        average_precision_score(yva_f, LogisticRegression(
                            C=C, class_weight="balanced", max_iter=1000, random_state=SEED
                        ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                        for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds
                    ]
                    if float(np.mean(aps)) > best_sc:
                        best_sc, best_c = float(np.mean(aps)), C
                lr = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=SEED)
                lr.fit(Xtrv_l, y[trv])
                s_lr = lr.predict_proba(Xte_l)[:, 1]

                # M2b L1 LR
                best_l1c, best_sc = 0.05, -1.0
                for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
                    aps = [
                        average_precision_score(yva_f, LogisticRegression(
                            penalty="l1", solver="liblinear", C=C,
                            class_weight="balanced", max_iter=1000, random_state=SEED,
                        ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                        for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds
                    ]
                    if float(np.mean(aps)) > best_sc:
                        best_sc, best_l1c = float(np.mean(aps)), C
                l1lr = LogisticRegression(
                    penalty="l1", solver="liblinear", C=best_l1c,
                    class_weight="balanced", max_iter=1000, random_state=SEED,
                )
                l1lr.fit(Xtrv_l, y[trv])
                s_l1 = l1lr.predict_proba(Xte_l)[:, 1]

                # M3 RF
                best_rf, best_sc = (5, 20), -1.0
                for d, lf in [(3, 10), (3, 20), (5, 10), (5, 20), (5, 30)]:
                    aps = [
                        average_precision_score(yva_f, RandomForestClassifier(
                            n_estimators=120, max_depth=d, min_samples_leaf=lf,
                            class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                        ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                        for (Xtr_f, Xva_f), ytr_f, yva_f in tree_folds
                    ]
                    if float(np.mean(aps)) > best_sc:
                        best_sc, best_rf = float(np.mean(aps)), (d, lf)
                rf = RandomForestClassifier(
                    n_estimators=300, max_depth=best_rf[0], min_samples_leaf=best_rf[1],
                    class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                )
                rf.fit(Xtrv_t, y[trv])
                s_rf = rf.predict_proba(Xte_t)[:, 1]

                # M4 GBDT
                best_gb, best_sc = (2, 20), -1.0
                for d, lf in [(2, 20), (2, 40), (3, 30)]:
                    aps = [
                        average_precision_score(yva_f, HistGradientBoostingClassifier(
                            max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                            class_weight="balanced", random_state=SEED,
                        ).fit(Xtr_f, ytr_f).predict_proba(Xva_f)[:, 1])
                        for (Xtr_f, Xva_f), ytr_f, yva_f in tree_folds
                    ]
                    if float(np.mean(aps)) > best_sc:
                        best_sc, best_gb = float(np.mean(aps)), (d, lf)
                gb = HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
                    class_weight="balanced", random_state=SEED,
                )
                gb.fit(Xtrv_t, y[trv])
                s_gb = gb.predict_proba(Xte_t)[:, 1]

                scores_te = {
                    "M1_-ROA": s_roa,
                    "M2_L2_LR": s_lr,
                    "M2b_L1_LR": s_l1,
                    "M3_RF": s_rf,
                    "M4_GBDT": s_gb,
                    "M5_Blend_LR_RF": 0.5 * rank_pct(s_lr) + 0.5 * rank_pct(s_rf),
                    "M6_Blend_L1_RF": 0.5 * rank_pct(s_l1) + 0.5 * rank_pct(s_rf),
                }
                boot = boot_vs_roa(sub.iloc[te], scores_te, y[te])
                sub_te = sub.iloc[te]
                for mname, sc in scores_te.items():
                    hits, rec, lift = top5_stats(sub_te, sc, ycol)
                    ap = round(float(average_precision_score(y[te], sc)), 4)
                    auc = round(float(roc_auc_score(y[te], sc)), 4)
                    if mname == "M1_-ROA":
                        d_ap, cilo, cihi, pfmt, padd1, bonf = 0.0, 0.0, 0.0, "-", np.nan, False
                    else:
                        d_ap, cilo, cihi, pfmt, padd1, bonf = boot[mname]
                    fixed_rows.append({
                        "feature_set": fs_name, "cv_mode": cv_mode, "window": win, "口径": slabel,
                        "model": mname, "test_n": int(te.sum()), "test_pos": int(y[te].sum()),
                        "test_AP": ap, "test_AUC": auc, "top5_hits": hits, "top5_rec": rec, "top5_lift": lift,
                        "delta_vs_ROA": d_ap, "ci_low": cilo, "ci_high": cihi,
                        "p_boot_fmt": pfmt, "p_boot_add1": padd1, "bonf9_pass": bonf,
                    })

                # 窄口径财务类检验 & 特征权重（针对 Compact_18项）
                if fs_name == "Compact_18项":
                    keep_fin = ~((sub_te[ycol] == 1) & (~sub_te["is_fin_st"]))
                    sub_fin = sub_te.loc[keep_fin].copy()
                    y_fin = sub_fin[ycol].astype(int).to_numpy()
                    for mname, sc in scores_te.items():
                        sc_f = sc[keep_fin.to_numpy()]
                        hits_f, rec_f, lift_f = top5_stats(sub_fin, sc_f, ycol)
                        narrow_rows.append({
                            "cv_mode": cv_mode, "window": win, "口径": slabel, "model": mname,
                            "test_n": len(sub_fin), "fin_pos": int(y_fin.sum()),
                            "test_AP": round(float(average_precision_score(y_fin, sc_f)), 4),
                            "test_AUC": round(float(roc_auc_score(y_fin, sc_f)), 4),
                            "top5_hits": hits_f, "top5_rec": rec_f, "top5_lift": lift_f,
                        })
                    if cv_mode == "expanding_cv" and slabel != "条件分析(条件在险)":
                        for f, c2, c1, imp in zip(feats, lr.coef_[0], l1lr.coef_[0], rf.feature_importances_):
                            coef_rows.append({
                                "window": win, "口径": slabel, "feature": f,
                                "L2_LR_coef": round(float(c2), 4),
                                "L1_LR_coef": round(float(c1), 4),
                                "RF_importance": round(float(imp), 4),
                            })

    pd.DataFrame(fixed_rows).to_csv(OUT_DIR / "v16_compact18_固定切分_模型对比.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(narrow_rows).to_csv(OUT_DIR / "v16_compact18_窄口径财务类检验.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coef_rows).to_csv(OUT_DIR / "v16_compact18_特征权重.csv", index=False, encoding="utf-8-sig")


def run_rolling(df: pd.DataFrame):
    fsets = [
        ("v15_9项", V15_CONT, V15_BIN),
        ("Step2_16项", STEP2_CONT, STEP2_BIN),
        ("Compact_18项", COMPACT_CONT, COMPACT_BIN),
    ]
    schemes = [
        ("W1", "y_w1_roll", "w1_end", 1, [2020, 2021, 2022, 2023]),
        ("W2", "y_w2_roll", "w2_end", 2, [2020, 2021, 2022]),
    ]
    by_year, summary = [], []
    for fs_name, cont_cols, bin_cols in fsets:
        feats = cont_cols + bin_cols
        for win, ycol, end_col, h, origins in schemes:
            sub = df[df[ycol].notna()].copy()
            pooled_parts = []
            for origin in origins:
                cutoff = origin - h - 1
                val_years = [cutoff - 1, cutoff]
                train_years = list(range(2012, val_years[0] - h))
                tr = sub["year"].isin(train_years).to_numpy()
                va = sub["year"].isin(val_years).to_numpy()
                te = (sub["year"] == origin).to_numpy()
                trv = tr | va
                y = sub[ycol].astype(int).to_numpy()
                X = sub[feats].astype(float)

                assert sub.loc[tr, end_col].max() < sub.loc[va, "dt"].min()
                assert sub.loc[va, end_col].max() < sub.loc[te, "dt"].min()

                Xtr_l, Xva_l = prep_linear(X.iloc[tr], X.iloc[va], cont_cols)
                Xtrv_l, Xte_l = prep_linear(X.iloc[trv], X.iloc[te], cont_cols)
                Xtr_t, Xva_t = prep_tree_raw(X.iloc[tr], X.iloc[va])
                Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])
                s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

                best_c, best_ap = 0.05, -1.0
                for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                    ap = average_precision_score(y[va], LogisticRegression(
                        C=C, class_weight="balanced", max_iter=1000, random_state=SEED
                    ).fit(Xtr_l, y[tr]).predict_proba(Xva_l)[:, 1])
                    if ap > best_ap:
                        best_ap, best_c = ap, C
                s_lr = LogisticRegression(
                    C=best_c, class_weight="balanced", max_iter=1000, random_state=SEED
                ).fit(Xtrv_l, y[trv]).predict_proba(Xte_l)[:, 1]

                best_l1c, best_ap = 0.05, -1.0
                for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
                    ap = average_precision_score(y[va], LogisticRegression(
                        penalty="l1", solver="liblinear", C=C,
                        class_weight="balanced", max_iter=1000, random_state=SEED,
                    ).fit(Xtr_l, y[tr]).predict_proba(Xva_l)[:, 1])
                    if ap > best_ap:
                        best_ap, best_l1c = ap, C
                s_l1 = LogisticRegression(
                    penalty="l1", solver="liblinear", C=best_l1c,
                    class_weight="balanced", max_iter=1000, random_state=SEED,
                ).fit(Xtrv_l, y[trv]).predict_proba(Xte_l)[:, 1]

                best_rf, best_ap = (5, 20), -1.0
                for d, lf in [(3, 10), (3, 20), (5, 10), (5, 20)]:
                    ap = average_precision_score(y[va], RandomForestClassifier(
                        n_estimators=120, max_depth=d, min_samples_leaf=lf,
                        class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                    ).fit(Xtr_t, y[tr]).predict_proba(Xva_t)[:, 1])
                    if ap > best_ap:
                        best_ap, best_rf = ap, (d, lf)
                s_rf = RandomForestClassifier(
                    n_estimators=250, max_depth=best_rf[0], min_samples_leaf=best_rf[1],
                    class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                ).fit(Xtrv_t, y[trv]).predict_proba(Xte_t)[:, 1]

                part = sub.loc[te, ["year", "symbol", ycol]].copy()
                part["M1_-ROA"] = s_roa
                part["M2_L2_LR"] = s_lr
                part["M2b_L1_LR"] = s_l1
                part["M3_RF"] = s_rf
                part["M5_Blend_LR_RF"] = 0.5 * rank_pct(s_lr) + 0.5 * rank_pct(s_rf)
                pooled_parts.append(part)

                for m in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M3_RF", "M5_Blend_LR_RF"]:
                    by_year.append({
                        "feature_set": fs_name, "window": win, "origin": origin,
                        "n": int(te.sum()), "pos": int(y[te].sum()), "model": m,
                        "AP": round(float(average_precision_score(y[te], part[m])), 4),
                        "AUC": round(float(roc_auc_score(y[te], part[m])), 4),
                    })

            pooled = pd.concat(pooled_parts, ignore_index=True)
            yp = pooled[ycol].astype(int).to_numpy()
            scores_p = {m: pooled[m].to_numpy(dtype=float) for m in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M3_RF", "M5_Blend_LR_RF"]}
            boot_p = boot_vs_roa(pooled, scores_p, yp)
            yr_df = pd.DataFrame([r for r in by_year if r["feature_set"] == fs_name and r["window"] == win])
            for m in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M3_RF", "M5_Blend_LR_RF"]:
                aps = yr_df.loc[yr_df["model"] == m, "AP"]
                hits, rec, lift = top5_stats(pooled, scores_p[m], ycol)
                if m == "M1_-ROA":
                    d_ap, cilo, cihi, pfmt, padd1 = 0.0, 0.0, 0.0, "-", np.nan
                else:
                    d_ap, cilo, cihi, pfmt, padd1, _ = boot_p[m]
                summary.append({
                    "feature_set": fs_name, "window": win, "n_origins": len(origins),
                    "pooled_n": len(pooled), "pooled_pos": int(yp.sum()), "model": m,
                    "AP_mean": round(float(aps.mean()), 4), "AP_sd": round(float(aps.std(ddof=1)), 4),
                    "AP_min": round(float(aps.min()), 4), "AP_max": round(float(aps.max()), 4),
                    "pooled_AP": round(float(average_precision_score(yp, scores_p[m])), 4),
                    "pooled_AUC": round(float(roc_auc_score(yp, scores_p[m])), 4),
                    "pooled_top5_hits": hits, "pooled_top5_rec": rec, "pooled_top5_lift": lift,
                    "pooled_delta_vs_ROA": d_ap, "ci_low": cilo, "ci_high": cihi,
                    "p_boot_fmt": pfmt, "p_boot_add1": padd1,
                })

    pd.DataFrame(by_year).to_csv(OUT_DIR / "v16_compact18_滚动测试_分年.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT_DIR / "v16_compact18_滚动测试_汇总.csv", index=False, encoding="utf-8-sig")


def main():
    df = load_panel()
    run_fixed_splits(df)
    run_rolling(df)
    print("All v16 Compact-18 outputs generated in:", OUT_DIR)


if __name__ == "__main__":
    main()
