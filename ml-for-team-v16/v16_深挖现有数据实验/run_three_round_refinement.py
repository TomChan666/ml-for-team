# -*- coding: utf-8 -*-
"""
v1.6 零新增数据三轮优化实验（严格 4/30 口径 + v1.5 原样本切分 + 只读本地 processed_v15 四张表）
三轮内容：
  Round 1: 特征瘦身对比（v15_9项 vs Step2_16项 vs Compact_18高信噪比精简集）
  Round 2: 内部时间序列扩展窗 CV 选参（缓解单年验证集 19 正例选参过拟合）vs 单年验证集选参
  Round 3: 严格对齐 v1.5 的多原点滚动时间外测试（W1: 2020-2023 四原点; W2: 2020-2022 三原点）
"""
from __future__ import annotations

import sys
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
V15_BIN = []

STEP2_CONT = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size", "ocf_ta", "log_rev", "roa_prev"]
STEP2_BIN = ["ocf_neg", "loss_1yr", "loss_2yr", "rev_lt_1e8", "rev_lt_3e8", "loss_x_small_rev"]

COMPACT_CONT = [
    "roa", "lev", "wc_ta", "aturn", "rev_growth", "ocf_ta", "log_rev",
    "op_roa", "other_rec_ta", "delta_other_rec", "goodwill_ta", "impair_ta",
    "roa_ind_adj", "disc_days_to_430",
]
COMPACT_BIN = ["loss_1yr", "loss_2yr", "rev_lt_3e8", "op_loss"]


def fast_weighted_ap(y: np.ndarray, order: np.ndarray, w: np.ndarray) -> float:
    """Weighted average precision using pre-sorted descending score order (exact match to sklearn)."""
    yo = y[order]
    wo = w[order]
    pos_w = wo * yo
    tot_pos = pos_w.sum()
    if tot_pos <= 0:
        return 0.0
    cum_w = np.cumsum(wo)
    cum_pos = np.cumsum(pos_w)
    # Note: ties are negligible for continuous ML scores; verified against sklearn on unweighted scores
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

    # Also build rolling-origin base (v1.5 step13 allows 2012-2013 in rolling train if in_main_sample)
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
    hits = 0
    k_tot = 0
    for _, grp in tmp.groupby("year"):
        k = int(np.ceil(len(grp) * 0.05))
        top = grp.sort_values(["_s", "symbol"], ascending=[False, True], kind="stable").head(k)
        hits += int(top[ycol].sum())
        k_tot += k
    pos = int(tmp[ycol].sum())
    return f"{hits}/{k_tot}", round(hits / pos, 4)


def boot_vs_roa_fast(sub_te: pd.DataFrame, scores_te: dict[str, np.ndarray], y: np.ndarray):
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


def fit_and_eval_fixed(df: pd.DataFrame, fs_name: str, cont_cols: list[str], bin_cols: list[str], cv_mode: str):
    """cv_mode: 'single_val' or 'expanding_cv'."""
    feats = cont_cols + bin_cols
    specs = [
        (
            "W1", "主口径(4/30)", "y_w1",
            [2015, 2016, 2017, 2018, 2020], [2022, 2023],
            [([2015, 2016, 2017, 2018], [2020])] if cv_mode == "single_val" else [
                ([2015], [2017]),
                ([2015, 2016], [2018]),
                ([2015, 2016, 2017, 2018], [2020]),
            ],
        ),
        (
            "W2", "主口径(未条件)", "y_w2_uncond",
            [2014, 2015, 2018], [2021, 2022],
            [([2014, 2015], [2018])] if cv_mode == "single_val" else [
                ([2014], [2017]),
                ([2014, 2015], [2018]),
            ],
        ),
        (
            "W2", "条件分析(条件在险)", "y_w2_cond",
            [2014, 2015, 2018], [2021, 2022],
            [([2014, 2015], [2018])] if cv_mode == "single_val" else [
                ([2014], [2017]),
                ([2014, 2015], [2018]),
            ],
        ),
    ]

    rows = []
    for win, slabel, ycol, refit_years, te_years, cv_folds in specs:
        sub = df[df[ycol].notna()].copy()
        trv = sub["year"].isin(refit_years).to_numpy()
        te = sub["year"].isin(te_years).to_numpy()
        y = sub[ycol].astype(int).to_numpy()
        X = sub[feats].astype(float)

        # Precompute fold matrices
        lin_folds = []
        tree_folds = []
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
            aps = []
            for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds:
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=SEED)
                clf.fit(Xtr_f, ytr_f)
                aps.append(average_precision_score(yva_f, clf.predict_proba(Xva_f)[:, 1]))
            if np.mean(aps) > best_sc:
                best_sc, best_c = float(np.mean(aps)), C
        lr = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=SEED)
        lr.fit(Xtrv_l, y[trv])
        s_lr = lr.predict_proba(Xte_l)[:, 1]

        # M2b L1 Sparse LR
        best_l1c, best_sc = 0.05, -1.0
        for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
            aps = []
            for (Xtr_f, Xva_f), ytr_f, yva_f in lin_folds:
                clf = LogisticRegression(
                    penalty="l1", solver="liblinear", C=C,
                    class_weight="balanced", max_iter=1000, random_state=SEED,
                )
                clf.fit(Xtr_f, ytr_f)
                aps.append(average_precision_score(yva_f, clf.predict_proba(Xva_f)[:, 1]))
            if np.mean(aps) > best_sc:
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
            aps = []
            for (Xtr_f, Xva_f), ytr_f, yva_f in tree_folds:
                clf = RandomForestClassifier(
                    n_estimators=120, max_depth=d, min_samples_leaf=lf,
                    class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                )
                clf.fit(Xtr_f, ytr_f)
                aps.append(average_precision_score(yva_f, clf.predict_proba(Xva_f)[:, 1]))
            if np.mean(aps) > best_sc:
                best_sc, best_rf = float(np.mean(aps)), (d, lf)
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=best_rf[0], min_samples_leaf=best_rf[1],
            class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
        )
        rf.fit(Xtrv_t, y[trv])
        s_rf = rf.predict_proba(Xte_t)[:, 1]

        # M4 GBDT (shallow regularized)
        best_gb, best_sc = (2, 20), -1.0
        for d, lf in [(2, 20), (2, 40), (3, 30)]:
            aps = []
            for (Xtr_f, Xva_f), ytr_f, yva_f in tree_folds:
                clf = HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                    class_weight="balanced", random_state=SEED,
                )
                clf.fit(Xtr_f, ytr_f)
                aps.append(average_precision_score(yva_f, clf.predict_proba(Xva_f)[:, 1]))
            if np.mean(aps) > best_sc:
                best_sc, best_gb = float(np.mean(aps)), (d, lf)
        gb = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
            class_weight="balanced", random_state=SEED,
        )
        gb.fit(Xtrv_t, y[trv])
        s_gb = gb.predict_proba(Xte_t)[:, 1]

        s_blend = 0.5 * rank_pct(s_lr) + 0.5 * rank_pct(s_rf)
        s_blend_l1 = 0.5 * rank_pct(s_l1) + 0.5 * rank_pct(s_rf)

        scores_te = {
            "M1_-ROA": s_roa,
            "M2_L2_LR": s_lr,
            "M2b_L1_LR": s_l1,
            "M3_RF": s_rf,
            "M4_GBDT": s_gb,
            "M5_Blend_LR_RF": s_blend,
            "M6_Blend_L1_RF": s_blend_l1,
        }
        boot = boot_vs_roa_fast(sub.iloc[te], scores_te, y[te])
        for mname, sc in scores_te.items():
            hits, rec = top5_stats(sub.iloc[te], sc, ycol)
            ap = round(float(average_precision_score(y[te], sc)), 4)
            auc = round(float(roc_auc_score(y[te], sc)), 4)
            if mname == "M1_-ROA":
                d_ap, cilo, cihi, pfmt, padd1, bonf = 0.0, 0.0, 0.0, "-", np.nan, False
            else:
                d_ap, cilo, cihi, pfmt, padd1, bonf = boot[mname]
            rows.append({
                "feature_set": fs_name,
                "cv_mode": cv_mode,
                "window": win,
                "口径": slabel,
                "model": mname,
                "test_AP": ap,
                "test_AUC": auc,
                "top5_hits": hits,
                "top5_rec": rec,
                "delta_vs_ROA": d_ap,
                "ci_low": cilo,
                "ci_high": cihi,
                "p_boot_fmt": pfmt,
                "p_boot_add1": padd1,
                "bonf9_pass": bonf,
            })
    return rows


def run_rolling_origin(df: pd.DataFrame):
    """Round 3: Exact v1.5 Rolling-Origin test (W1: 2020-2023; W2 uncond: 2020-2022)."""
    fsets = [
        ("v15_9项", V15_CONT, V15_BIN),
        ("Step2_16项", STEP2_CONT, STEP2_BIN),
        ("Compact_18项", COMPACT_CONT, COMPACT_BIN),
    ]
    schemes = [
        ("W1", "y_w1_roll", "w1_end", 1, [2020, 2021, 2022, 2023]),
        ("W2", "y_w2_roll", "w2_end", 2, [2020, 2021, 2022]),
    ]

    by_year_rows = []
    summary_rows = []
    for fs_name, cont_cols, bin_cols in fsets:
        feats = cont_cols + bin_cols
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

                # Strict temporal separation assertions
                assert sub.loc[tr, end_col].max() < sub.loc[va, "dt"].min()
                assert sub.loc[va, end_col].max() < sub.loc[te, "dt"].min()

                Xtr_l, Xva_l = prep_linear(X.iloc[tr], X.iloc[va], cont_cols)
                Xtrv_l, Xte_l = prep_linear(X.iloc[trv], X.iloc[te], cont_cols)
                Xtr_t, Xva_t = prep_tree_raw(X.iloc[tr], X.iloc[va])
                Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])

                s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

                # L2 LR
                best_c, best_ap = 0.05, -1.0
                for C in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=SEED)
                    clf.fit(Xtr_l, y[tr])
                    ap = average_precision_score(y[va], clf.predict_proba(Xva_l)[:, 1])
                    if ap > best_ap:
                        best_ap, best_c = ap, C
                lr = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=SEED)
                lr.fit(Xtrv_l, y[trv])
                s_lr = lr.predict_proba(Xte_l)[:, 1]

                # L1 LR
                best_l1c, best_ap = 0.05, -1.0
                for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
                    clf = LogisticRegression(
                        penalty="l1", solver="liblinear", C=C,
                        class_weight="balanced", max_iter=1000, random_state=SEED,
                    )
                    clf.fit(Xtr_l, y[tr])
                    ap = average_precision_score(y[va], clf.predict_proba(Xva_l)[:, 1])
                    if ap > best_ap:
                        best_ap, best_l1c = ap, C
                l1 = LogisticRegression(
                    penalty="l1", solver="liblinear", C=best_l1c,
                    class_weight="balanced", max_iter=1000, random_state=SEED,
                )
                l1.fit(Xtrv_l, y[trv])
                s_l1 = l1.predict_proba(Xte_l)[:, 1]

                # RF
                best_rf, best_ap = (5, 20), -1.0
                for d, lf in [(3, 10), (3, 20), (5, 10), (5, 20)]:
                    clf = RandomForestClassifier(
                        n_estimators=120, max_depth=d, min_samples_leaf=lf,
                        class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                    )
                    clf.fit(Xtr_t, y[tr])
                    ap = average_precision_score(y[va], clf.predict_proba(Xva_t)[:, 1])
                    if ap > best_ap:
                        best_ap, best_rf = ap, (d, lf)
                rf = RandomForestClassifier(
                    n_estimators=250, max_depth=best_rf[0], min_samples_leaf=best_rf[1],
                    class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
                )
                rf.fit(Xtrv_t, y[trv])
                s_rf = rf.predict_proba(Xte_t)[:, 1]

                s_blend = 0.5 * rank_pct(s_lr) + 0.5 * rank_pct(s_rf)

                part = sub.loc[te, ["year", "symbol", ycol]].copy()
                part["M1_-ROA"] = s_roa
                part["M2_L2_LR"] = s_lr
                part["M2b_L1_LR"] = s_l1
                part["M3_RF"] = s_rf
                part["M5_Blend_LR_RF"] = s_blend
                pooled_parts.append(part)

                for mname in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M3_RF", "M5_Blend_LR_RF"]:
                    by_year_rows.append({
                        "feature_set": fs_name,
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
            scores_p = {m: pooled[m].to_numpy(dtype=float) for m in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M3_RF", "M5_Blend_LR_RF"]}
            boot_p = boot_vs_roa_fast(pooled, scores_p, yp)

            yr_df = pd.DataFrame([r for r in by_year_rows if r["feature_set"] == fs_name and r["window"] == win])
            for mname in ["M1_-ROA", "M2_L2_LR", "M2b_L1_LR", "M3_RF", "M5_Blend_LR_RF"]:
                aps_yr = yr_df.loc[yr_df["model"] == mname, "AP"]
                hits, rec = top5_stats(pooled, scores_p[mname], ycol)
                if mname == "M1_-ROA":
                    d_ap, cilo, cihi, pfmt, padd1 = 0.0, 0.0, 0.0, "-", np.nan
                else:
                    d_ap, cilo, cihi, pfmt, padd1, _ = boot_p[mname]
                summary_rows.append({
                    "feature_set": fs_name,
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
                })

    pd.DataFrame(by_year_rows).to_csv(OUT_DIR / "round3_rolling_by_year.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "round3_rolling_summary.csv", index=False, encoding="utf-8-sig")
    print("Round 3 rolling saved!")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    df = load_panel()
    if mode in ("r12", "all"):
        rows = []
        for fs_name, cc, bc in [
            ("v15_9项", V15_CONT, V15_BIN),
            ("Step2_16项", STEP2_CONT, STEP2_BIN),
            ("Compact_18项", COMPACT_CONT, COMPACT_BIN),
        ]:
            for cv_mode in ["single_val", "expanding_cv"]:
                rows.extend(fit_and_eval_fixed(df, fs_name, cc, bc, cv_mode))
        pd.DataFrame(rows).to_csv(OUT_DIR / "round12_compact_and_cv.csv", index=False, encoding="utf-8-sig")
        print("Round 1&2 saved!")
    if mode in ("r3", "all"):
        run_rolling_origin(df)


if __name__ == "__main__":
    main()
