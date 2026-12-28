# -*- coding: utf-8 -*-
"""
v1.6 零新增数据深挖实验（严格 4/30 口径 + v1.5 原切分 + 只读本地 processed_v15 四张表）
目标：在不补充任何外部数据、不改动 v1.5 样本/切分/标签口径的前提下，系统检验：
  1. 分组特征消融（G0 原16项 -> +A 净资产/累计亏空 -> +B 盈余质量/商誉/其他应收款 -> +C 短债悬崖/多期恶化 -> +D 披露拖延/行业相对/上市年龄）
  2. 建模策略改进（树模型取消 1%/99% 缩尾、ElasticNet 稀疏逻辑回归、LR+RF+GBDT 无参秩融合）
  3. 完整公司聚类 Bootstrap (B=1,000) 统计推断与特征重要性诊断
"""
from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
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

G0_CONT = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size", "ocf_ta", "log_rev", "roa_prev"]
G0_BIN = ["ocf_neg", "loss_1yr", "loss_2yr", "rev_lt_1e8", "rev_lt_3e8", "loss_x_small_rev"]

GA_CONT = ["re_ta", "eq_ta", "log_eq"]
GA_BIN = ["re_neg", "eq_neg"]

GB_CONT = [
    "op_roa", "nonop_ta", "impair_ta", "goodwill_ta",
    "other_rec_ta", "other_pay_ta", "ar_inv_ta", "accrual_ta", "cash_sales_rev",
]
GB_BIN = ["op_loss"]

GC_CONT = [
    "cash_ta", "st_debt_ta", "log_cash_to_st_debt", "fin_exp_ta", "fcf_ta",
    "delta_roa", "delta_lev", "delta_re_ta", "delta_cash_ta", "delta_other_rec",
]
GC_BIN = ["ocf_neg_2yr", "rev_drop_2yr"]

GD_CONT = ["disc_days_to_430", "list_age", "roa_ind_adj", "lev_ind_adj", "re_ta_ind_adj"]
GD_BIN = ["disc_late_apr20"]


def load_rich_panel() -> pd.DataFrame:
    df = pd.read_csv(REPO_V15 / "Code" / "机器学习-lpc-建模表.csv", dtype={"symbol": str}, low_memory=False)
    df["symbol"] = df["symbol"].str.zfill(6)
    df["in_main_sample"] = df["in_main_sample"].astype(bool)
    df["is_excluded_pre2014"] = df["is_excluded_pre2014"].astype(bool)

    p = REPO_V15 / "data" / "processed_v15"
    bas = pd.read_parquet(p / "fs_combas_annual.parquet")
    bas["year"] = bas["accper"].astype(str).str[:4].astype(int)
    bas["symbol"] = bas["stkcd"].astype(str).str.zfill(6)
    bas_cols = [
        "symbol", "year", "cash", "accounts_receivable", "other_receivables", "inventory",
        "goodwill", "total_assets", "short_term_loans", "other_payables",
        "noncurrent_liab_due_1y", "total_liabilities", "retained_earnings",
        "equity_parent", "total_equity",
    ]
    bas = bas[bas_cols].drop_duplicates(["symbol", "year"], keep="last")

    ins = pd.read_parquet(p / "fs_comins_annual.parquet")
    ins["year"] = ins["accper"].astype(str).str[:4].astype(int)
    ins["symbol"] = ins["stkcd"].astype(str).str.zfill(6)
    ins_cols = [
        "symbol", "year", "revenue", "finance_expense", "asset_impairment", "credit_impairment",
        "investment_income", "operating_profit", "nonoperating_income", "nonoperating_expense",
        "net_profit",
    ]
    ins = ins[ins_cols].drop_duplicates(["symbol", "year"], keep="last")

    scf = pd.read_parquet(p / "fs_comscfd_annual.parquet")
    scf["year"] = scf["accper"].astype(str).str[:4].astype(int)
    scf["symbol"] = scf["stkcd"].astype(str).str.zfill(6)
    scf_cols = ["symbol", "year", "cash_from_sales", "cfo_net", "capex_cash", "cff_net"]
    scf = scf[scf_cols].drop_duplicates(["symbol", "year"], keep="last")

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
    eq = df["equity_parent"].fillna(df["total_equity"])

    # --- G0 (original 16 features) ---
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

    # --- GA: Equity & Retained Earnings ---
    df["re_ta"] = df["retained_earnings"] / ta
    df["eq_ta"] = eq / ta
    df["log_eq"] = np.log(eq.clip(lower=1e6))
    df["re_neg"] = np.where(df["retained_earnings"].notna(), (df["retained_earnings"] < 0).astype(float), np.nan)
    df["eq_neg"] = np.where(eq.notna(), (eq <= 0).astype(float), np.nan)

    # --- GB: Earnings quality, impairment, tunneling ---
    df["op_roa"] = df["operating_profit"] / ta
    df["op_loss"] = np.where(df["operating_profit"].notna(), (df["operating_profit"] < 0).astype(float), np.nan)
    df["nonop_ta"] = (df["nonoperating_income"].fillna(0) - df["nonoperating_expense"].fillna(0)) / ta
    df["impair_ta"] = (df["asset_impairment"].fillna(0).abs() + df["credit_impairment"].fillna(0).abs()) / ta
    df["goodwill_ta"] = df["goodwill"].fillna(0) / ta
    df["other_rec_ta"] = df["other_receivables"].fillna(0) / ta
    df["other_pay_ta"] = df["other_payables"].fillna(0) / ta
    df["ar_inv_ta"] = (df["accounts_receivable"].fillna(0) + df["inventory"].fillna(0)) / ta
    df["accrual_ta"] = (df["net_profit"] - df["cfo_net"]) / ta
    df["cash_sales_rev"] = df["cash_from_sales"] / rev_eff

    # --- GC: Liquidity cliff & multi-year deterioration ---
    st_debt = df["short_term_loans"].fillna(0) + df["noncurrent_liab_due_1y"].fillna(0)
    df["cash_ta"] = df["cash"] / ta
    df["st_debt_ta"] = st_debt / ta
    df["log_cash_to_st_debt"] = np.log1p(df["cash"].clip(lower=0) / (st_debt + 1e6))
    df["fin_exp_ta"] = df["finance_expense"].fillna(0) / ta
    df["fcf_ta"] = (df["cfo_net"] - df["capex_cash"].fillna(0)) / ta

    prev_year = df.groupby("listed_co_id")["year"].shift(1)
    consec = (df["year"] - prev_year) == 1
    for src, dst in [
        ("roa", "roa_prev"),
        ("net_profit", "np_prev"),
        ("lev", "lev_prev"),
        ("re_ta", "re_ta_prev"),
        ("cash_ta", "cash_ta_prev"),
        ("other_rec_ta", "other_rec_prev"),
        ("ocf_ta", "ocf_ta_prev"),
        ("rev_growth", "rev_growth_prev"),
    ]:
        df[dst] = np.where(consec, df.groupby("listed_co_id")[src].shift(1), np.nan)

    df["loss_2yr"] = np.where(
        df["net_profit"].notna() & df["np_prev"].notna(),
        ((df["net_profit"] < 0) & (df["np_prev"] < 0)).astype(float),
        np.nan,
    )
    df["delta_roa"] = df["roa"] - df["roa_prev"]
    df["delta_lev"] = df["lev"] - df["lev_prev"]
    df["delta_re_ta"] = df["re_ta"] - df["re_ta_prev"]
    df["delta_cash_ta"] = df["cash_ta"] - df["cash_ta_prev"]
    df["delta_other_rec"] = df["other_rec_ta"] - df["other_rec_prev"]
    df["ocf_neg_2yr"] = np.where(
        df["ocf_ta"].notna() & df["ocf_ta_prev"].notna(),
        ((df["ocf_ta"] < 0) & (df["ocf_ta_prev"] < 0)).astype(float),
        np.nan,
    )
    df["rev_drop_2yr"] = np.where(
        df["rev_growth"].notna() & df["rev_growth_prev"].notna(),
        ((df["rev_growth"] < 0) & (df["rev_growth_prev"] < 0)).astype(float),
        np.nan,
    )

    # --- Strict 4/30 dates & labels ---
    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)
    df["disc_dt"] = pd.to_datetime(df["disclose_date"], errors="coerce")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")

    # --- GD: Disclosure delay, listing age, same-year industry-adjusted ---
    df["disc_days_to_430"] = (df["dt"] - df["disc_dt"]).dt.days.astype(float)
    df["disc_late_apr20"] = np.where(
        df["disc_days_to_430"].notna(), (df["disc_days_to_430"] <= 10).astype(float), np.nan
    )
    list_yr = pd.to_datetime(df["_list_dt"], errors="coerce").dt.year
    df["list_age"] = (df["year"] - list_yr).clip(lower=0)

    ind_raw = df["_ind_c"].fillna(df["_ind_raw"]).fillna("UNK").astype(str)
    df["ind_sec"] = ind_raw.str[:2]
    for col in ["roa", "lev", "re_ta"]:
        med_iy = df.groupby(["year", "ind_sec"])[col].transform("median")
        df[f"{col}_ind_adj"] = df[col] - med_iy

    disc_ok = df["disc_dt"].notna() & (df["disc_dt"] < df["dt"])
    timing_ok = df["timing_status"] == "正常"
    left_censor = df["event"].notna() & (df["event"] <= df["dt"])
    base_ok = df["in_main_sample"] & (~df["is_excluded_pre2014"]) & timing_ok & disc_ok & (~left_censor)

    w1_complete = df["w1_end"] <= DATA_END
    w2_complete = df["w2_end"] <= DATA_END
    w1_pos = (df["event"] > df["dt"]) & (df["event"] <= df["w1_end"])
    w2_pos = (df["event"] > df["w1_end"]) & (df["event"] <= df["w2_end"])
    delist_by_d1 = df["delist_ts"].notna() & (df["delist_ts"] <= df["w1_end"])

    df["y_w1"] = np.nan
    df.loc[base_ok & w1_complete, "y_w1"] = 0.0
    df.loc[base_ok & w1_complete & w1_pos, "y_w1"] = 1.0

    df["y_w2_uncond"] = np.nan
    df.loc[base_ok & w2_complete, "y_w2_uncond"] = 0.0
    df.loc[base_ok & w2_complete & w2_pos, "y_w2_uncond"] = 1.0

    df["y_w2_cond"] = np.nan
    cond_ok = base_ok & w2_complete & (~w1_pos) & (~delist_by_d1)
    df.loc[cond_ok, "y_w2_cond"] = 0.0
    df.loc[cond_ok & w2_pos, "y_w2_cond"] = 1.0

    # Strict assertions
    for col in ["y_w1", "y_w2_uncond", "y_w2_cond"]:
        ent = df[col].notna()
        assert (df.loc[ent, "disc_dt"] < df.loc[ent, "dt"]).all()
        assert (df.loc[ent, "disc_days_to_430"] >= 1).all()

    return df


def prep_linear(X_tr, X_te, cont_cols, bin_cols):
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


def prep_tree_raw(X_tr, X_te):
    med = X_tr.median()
    return X_tr.fillna(med).to_numpy(dtype=float), X_te.fillna(med).to_numpy(dtype=float)


def rank_pct(arr: np.ndarray) -> np.ndarray:
    return pd.Series(arr).rank(pct=True).to_numpy()


def top5_rec(sub_te: pd.DataFrame, score: np.ndarray, ycol: str):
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


def boot_vs_roa(sub_te: pd.DataFrame, scores_te: dict[str, np.ndarray], y: np.ndarray):
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(sub_te["symbol"].to_numpy(), sort=True)
    n_firms = len(uniq)
    models = list(scores_te.keys())
    ap_boot = {m: np.empty(B_BOOT, dtype=float) for m in models}
    valid_c = 0
    for _ in range(B_BOOT):
        draw = rng.integers(0, n_firms, size=n_firms)
        w = np.bincount(draw, minlength=n_firms)[codes]
        pos_w = float((y * w).sum())
        tot_w = float(w.sum())
        if pos_w == 0 or pos_w == tot_w:
            continue
        for m in models:
            ap_boot[m][valid_c] = average_precision_score(y, scores_te[m], sample_weight=w)
        valid_c += 1

    out = {}
    for m in models:
        if m == "M1_-ROA":
            continue
        obs = average_precision_score(y, scores_te[m]) - average_precision_score(y, scores_te["M1_-ROA"])
        diffs = ap_boot[m][:valid_c] - ap_boot["M1_-ROA"][:valid_c]
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        k_min = min(int((diffs <= 0).sum()), int((diffs >= 0).sum()))
        p_raw = 2.0 * k_min / valid_c
        p_add1 = min(1.0, 2.0 * (k_min + 1) / (valid_c + 1))
        p_fmt = f"<{1.0/valid_c:.3f}" if p_raw == 0.0 else f"{p_raw:.3f}"
        out[m] = (round(float(obs), 4), round(float(ci_lo), 4), round(float(ci_hi), 4), p_fmt, round(float(p_add1), 4), bool(p_add1 < ALPHA_BONF_9 and obs > 0))
    return out


def run_feature_set(df: pd.DataFrame, fs_name: str, cont_cols: list[str], bin_cols: list[str], raw_tree: bool = True):
    feats = cont_cols + bin_cols
    specs = [
        ("W1", "主口径(4/30)", "y_w1", (2015, 2018), (2020, 2020), (2022, 2023)),
        ("W2", "主口径(未条件)", "y_w2_uncond", (2014, 2015), (2018, 2018), (2021, 2022)),
        ("W2", "条件分析(条件在险)", "y_w2_cond", (2014, 2015), (2018, 2018), (2021, 2022)),
    ]
    rows = []
    imp_rows = []
    for win, slabel, ycol, tr_y, va_y, te_y in specs:
        sub = df[df[ycol].notna()].copy()
        tr = sub["year"].between(*tr_y).to_numpy()
        va = sub["year"].between(*va_y).to_numpy()
        te = sub["year"].between(*te_y).to_numpy()
        trv = tr | va

        y = sub[ycol].astype(int).to_numpy()
        X = sub[feats].astype(float)

        Xtr_l, Xva_l = prep_linear(X.iloc[tr], X.iloc[va], cont_cols, bin_cols)
        Xtrv_l, Xte_l = prep_linear(X.iloc[trv], X.iloc[te], cont_cols, bin_cols)

        if raw_tree:
            Xtr_t, Xva_t = prep_tree_raw(X.iloc[tr], X.iloc[va])
            Xtrv_t, Xte_t = prep_tree_raw(X.iloc[trv], X.iloc[te])
        else:
            Xtr_t, Xva_t = Xtr_l, Xva_l
            Xtrv_t, Xte_t = Xtrv_l, Xte_l

        # M1 -ROA
        s_roa = -sub.iloc[te]["roa"].fillna(sub.iloc[trv]["roa"].median()).to_numpy(dtype=float)

        # M2 L2 LR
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

        # M2b L1 Sparse LR (liblinear, fast)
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
        l1lr = LogisticRegression(
            penalty="l1", solver="liblinear", C=best_l1c,
            class_weight="balanced", max_iter=1000, random_state=SEED,
        )
        l1lr.fit(Xtrv_l, y[trv])
        s_enet = l1lr.predict_proba(Xte_l)[:, 1]

        # M3 RF
        best_rf, best_ap = (5, 10), -1.0
        for d, lf in [(3, 10), (5, 10), (5, 20), (7, 10)]:
            clf = RandomForestClassifier(
                n_estimators=100, max_depth=d, min_samples_leaf=lf,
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

        # M4 HGBDT
        best_gb, best_ap = (2, 20), -1.0
        for d, lf in [(2, 20), (3, 20), (3, 40)]:
            clf = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.05, max_depth=d, min_samples_leaf=lf,
                class_weight="balanced", random_state=SEED,
            )
            clf.fit(Xtr_t, y[tr])
            ap = average_precision_score(y[va], clf.predict_proba(Xva_t)[:, 1])
            if ap > best_ap:
                best_ap, best_gb = ap, (d, lf)
        gb = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_depth=best_gb[0], min_samples_leaf=best_gb[1],
            class_weight="balanced", random_state=SEED,
        )
        gb.fit(Xtrv_t, y[trv])
        s_gb = gb.predict_proba(Xte_t)[:, 1]

        # M5 Rank Blend (LR + RF + GBDT, zero extra tuning)
        s_blend = (rank_pct(s_lr) + rank_pct(s_rf) + rank_pct(s_gb)) / 3.0
        # M6 Rank Blend (LR + RF)
        s_blend2 = (rank_pct(s_lr) + rank_pct(s_rf)) / 2.0

        scores_te = {
            "M1_-ROA": s_roa,
            "M2_LR": s_lr,
            "M2b_ElasticNet": s_enet,
            "M3_RF": s_rf,
            "M4_GBDT": s_gb,
            "M5_Blend_LR_RF_GB": s_blend,
            "M6_Blend_LR_RF": s_blend2,
        }
        boot_res = boot_vs_roa(sub.iloc[te], scores_te, y[te])

        for mname, sc in scores_te.items():
            hits, rec = top5_rec(sub.iloc[te], sc, ycol)
            ap = round(float(average_precision_score(y[te], sc)), 4)
            auc = round(float(roc_auc_score(y[te], sc)), 4)
            if mname == "M1_-ROA":
                d_ap, cilo, cihi, pfmt, padd1, bonf = 0.0, 0.0, 0.0, "-", np.nan, False
            else:
                d_ap, cilo, cihi, pfmt, padd1, bonf = boot_res[mname]
            rows.append({
                "feature_set": fs_name,
                "n_feats": len(feats),
                "raw_tree": raw_tree,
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

        if fs_name == "G4_全量_A+B+C+D" and slabel != "条件分析(条件在险)":
            for f, c_lr, imp_rf in zip(feats, lr.coef_[0], rf.feature_importances_):
                imp_rows.append({
                    "window": win,
                    "feature": f,
                    "lr_coef": round(float(c_lr), 4),
                    "rf_importance": round(float(imp_rf), 4),
                })

    return rows, imp_rows


def main():
    import sys
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    df = load_rich_panel()
    configs = [
        ("G0_原16项_树缩尾", G0_CONT, G0_BIN, False),
        ("G0_原16项_树去缩尾", G0_CONT, G0_BIN, True),
        ("G1_+A_净资产与累计亏空", G0_CONT + GA_CONT, G0_BIN + GA_BIN, True),
        ("G2_+B_盈余质量与占款减值", G0_CONT + GA_CONT + GB_CONT, G0_BIN + GA_BIN + GB_BIN, True),
        ("G3_+C_短债悬崖与动态恶化", G0_CONT + GA_CONT + GB_CONT + GC_CONT, G0_BIN + GA_BIN + GB_BIN + GC_BIN, True),
        ("G4_全量_A+B+C+D", G0_CONT + GA_CONT + GB_CONT + GC_CONT + GD_CONT, G0_BIN + GA_BIN + GB_BIN + GC_BIN + GD_BIN, True),
    ]
    if part.isdigit():
        idx = int(part)
        configs = [configs[idx]]
    elif part == "p1":
        configs = configs[:3]
    elif part == "p2":
        configs = configs[3:]
    all_rows = []
    all_imps = []
    for name, cc, bc, rt in configs:
        print(f"Running {name} ({len(cc)+len(bc)} feats)...")
        r, imp = run_feature_set(df, name, cc, bc, raw_tree=rt)
        all_rows.extend(r)
        all_imps.extend(imp)

    out_csv = OUT_DIR / (f"deep_mining_ablation_{part}.csv" if part != "all" else "deep_mining_ablation_all.csv")
    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    if all_imps:
        pd.DataFrame(all_imps).to_csv(OUT_DIR / "deep_mining_feature_importance.csv", index=False, encoding="utf-8-sig")

    piv = res_df.pivot_table(index=["window", "口径", "feature_set"], columns="model", values="test_AP")
    print(piv[["M1_-ROA", "M2_LR", "M2b_ElasticNet", "M3_RF", "M4_GBDT", "M5_Blend_LR_RF_GB", "M6_Blend_LR_RF"]].to_string())


if __name__ == "__main__":
    main()
