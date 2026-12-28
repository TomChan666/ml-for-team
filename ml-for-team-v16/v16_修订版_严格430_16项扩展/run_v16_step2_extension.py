# -*- coding: utf-8 -*-
"""
v1.6 修订版（Step ②：严格 4/30 原口径 + 原切分 + 16 项规则阈值特征探索性扩展）
定位：事后探索性特征扩展（不修改 v1.5 主文口径、主模型与 H1—H3；只读 v1.5 数据，仅写入本目录 results/）。

核心口径（全部对齐 v1.5 严格口径，仅在特征与模型网格做扩展）：
  1. 决策日：dt = (year + 1)-04-30，严格早于披露（disclose_date < dt），测试集与 v1.5 逐行一致：
     - W1 测试集：4,569 行 / 66 正例（1.44%）
     - W2 未条件（主口径，首年已 ST 记 0）：4,553 行 / 77 正例（1.69%）
     - W2 条件在险（条件分析，剔除首年 ST 与 D1 前退市）：4,498 行 / 77 正例（1.71%）
  2. 严格错期固定切分（沿用 v1.5 原切分，不扩 2012 年）：
     - W1：训练 2015–2018 / 验证 2020 / 测试 2022–2023
     - W2：训练 2014–2015 / 验证 2018 / 测试 2021–2022
  3. 特征扩展（16 项，均仅用当年及上年年报，无时间泄露）：
     - 10 项连续特征：roa, opm, lev, wc_ta, aturn, rev_growth, size, ocf_ta, log_rev, roa_prev
     - 6 项规则阈值二元特征：ocf_neg, loss_1yr, loss_2yr, rev_lt_1e8, rev_lt_3e8, loss_x_small_rev
  4. 统计推断：公司聚类 bootstrap B=1,000，规范输出 p<0.001 与加一校正 p_add1，并标明 9 次 Bonferroni (alpha=0.0056)。

用法：
  python run_v16_step2_extension.py
"""
from __future__ import annotations

import shutil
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
V16_ROOT = HERE.parent
REPO_V15 = V16_ROOT.parent / "ml-for-team-v15"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DATA_END = pd.Timestamp("2025-12-30")
B_BOOT = 1000
ALPHA_BONF_9 = 0.05 / 9.0  # 0.005556

CONT_FEATS = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
    "ocf_ta", "log_rev", "roa_prev",
]
BIN_FEATS = [
    "ocf_neg", "loss_1yr", "loss_2yr", "rev_lt_1e8", "rev_lt_3e8", "loss_x_small_rev",
]
FEATURES_16 = CONT_FEATS + BIN_FEATS

C_GRID = [0.005, 0.01, 0.05, 0.1, 1.0, 10.0]
RF_GRID = [(d, lf) for d in [3, 5, 7] for lf in [5, 10, 20]]
GBDT_GRID = [(d, lf) for d in [2, 3] for lf in [10, 20]]


def load_panel_strict_430() -> pd.DataFrame:
    df = pd.read_csv(REPO_V15 / "Code" / "机器学习-lpc-建模表.csv", dtype={"symbol": str}, low_memory=False)
    df["symbol"] = df["symbol"].str.zfill(6)
    df["in_main_sample"] = df["in_main_sample"].astype(bool)
    df["is_excluded_pre2014"] = df["is_excluded_pre2014"].astype(bool)

    ins = pd.read_parquet(REPO_V15 / "data" / "processed_v15" / "fs_comins_annual.parquet")
    ins["year"] = ins["accper"].astype(str).str[:4].astype(int)
    ins["symbol"] = ins["stkcd"].astype(str).str.zfill(6)
    ins = ins[["symbol", "year", "revenue", "net_profit"]].drop_duplicates(
        ["symbol", "year"], keep="last"
    )
    df = df.merge(ins, on=["symbol", "year"], how="left")

    df = df.sort_values(["listed_co_id", "year"]).reset_index(drop=True)
    prev_year = df.groupby("listed_co_id")["year"].shift(1)
    consec = (df["year"] - prev_year) == 1
    df["roa_prev"] = np.where(consec, df.groupby("listed_co_id")["roa"].shift(1), np.nan)
    df["np_prev"] = np.where(consec, df.groupby("listed_co_id")["net_profit"].shift(1), np.nan)

    rev_eff = df["revenue"].where(df["revenue"] > 0)
    df["log_rev"] = np.log(rev_eff)
    df["ocf_neg"] = np.where(df["ocf_ta"].notna(), (df["ocf_ta"] < 0).astype(float), np.nan)
    df["loss_1yr"] = np.where(df["net_profit"].notna(), (df["net_profit"] < 0).astype(float), np.nan)
    df["loss_2yr"] = np.where(
        df["net_profit"].notna() & df["np_prev"].notna(),
        ((df["net_profit"] < 0) & (df["np_prev"] < 0)).astype(float),
        np.nan,
    )
    df["rev_lt_1e8"] = np.where(df["revenue"].notna(), (df["revenue"] < 1e8).astype(float), np.nan)
    df["rev_lt_3e8"] = np.where(df["revenue"].notna(), (df["revenue"] < 3e8).astype(float), np.nan)
    df["loss_x_small_rev"] = np.where(
        df["loss_1yr"].notna() & df["rev_lt_3e8"].notna(),
        ((df["loss_1yr"] == 1) & (df["rev_lt_3e8"] == 1)).astype(float),
        np.nan,
    )

    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)
    df["disc_dt"] = pd.to_datetime(df["disclose_date"], errors="coerce")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")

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

    # 窄口径财务类标记（沿用 v1.5 原因归类）
    reason_df = pd.read_csv(REPO_V15 / "Code" / "机器学习-lpc-原因分组.csv")
    if "symbol" in reason_df.columns and "reason_group" in reason_df.columns:
        reason_df["symbol"] = reason_df["symbol"].astype(str).str.zfill(6)
        fin_syms = set(reason_df.loc[reason_df["reason_group"] == "财务类", "symbol"])
        df["is_fin_st"] = df["symbol"].isin(fin_syms)
    else:
        df["is_fin_st"] = df["first_st_reason"].astype(str).str.contains("财务|亏损|净资产|营业收入|审计", na=False)

    # 严格早于与严格错期断言
    for col in ["y_w1", "y_w2_uncond", "y_w2_cond"]:
        ent = df[col].notna()
        assert (df.loc[ent, "disc_dt"] < df.loc[ent, "dt"]).all(), f"{col} 存在非严格早于披露"

    # W1 严格错期断言: train(2015-2018) -> valid(2020) -> test(2022-2023)
    assert df.loc[df["year"].between(2015, 2018), "w1_end"].max() < df.loc[df["year"] == 2020, "dt"].min()
    assert df.loc[df["year"] == 2020, "w1_end"].max() < df.loc[df["year"].isin([2022, 2023]), "dt"].min()
    # W2 严格错期断言: train(2014-2015) -> valid(2018) -> test(2021-2022)
    assert df.loc[df["year"].between(2014, 2015), "w2_end"].max() < df.loc[df["year"] == 2018, "dt"].min()
    assert df.loc[df["year"] == 2018, "w2_end"].max() < df.loc[df["year"].isin([2021, 2022]), "dt"].min()

    return df


def fit_preprocess(X_tr: pd.DataFrame):
    med = X_tr.median()
    lo = X_tr[CONT_FEATS].quantile(0.01)
    hi = X_tr[CONT_FEATS].quantile(0.99)
    Xf = X_tr.fillna(med).copy()
    Xf[CONT_FEATS] = Xf[CONT_FEATS].clip(lo, hi, axis=1)
    sc = StandardScaler().fit(Xf)
    return med, lo, hi, sc


def apply_preprocess(X: pd.DataFrame, med, lo, hi, sc):
    Xf = X.fillna(med).copy()
    Xf[CONT_FEATS] = Xf[CONT_FEATS].clip(lo, hi, axis=1)
    return sc.transform(Xf)


def quota_stats(sub_te: pd.DataFrame, score_col: str, y_col: str, q: float):
    hits = 0
    k_tot = 0
    for _, grp in sub_te.groupby("year"):
        k = int(np.ceil(len(grp) * q))
        top = grp.sort_values([score_col, "symbol"], ascending=[False, True], kind="stable").head(k)
        hits += int(top[y_col].sum())
        k_tot += k
    pos = int(sub_te[y_col].sum())
    n = len(sub_te)
    prec = hits / k_tot if k_tot else 0.0
    rec = hits / pos if pos else 0.0
    lift = prec / (pos / n) if pos and n else 0.0
    return f"{hits}/{k_tot}", round(prec, 4), round(rec, 4), round(lift, 2)


def fmt_p(p_raw: float, B: int = B_BOOT) -> str:
    return f"<{1.0/B:.3f}" if p_raw == 0.0 else f"{p_raw:.3f}"


def cluster_bootstrap_all_pairs(sub_te: pd.DataFrame, scores_te: dict[str, np.ndarray], y: np.ndarray, pairs):
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(sub_te["symbol"].to_numpy(), sort=True)
    n_firms = len(uniq)
    models = sorted({m for p in pairs for m in p})
    ap_boot = {m: np.empty(B_BOOT, dtype=float) for m in models}
    valid_count = 0
    for _ in range(B_BOOT):
        draw = rng.integers(0, n_firms, size=n_firms)
        firm_w = np.bincount(draw, minlength=n_firms)
        w = firm_w[codes]
        pos_w = float((y * w).sum())
        tot_w = float(w.sum())
        if pos_w == 0 or pos_w == tot_w:
            continue
        for m in models:
            ap_boot[m][valid_count] = average_precision_score(y, scores_te[m], sample_weight=w)
        valid_count += 1

    rows = []
    for a, b in pairs:
        obs = average_precision_score(y, scores_te[a]) - average_precision_score(y, scores_te[b])
        diffs = ap_boot[a][:valid_count] - ap_boot[b][:valid_count]
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        k_min = min(int((diffs <= 0).sum()), int((diffs >= 0).sum()))
        p_raw = 2.0 * k_min / valid_count
        p_add1 = min(1.0, 2.0 * (k_min + 1) / (valid_count + 1))
        rows.append((
            f"{a} - {b}",
            round(float(obs), 4),
            round(float(ci_lo), 4),
            round(float(ci_hi), 4),
            fmt_p(p_raw, valid_count),
            round(float(p_add1), 4),
            bool(p_raw < 0.05 and obs > 0),
            bool(p_add1 < ALPHA_BONF_9 and obs > 0),
        ))
    return rows


def main():
    df = load_panel_strict_430()
    specs = [
        ("W1", "主口径(4/30严格早于)", "y_w1", (2015, 2018), (2020, 2020), (2022, 2023)),
        ("W2", "主口径(未条件_首年ST记0)", "y_w2_uncond", (2014, 2015), (2018, 2018), (2021, 2022)),
        ("W2", "条件分析(条件在险)", "y_w2_cond", (2014, 2015), (2018, 2018), (2021, 2022)),
    ]

    metric_rows = []
    inf_rows = []
    narrow_rows = []

    for win, slabel, ycol, tr_y, va_y, te_y in specs:
        sub = df[df[ycol].notna()].copy()
        tr = sub["year"].between(*tr_y).to_numpy()
        va = sub["year"].between(*va_y).to_numpy()
        te = sub["year"].between(*te_y).to_numpy()
        trv = tr | va

        y = sub[ycol].astype(int).to_numpy()
        X = sub[FEATURES_16].astype(float)

        scores = {}
        scores["M0_常数分数"] = np.full(len(sub), float(y[tr].mean()))
        med_roa = float(X.loc[tr, "roa"].median())
        scores["M1_-ROA"] = -X["roa"].fillna(med_roa).to_numpy()

        # M2 LR
        med, lo, hi, sc = fit_preprocess(X[tr])
        Xtr_s, Xva_s = apply_preprocess(X[tr], med, lo, hi, sc), apply_preprocess(X[va], med, lo, hi, sc)
        best_c, best_ap = None, -np.inf
        for c in C_GRID:
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(Xtr_s, y[tr])
            ap = average_precision_score(y[va], clf.predict_proba(Xva_s)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c
        med2, lo2, hi2, sc2 = fit_preprocess(X[trv])
        clf_f = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf_f.fit(apply_preprocess(X[trv], med2, lo2, hi2, sc2), y[trv])
        scores["M2_逻辑回归"] = clf_f.predict_proba(apply_preprocess(X, med2, lo2, hi2, sc2))[:, 1]

        # M3 RF
        med_tr = X[tr].median()
        Xtr_f, Xva_f = X[tr].fillna(med_tr), X[va].fillna(med_tr)
        best_rf, best_ap = None, -np.inf
        for d, lf in RF_GRID:
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=d, min_samples_leaf=lf, random_state=SEED, n_jobs=1
            )
            rf.fit(Xtr_f, y[tr])
            ap = average_precision_score(y[va], rf.predict_proba(Xva_f)[:, 1])
            if ap > best_ap:
                best_ap, best_rf = ap, (d, lf)
        med_trv = X[trv].median()
        rf_f = RandomForestClassifier(
            n_estimators=200, max_depth=best_rf[0], min_samples_leaf=best_rf[1], random_state=SEED, n_jobs=1
        )
        rf_f.fit(X[trv].fillna(med_trv), y[trv])
        scores["M3_随机森林"] = rf_f.predict_proba(X.fillna(med_trv))[:, 1]

        # M4 GBDT
        best_gb, best_ap = None, -np.inf
        for d, lf in GBDT_GRID:
            gb = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_depth=d,
                min_samples_leaf=lf, l2_regularization=1.0, random_state=SEED,
            )
            gb.fit(X[tr], y[tr])
            ap = average_precision_score(y[va], gb.predict_proba(X[va])[:, 1])
            if ap > best_ap:
                best_ap, best_gb = ap, (d, lf)
        gb_f = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=best_gb[0],
            min_samples_leaf=best_gb[1], l2_regularization=1.0, random_state=SEED,
        )
        gb_f.fit(X[trv], y[trv])
        scores["M4_GBDT"] = gb_f.predict_proba(X)[:, 1]

        sub_te = sub[te].copy()
        y_te = y[te]
        scores_te = {}
        for m_name in ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林", "M4_GBDT"]:
            s_te = scores[m_name][te]
            scores_te[m_name] = s_te
            sub_te["_s"] = s_te
            ap = average_precision_score(y_te, s_te)
            auc = roc_auc_score(y_te, s_te)
            h5, p5, r5, l5 = quota_stats(sub_te, "_s", ycol, 0.05)
            h2, p2, r2, l2 = quota_stats(sub_te, "_s", ycol, 0.02)
            metric_rows.append({
                "window": win,
                "口径": slabel,
                "model": m_name,
                "train_n": int(tr.sum()),
                "train_pos": int(y[tr].sum()),
                "valid_n": int(va.sum()),
                "valid_pos": int(y[va].sum()),
                "test_n": int(te.sum()),
                "test_pos": int(y_te.sum()),
                "prevalence": round(float(y_te.mean()), 4),
                "test_AP": round(float(ap), 4),
                "test_AUC": round(float(auc), 4),
                "top5_hits": h5,
                "top5_prec": p5,
                "top5_rec": r5,
                "top5_lift": l5,
                "top2_hits": h2,
                "top2_prec": p2,
                "top2_rec": r2,
                "top2_lift": l2,
            })

            # 窄口径财务类检验（剔除非财务类正例）
            non_fin_pos = (sub_te[ycol] == 1) & (~sub_te["is_fin_st"])
            sub_n = sub_te[~non_fin_pos].copy()
            yn = sub_n[ycol].astype(int).to_numpy()
            sn = sub_n["_s"].to_numpy()
            hn5, _, rn5, ln5 = quota_stats(sub_n, "_s", ycol, 0.05)
            narrow_rows.append({
                "window": win,
                "口径": slabel,
                "model": m_name,
                "test_n": len(sub_n),
                "fin_pos": int(yn.sum()),
                "test_AP": round(float(average_precision_score(yn, sn)), 4),
                "test_AUC": round(float(roc_auc_score(yn, sn)), 4),
                "top5_hits": hn5,
                "top5_rec": rn5,
                "top5_lift": ln5,
            })

        pairs = [
            ("M2_逻辑回归", "M0_常数分数"),
            ("M2_逻辑回归", "M1_-ROA"),
            ("M3_随机森林", "M1_-ROA"),
            ("M4_GBDT", "M1_-ROA"),
            ("M3_随机森林", "M2_逻辑回归"),
            ("M4_GBDT", "M2_逻辑回归"),
        ]
        for comp, d_ap, ci_lo, ci_hi, p_fmt, p_add1, s05, sbonf in cluster_bootstrap_all_pairs(
            sub_te, scores_te, y_te, pairs
        ):
            inf_rows.append({
                "window": win,
                "口径": slabel,
                "compare": comp,
                "delta_AP": d_ap,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "p_boot_fmt": p_fmt,
                "p_boot_add1": p_add1,
                "sig_005_uncorr": s05,
                "sig_bonf_9_00056": sbonf,
                "note": "事后探索性扩展；B=1000公司聚类bootstrap；9次Bonferroni阈值0.0056",
            })
        print(f"DONE {win} | {slabel}", flush=True)

    pd.DataFrame(metric_rows).to_csv(OUT_DIR / "v16_step2_固定切分_五模型对比.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inf_rows).to_csv(OUT_DIR / "v16_step2_统计推断_测试集.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(narrow_rows).to_csv(OUT_DIR / "v16_step2_窄口径财务类检验.csv", index=False, encoding="utf-8-sig")

    # 同步复制消融与公平对比辅助表，保证本目录自洽完整
    for fname in [
        "audit_430_st_rate.csv",
        "fair_comparison_v15_vs_v2.csv",
        "ablation_4step_metrics.csv",
        "ablation_4step_inference.csv",
    ]:
        src = V16_ROOT / "results" / fname
        if src.exists():
            shutil.copy2(src, OUT_DIR / fname)

    print("V16_STEP2_COMPLETED_OK", flush=True)


if __name__ == "__main__":
    main()
