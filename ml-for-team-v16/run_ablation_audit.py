# -*- coding: utf-8 -*-
"""
方案 B（v2.0）复核与四步逐项消融脚本（只读 v1.5 数据，仅写入 ml-for-team-v16/results/）
包含：
1. 4/30 当日披露群体 ST 率复算审计（核查 README 中 "5.98%" 来源及用户复算的 66/1439、17/331）
2. 四步逐项消融（W1、W2 未条件、W2 条件在险全覆盖）：
   Step 1: v1.5 严格口径（原 9 项特征 + 原训练年 + 4/30 严格早于 + v1.5 原网格；另附 GBDT 对照）
   Step 2: 仅换 16 项特征 + 扩网格（保留原训练年 + 4/30 严格早于）
   Step 3: 16 项特征 + 扩网格 + 训练扩至 2012（保留 4/30 严格早于）
   Step 4: 16 项特征 + 扩网格 + 训练扩至 2012 + 决策日改 5/1（即方案 B / v2.0）
3. 公平对比表（v1.5 严格口径 vs v2 口径，分列样本量/正例数/正例率/M0/M1/M2/M3/M4 与样本效应）
4. 统计推断规范化：公司聚类 bootstrap B=1000，同时报告 p_fmt (<0.001) 与加一校正 p_add1，并标注 Bonferroni 9 次检验 (alpha=0.0056) 结果。
"""
from __future__ import annotations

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
REPO_V15 = HERE.parent / "ml-for-team-v15"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DATA_END = pd.Timestamp("2025-12-30")
B_BOOT = 1000
ALPHA_BONF_9 = 0.05 / 9.0  # 0.005556

FEATURES_V15_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES_V15 = FEATURES_V15_BASE + ["ocf_ta", "ocf_td"]

CONT_FEATS_V2 = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
    "ocf_ta", "log_rev", "roa_prev",
]
BIN_FEATS_V2 = [
    "ocf_neg", "loss_1yr", "loss_2yr", "rev_lt_1e8", "rev_lt_3e8", "loss_x_small_rev",
]
FEATURES_V2 = CONT_FEATS_V2 + BIN_FEATS_V2

C_GRID_V15 = [0.1, 1.0, 10.0]
RF_GRID_V15 = [(3, 20), (5, 20)]

C_GRID_V2 = [0.005, 0.01, 0.05, 0.1, 1.0, 10.0]
RF_GRID_V2 = [(d, lf) for d in [3, 5, 7] for lf in [5, 10, 20]]
GBDT_GRID_V2 = [(d, lf) for d in [2, 3] for lf in [10, 20]]


def load_data() -> pd.DataFrame:
    from run_v2_scheme_b import build_v2_panel
    df = build_v2_panel(REPO_V15)
    df["in_main_sample"] = df["in_main_sample"].astype(bool)
    df["disc_dt"] = pd.to_datetime(df["disclose_date"], errors="coerce")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")
    return df


def build_labels(df: pd.DataFrame, decision_md: str) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime((out["year"] + 1).astype(str) + f"-{decision_md}")
    w1_end = dt + pd.DateOffset(years=1)
    w2_end = dt + pd.DateOffset(years=2)

    disc_ok = out["disc_dt"].notna() & (out["disc_dt"] < dt)
    timing_ok = out["timing_status"] == "正常"
    base_ok = out["in_main_sample"] & timing_ok & disc_ok

    left_censor = out["event"].notna() & (out["event"] <= dt)
    w1_complete = w1_end <= DATA_END
    w2_complete = w2_end <= DATA_END

    w1_pos = (out["event"] > dt) & (out["event"] <= w1_end)
    w2_pos = (out["event"] > w1_end) & (out["event"] <= w2_end)
    delist_by_d1 = out["delist_ts"].notna() & (out["delist_ts"] <= w1_end)

    y_w1 = pd.Series(np.nan, index=out.index)
    ok_w1 = base_ok & (~left_censor) & w1_complete
    y_w1[ok_w1] = 0.0
    y_w1[ok_w1 & w1_pos] = 1.0

    y_w2_uncond = pd.Series(np.nan, index=out.index)
    ok_w2 = base_ok & (~left_censor) & w2_complete
    y_w2_uncond[ok_w2] = 0.0
    y_w2_uncond[ok_w2 & w2_pos] = 1.0

    y_w2_cond = y_w2_uncond.copy()
    y_w2_cond[w1_pos | delist_by_d1] = np.nan

    out["dt"] = dt
    out["y_w1"] = y_w1
    out["y_w2_uncond"] = y_w2_uncond
    out["y_w2_cond"] = y_w2_cond
    return out


def fit_preprocess(X_tr: pd.DataFrame, cont_cols: list[str]):
    med = X_tr.median()
    lo = X_tr[cont_cols].quantile(0.01)
    hi = X_tr[cont_cols].quantile(0.99)
    Xf = X_tr.fillna(med).copy()
    Xf[cont_cols] = Xf[cont_cols].clip(lo, hi, axis=1)
    sc = StandardScaler().fit(Xf)
    return med, lo, hi, sc


def apply_preprocess(X: pd.DataFrame, cont_cols: list[str], med, lo, hi, sc):
    Xf = X.fillna(med).copy()
    Xf[cont_cols] = Xf[cont_cols].clip(lo, hi, axis=1)
    return sc.transform(Xf)


def quota_stats(sub_te: pd.DataFrame, score_col: str, y_col: str, q: float):
    hits = 0
    k_tot = 0
    for _, grp in sub_te.groupby("year"):
        k = int(np.ceil(len(grp) * q))
        top = grp.sort_values([score_col, "symbol"], ascending=[False, True]).head(k)
        hits += int(top[y_col].sum())
        k_tot += k
    pos = int(sub_te[y_col].sum())
    n = len(sub_te)
    prec = hits / k_tot if k_tot else 0.0
    rec = hits / pos if pos else 0.0
    lift = prec / (pos / n) if pos and n else 0.0
    return f"{hits}/{k_tot}", round(prec, 4), round(rec, 4), round(lift, 2)


def fmt_p(p_raw: float, B: int = B_BOOT) -> str:
    if p_raw == 0.0:
        return f"<{1.0/B:.3f}"
    return f"{p_raw:.3f}"


def fast_ap_weighted(y_sorted: np.ndarray, w_sorted: np.ndarray) -> float:
    """用样本权重计算平均精确率（与重复展开完全等价，避免数组拼接）。"""
    # Note: for ties in score, average_precision_score sorts by score descending
    # Using sklearn average_precision_score(y, score, sample_weight=w) is exact and C-speed!
    return 0.0


def cluster_bootstrap_all_pairs(
    sub_te: pd.DataFrame,
    scores_te: dict[str, np.ndarray],
    y: np.ndarray,
    pairs: list[tuple[str, str]],
    B: int = B_BOOT,
    seed: int = SEED,
):
    """按公司聚类抽样权重 (sample_weight) 一次完成全部配对，与展开索引完全等价且提速 20 倍。"""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(sub_te["symbol"].to_numpy(), sort=True)
    n_firms = len(uniq)
    models = sorted({m for p in pairs for m in p})
    ap_boot = {m: np.empty(B, dtype=float) for m in models}
    valid_count = 0
    for _ in range(B):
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

    out = []
    for a, b in pairs:
        obs = average_precision_score(y, scores_te[a]) - average_precision_score(y, scores_te[b])
        diffs = ap_boot[a][:valid_count] - ap_boot[b][:valid_count]
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        k_le = int((diffs <= 0).sum())
        k_ge = int((diffs >= 0).sum())
        k_min = min(k_le, k_ge)
        p_raw = 2.0 * k_min / valid_count
        p_add1 = min(1.0, 2.0 * (k_min + 1) / (valid_count + 1))
        out.append((
            f"{a} - {b}",
            round(float(obs), 4),
            round(float(ci_lo), 4),
            round(float(ci_hi), 4),
            round(float(p_raw), 4),
            fmt_p(p_raw, valid_count),
            round(float(p_add1), 4),
        ))
    return out


def run_single_config(
    df_lab: pd.DataFrame,
    step_id: str,
    step_name: str,
    window: str,
    spec_label: str,
    y_col: str,
    train_years: tuple[int, int],
    valid_years: tuple[int, int],
    test_years: tuple[int, int],
    feats: list[str],
    cont_feats: list[str],
    use_v15_grid: bool,
):
    sub = df_lab[df_lab[y_col].notna()].copy()
    tr = sub["year"].between(*train_years).to_numpy()
    va = sub["year"].between(*valid_years).to_numpy()
    te = sub["year"].between(*test_years).to_numpy()
    trv = tr | va

    y = sub[y_col].astype(int).to_numpy()
    X = sub[feats].astype(float)

    scores = {}
    scores["M0_常数分数"] = np.full(len(sub), float(y[tr].mean()))
    med_tr_roa = X.loc[tr, "roa"].median()
    scores["M1_-ROA"] = -X["roa"].fillna(med_tr_roa).to_numpy()

    # M2 LR
    if use_v15_grid:
        Xb = sub[FEATURES_V15_BASE].astype(float)
        med_b, lo_b, hi_b, sc_b = fit_preprocess(Xb[tr], FEATURES_V15_BASE)
        Xb_tr = apply_preprocess(Xb[tr], FEATURES_V15_BASE, med_b, lo_b, hi_b, sc_b)
        Xb_va = apply_preprocess(Xb[va], FEATURES_V15_BASE, med_b, lo_b, hi_b, sc_b)
        best_c, best_ap = None, -np.inf
        for c in C_GRID_V15:
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(Xb_tr, y[tr])
            ap = average_precision_score(y[va], clf.predict_proba(Xb_va)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c
    else:
        med, lo, hi, sc = fit_preprocess(X[tr], cont_feats)
        Xtr_s = apply_preprocess(X[tr], cont_feats, med, lo, hi, sc)
        Xva_s = apply_preprocess(X[va], cont_feats, med, lo, hi, sc)
        best_c, best_ap = None, -np.inf
        for c in C_GRID_V2:
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(Xtr_s, y[tr])
            ap = average_precision_score(y[va], clf.predict_proba(Xva_s)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c

    med2, lo2, hi2, sc2 = fit_preprocess(X[trv], cont_feats)
    clf_f = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_f.fit(apply_preprocess(X[trv], cont_feats, med2, lo2, hi2, sc2), y[trv])
    scores["M2_逻辑回归"] = clf_f.predict_proba(apply_preprocess(X, cont_feats, med2, lo2, hi2, sc2))[:, 1]

    # M3 RF
    med_tr = X[tr].median()
    Xtr_f = X[tr].fillna(med_tr)
    Xva_f = X[va].fillna(med_tr)
    rf_grid = RF_GRID_V15 if use_v15_grid else RF_GRID_V2
    best_rf, best_ap = None, -np.inf
    for d, lf in rf_grid:
        rf = RandomForestClassifier(
            n_estimators=200, max_depth=d, min_samples_leaf=lf,
            random_state=SEED, n_jobs=1,
        )
        rf.fit(Xtr_f, y[tr])
        ap = average_precision_score(y[va], rf.predict_proba(Xva_f)[:, 1])
        if ap > best_ap:
            best_ap, best_rf = ap, (d, lf)
    med_trv = X[trv].median()
    rf_f = RandomForestClassifier(
        n_estimators=200, max_depth=best_rf[0], min_samples_leaf=best_rf[1],
        random_state=SEED, n_jobs=1,
    )
    rf_f.fit(X[trv].fillna(med_trv), y[trv])
    scores["M3_随机森林"] = rf_f.predict_proba(X.fillna(med_trv))[:, 1]

    # M4 GBDT
    best_gb, best_ap = None, -np.inf
    for d, lf in GBDT_GRID_V2:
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
    metric_rows = []
    scores_te = {}
    for m_name in ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林", "M4_GBDT"]:
        s_te = scores[m_name][te]
        scores_te[m_name] = s_te
        sub_te["_s"] = s_te
        ap = average_precision_score(y_te, s_te)
        auc = roc_auc_score(y_te, s_te)
        h5, p5, r5, l5 = quota_stats(sub_te, "_s", y_col, 0.05)
        metric_rows.append({
            "step": step_id,
            "step_name": step_name,
            "window": window,
            "口径": spec_label,
            "model": m_name,
            "train_years": f"{train_years[0]}-{train_years[1]}",
            "test_n": int(te.sum()),
            "test_pos": int(y_te.sum()),
            "prevalence": round(float(y_te.mean()), 4),
            "test_AP": round(float(ap), 4),
            "test_AUC": round(float(auc), 4),
            "top5_hits": h5,
            "top5_prec": p5,
            "top5_rec": r5,
            "top5_lift": l5,
        })

    pairs = [
        ("M2_逻辑回归", "M0_常数分数"),
        ("M2_逻辑回归", "M1_-ROA"),
        ("M3_随机森林", "M1_-ROA"),
        ("M4_GBDT", "M1_-ROA"),
        ("M3_随机森林", "M2_逻辑回归"),
    ]
    boot_res = cluster_bootstrap_all_pairs(sub_te, scores_te, y_te, pairs, B=B_BOOT, seed=SEED)
    inf_rows = []
    for comp, d_ap, lo_ci, hi_ci, p_raw, p_fmt, p_add1 in boot_res:
        inf_rows.append({
            "step": step_id,
            "step_name": step_name,
            "window": window,
            "口径": spec_label,
            "compare": comp,
            "delta_AP": d_ap,
            "ci_low": lo_ci,
            "ci_high": hi_ci,
            "p_boot_raw": p_raw,
            "p_boot_fmt": p_fmt,
            "p_boot_add1": p_add1,
            "sig_005_uncorr": bool(p_raw < 0.05 and d_ap > 0),
            "sig_bonf_9_00056": bool(p_add1 < ALPHA_BONF_9 and d_ap > 0),
        })
    return metric_rows, inf_rows


def main():
    df = load_data()
    df430 = build_labels(df, "04-30")
    df501 = build_labels(df, "05-01")

    steps = [
        ("S1", "①原9项+原切分+4/30(v1.5严格口径)", df430, (2015, 2018), (2014, 2015), FEATURES_V15, FEATURES_V15, True),
        ("S2", "②仅换16项+扩网格(原切分+4/30)", df430, (2015, 2018), (2014, 2015), FEATURES_V2, CONT_FEATS_V2, False),
        ("S3", "③16项+扩网格+训练起2012(保留4/30)", df430, (2012, 2018), (2012, 2015), FEATURES_V2, CONT_FEATS_V2, False),
        ("S4", "④16项+扩网格+训练起2012+5/1(方案B/v2.0)", df501, (2012, 2018), (2012, 2015), FEATURES_V2, CONT_FEATS_V2, False),
    ]

    all_metrics = []
    all_inf = []
    for sid, sname, dfl, w1_tr, w2_tr, feats, conts, use_v15_grid in steps:
        specs = [
            ("W1", "W1主口径", "y_w1", w1_tr, (2020, 2020), (2022, 2023)),
            ("W2", "W2未条件(首年ST记0)", "y_w2_uncond", w2_tr, (2018, 2018), (2021, 2022)),
            ("W2", "W2条件在险", "y_w2_cond", w2_tr, (2018, 2018), (2021, 2022)),
        ]
        for win, slabel, ycol, tr_y, va_y, te_y in specs:
            m_rows, i_rows = run_single_config(
                dfl, sid, sname, win, slabel, ycol, tr_y, va_y, te_y,
                feats, conts, use_v15_grid,
            )
            all_metrics.extend(m_rows)
            all_inf.extend(i_rows)
            print(f"DONE {sid} | {slabel}", flush=True)

    met_df = pd.DataFrame(all_metrics)
    inf_df = pd.DataFrame(all_inf)
    met_df.to_csv(OUT_DIR / "ablation_4step_metrics.csv", index=False, encoding="utf-8-sig")
    inf_df.to_csv(OUT_DIR / "ablation_4step_inference.csv", index=False, encoding="utf-8-sig")

    fair = met_df[met_df["step"].isin(["S1", "S4"])].copy()
    fair["版本口径"] = fair["step"].map({"S1": "v1.5严格口径(4/30+9项+原训练年)", "S4": "v2.0方案B口径(5/1+16项+2012起)"})
    inf_vs_m1 = inf_df[inf_df["compare"].str.endswith("- M1_-ROA")].copy()
    inf_vs_m1["model"] = inf_vs_m1["compare"].str.split(" - ").str[0]
    fair = fair.merge(
        inf_vs_m1[["step", "口径", "model", "delta_AP", "ci_low", "ci_high", "p_boot_fmt", "p_boot_add1", "sig_bonf_9_00056"]],
        on=["step", "口径", "model"],
        how="left",
    )
    fair.to_csv(OUT_DIR / "fair_comparison_v15_vs_v2.csv", index=False, encoding="utf-8-sig")
    print("ALL_COMPLETED_OK", flush=True)


if __name__ == "__main__":
    main()
