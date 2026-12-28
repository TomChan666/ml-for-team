# -*- coding: utf-8 -*-
"""
方案 B（v2.0 完整规范版）端到端复现脚本
用法：
    python run_v2_scheme_b.py --repo "D:\\大学\\大三\\学习资料\\经济金融机器学习\\小组大作业\\ml-for-team"
若脚本已放入仓库根目录（含 Code/ 与 data/processed_v15/），直接运行 python run_v2_scheme_b.py 即可。

核心口径（v2.0）：
  1. 零新增数据源：全部特征仅来自 data/processed_v15/ 现有三表；
  2. 决策日 dt = (year+1)-05-01：4/30 当日按期公布年报满足 disclose_date < dt，晚报(>4/30)严格剔除；
  3. 严格错期固定切分：W1 训练 2012-2018 / 验证 2020 / 测试 2022-2023；
                       W2 训练 2012-2015 / 验证 2018 / 测试 2021-2022；
  4. W2 主口径升级为条件在险口径（D1 时仍上市且尚未首次 ST），首年已 ST 记 0 保留作对照；
  5. 特征集：7 基础 + ocf_ta + ocf_neg + 规则对齐与滞后特征（log_rev/loss_1yr/loss_2yr/rev_lt_1e8/rev_lt_3e8/loss_x_small_rev/roa_prev）；
     仅对连续特征做 1%/99% 缩尾，不对 0/1 指示特征缩尾；
  6. 各模型独立验证集选参，选参冻结后在 train+valid 重拟合，测试集只评价一次。
"""
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
DATA_END = pd.Timestamp("2025-12-30")
C_GRID = [0.005, 0.01, 0.05, 0.1, 1.0, 10.0]
RF_GRID = [(d, lf) for d in [3, 5, 7] for lf in [5, 10, 20]]
GBDT_GRID = [(d, lf) for d in [2, 3] for lf in [10, 20]]

CONT_FEATS = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
    "ocf_ta", "log_rev", "roa_prev",
]
BIN_FEATS = [
    "ocf_neg", "loss_1yr", "loss_2yr", "rev_lt_1e8", "rev_lt_3e8", "loss_x_small_rev",
]
FEATURES_V2 = CONT_FEATS + BIN_FEATS
MODELS = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林", "M4_GBDT"]


def resolve_repo(cli_repo: str | None) -> Path:
    if cli_repo:
        return Path(cli_repo).resolve()
    here = Path(__file__).resolve().parent
    for cand in [here, here.parent, here.parent / "ml-for-team", here.parent / "ml-for-team-v15"]:
        if (cand / "Code" / "机器学习-lpc-建模表.csv").exists():
            return cand
    raise FileNotFoundError("未找到仓库根目录（需包含 Code/机器学习-lpc-建模表.csv），请使用 --repo 指定路径。")


def fit_preprocess_lr(X_train):
    med = X_train.median()
    lo = X_train[CONT_FEATS].quantile(0.01)
    hi = X_train[CONT_FEATS].quantile(0.99)
    Xc = X_train.fillna(med).copy()
    Xc[CONT_FEATS] = Xc[CONT_FEATS].clip(lo, hi, axis=1)
    sc = StandardScaler().fit(Xc)
    return med, lo, hi, sc


def transform_lr(X, stat):
    med, lo, hi, sc = stat
    Xc = X.fillna(med).copy()
    Xc[CONT_FEATS] = Xc[CONT_FEATS].clip(lo, hi, axis=1)
    return sc.transform(Xc)


def topk_metrics(years, symbols, y, score, q):
    d = pd.DataFrame({"year": years, "symbol": symbols, "label": y, "score": score})
    hits, ktot = 0, 0
    for _, g in d.groupby("year"):
        k = int(math.ceil(len(g) * q))
        g = g.sort_values(["score", "symbol"], ascending=[False, True], kind="stable")
        hits += int(g.iloc[:k]["label"].sum())
        ktot += k
    pos = int(y.sum())
    prec = hits / ktot if ktot else np.nan
    rec = hits / pos if pos else np.nan
    lift = prec / (pos / len(y)) if pos else np.nan
    return hits, ktot, prec, rec, lift


def build_v2_panel(repo: Path):
    base = pd.read_csv(repo / "Code" / "机器学习-lpc-建模表.csv", dtype={"symbol": str})
    base["symbol"] = base["symbol"].str.zfill(6)
    base["in_main_sample"] = base["in_main_sample"].astype(bool)
    base["is_excluded_pre2014"] = base["is_excluded_pre2014"].astype(bool)

    bs = pd.read_parquet(repo / "data" / "processed_v15" / "fs_combas_annual.parquet")
    is_ = pd.read_parquet(repo / "data" / "processed_v15" / "fs_comins_annual.parquet")
    cf = pd.read_parquet(repo / "data" / "processed_v15" / "fs_comscfd_annual.parquet")
    for t in (bs, is_, cf):
        t["year"] = t["accper"].str[:4].astype(int)
        t["symbol"] = t["stkcd"].astype(str).str.zfill(6)

    fin = (
        bs[["symbol", "year", "total_assets"]]
        .merge(is_[["symbol", "year", "revenue", "net_profit"]], on=["symbol", "year"], how="left")
        .merge(cf[["symbol", "year", "cfo_net"]], on=["symbol", "year"], how="left")
    )
    fin["roa_calc"] = fin["net_profit"] / fin["total_assets"].where(fin["total_assets"] > 0)

    m = base.merge(fin[["symbol", "year", "revenue", "net_profit", "cfo_net"]],
                   on=["symbol", "year"], how="left")

    prev = m[["listed_co_id", "year", "net_profit", "roa"]].copy()
    prev["year"] = prev["year"] + 1
    f11 = fin[fin["year"] == 2011].copy()
    code2co = (m.loc[m["year"] == 2012, ["symbol", "listed_co_id"]]
               .drop_duplicates("symbol").set_index("symbol")["listed_co_id"].to_dict())
    f11["listed_co_id"] = f11["symbol"].map(code2co)
    f11 = f11.dropna(subset=["listed_co_id"]).drop_duplicates("listed_co_id")
    p11 = f11[["listed_co_id", "year", "net_profit", "roa_calc"]].rename(columns={"roa_calc": "roa"}).copy()
    p11["year"] = 2012
    prev = pd.concat([prev, p11], ignore_index=True).drop_duplicates(["listed_co_id", "year"], keep="last")
    prev = prev.rename(columns={"net_profit": "net_profit_prev", "roa": "roa_prev"})
    m = m.merge(prev, on=["listed_co_id", "year"], how="left")

    m["log_rev"] = np.log(m["revenue"].where(m["revenue"] > 0) / 1_000_000)
    m["ocf_neg"] = (m["cfo_net"] < 0).astype(float)
    m.loc[m["cfo_net"].isna(), "ocf_neg"] = np.nan
    m["loss_1yr"] = (m["net_profit"] < 0).astype(float)
    m.loc[m["net_profit"].isna(), "loss_1yr"] = np.nan
    m["loss_2yr"] = ((m["net_profit"] < 0) & (m["net_profit_prev"] < 0)).astype(float)
    m.loc[m["net_profit"].isna() | m["net_profit_prev"].isna(), "loss_2yr"] = np.nan
    m["rev_lt_1e8"] = (m["revenue"] < 1e8).astype(float)
    m.loc[m["revenue"].isna(), "rev_lt_1e8"] = np.nan
    m["rev_lt_3e8"] = (m["revenue"] < 3e8).astype(float)
    m.loc[m["revenue"].isna(), "rev_lt_3e8"] = np.nan
    m["loss_x_small_rev"] = ((m["net_profit"] < 0) & (m["revenue"] < 3e8)).astype(float)
    m.loc[m["net_profit"].isna() | m["revenue"].isna(), "loss_x_small_rev"] = np.nan

    m["dt"] = pd.to_datetime((m["year"] + 1).astype(str) + "-05-01")
    m["disclose_date"] = pd.to_datetime(m["disclose_date"], errors="coerce")
    m["event"] = pd.to_datetime(m["first_st_date"], errors="coerce")
    m["delist_ts"] = pd.to_datetime(m["delist_date"], errors="coerce")
    m["w1_end"] = m["dt"] + pd.DateOffset(years=1)
    m["w2_end"] = m["dt"] + pd.DateOffset(years=2)

    m["disc_ok_v2"] = m["disclose_date"].notna() & (m["disclose_date"] < m["dt"])
    excluded = m["is_excluded_pre2014"]
    timing_bad = m["timing_status"] != "正常"
    left_censor = m["event"].notna() & (m["event"] <= m["dt"])
    w1_complete = m["w1_end"] <= DATA_END
    w2_complete = m["w2_end"] <= DATA_END

    w1_pos = (m["event"] > m["dt"]) & (m["event"] <= m["w1_end"])
    w2_first_year_st = (m["event"] > m["dt"]) & (m["event"] <= m["w1_end"])
    w2_pos = (m["event"] > m["w1_end"]) & (m["event"] <= m["w2_end"])
    delist_by_d1 = m["delist_ts"].notna() & (m["delist_ts"] <= m["w1_end"])

    base_ok = ~excluded & ~timing_bad & m["disc_ok_v2"] & ~left_censor

    m["w1_label"] = np.nan
    m.loc[base_ok & w1_complete, "w1_label"] = 0.0
    m.loc[base_ok & w1_complete & w1_pos, "w1_label"] = 1.0

    m["w2_label_cond"] = np.nan
    cond_ok = base_ok & w2_complete & ~w2_first_year_st & ~delist_by_d1
    m.loc[cond_ok, "w2_label_cond"] = 0.0
    m.loc[cond_ok & w2_pos, "w2_label_cond"] = 1.0

    m["w2_label_uncond"] = np.nan
    m.loc[base_ok & w2_complete, "w2_label_uncond"] = 0.0
    m.loc[base_ok & w2_complete & w2_pos, "w2_label_uncond"] = 1.0

    m["w1_split"] = np.where(m["year"].between(2012, 2018), "train",
                    np.where(m["year"] == 2020, "valid",
                    np.where(m["year"].isin([2022, 2023]), "test", "")))
    m["w2_split"] = np.where(m["year"].between(2012, 2015), "train",
                    np.where(m["year"] == 2018, "valid",
                    np.where(m["year"].isin([2021, 2022]), "test", "")))

    for sp, end_col, lab in [("w1_split", "w1_end", "w1_label"), ("w2_split", "w2_end", "w2_label_cond")]:
        entered = m[lab].notna()
        assert (m.loc[entered, "disclose_date"] < m.loc[entered, "dt"]).all(), "存在非严格早于披露"
        for a, b in [("train", "valid"), ("valid", "test")]:
            da = m.loc[m[sp] == a, end_col].max()
            db = m.loc[m[sp] == b, "dt"].min()
            assert da < db, f"{sp} {a}->{b} 越界: {da} >= {db}"

    return m[m["in_main_sample"]].copy()


def fit_and_score_models(sub, y, tr, va, te, features):
    trv = tr | va
    X = sub[features].astype(float)
    ytr, yva = y[tr], y[va]
    scores = {}

    scores["M0_常数分数"] = np.full(len(sub), float(ytr.mean()))
    med_roa = float(X.loc[tr, "roa"].median())
    scores["M1_-ROA"] = -X["roa"].fillna(med_roa).to_numpy()

    stat_tr = fit_preprocess_lr(X[tr])
    Xtr_s, Xva_s = transform_lr(X[tr], stat_tr), transform_lr(X[va], stat_tr)
    best_c, best_lr_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xtr_s, ytr)
        ap = average_precision_score(yva, clf.predict_proba(Xva_s)[:, 1])
        if ap > best_lr_ap:
            best_lr_ap, best_c = ap, c
    stat_trv = fit_preprocess_lr(X[trv])
    lr = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    lr.fit(transform_lr(X[trv], stat_trv), y[trv])
    scores["M2_逻辑回归"] = lr.predict_proba(transform_lr(X, stat_trv))[:, 1]

    med_tr = X[tr].median()
    Xtr_f, Xva_f = X[tr].fillna(med_tr), X[va].fillna(med_tr)
    best_rf, best_rf_ap = None, -np.inf
    for d, lf in RF_GRID:
        rf = RandomForestClassifier(n_estimators=200, max_depth=d, min_samples_leaf=lf,
                                    random_state=SEED, n_jobs=-1)
        rf.fit(Xtr_f, ytr)
        ap = average_precision_score(yva, rf.predict_proba(Xva_f)[:, 1])
        if ap > best_rf_ap:
            best_rf_ap, best_rf = ap, (d, lf)
    med_trv = X[trv].median()
    rf = RandomForestClassifier(n_estimators=200, max_depth=best_rf[0], min_samples_leaf=best_rf[1],
                                random_state=SEED, n_jobs=-1)
    rf.fit(X[trv].fillna(med_trv), y[trv])
    scores["M3_随机森林"] = rf.predict_proba(X.fillna(med_trv))[:, 1]

    best_gb, best_gb_ap = None, -np.inf
    for d, lf in GBDT_GRID:
        gb = HistGradientBoostingClassifier(max_depth=d, min_samples_leaf=lf,
                                            learning_rate=0.05, max_iter=150, random_state=SEED)
        gb.fit(X[tr], ytr)
        ap = average_precision_score(yva, gb.predict_proba(X[va])[:, 1])
        if ap > best_gb_ap:
            best_gb_ap, best_gb = ap, (d, lf)
    gb = HistGradientBoostingClassifier(max_depth=best_gb[0], min_samples_leaf=best_gb[1],
                                        learning_rate=0.05, max_iter=150, random_state=SEED)
    gb.fit(X[trv], y[trv])
    scores["M4_GBDT"] = gb.predict_proba(X)[:, 1]
    return scores


def run_all(repo: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build_v2_panel(repo)
    rng = np.random.default_rng(SEED)

    schemes = [
        ("W1", "主口径(5/1决策日)", "w1_label", "w1_split"),
        ("W2", "主口径(条件在险)", "w2_label_cond", "w2_split"),
        ("W2", "对照(首年ST记0)", "w2_label_uncond", "w2_split"),
    ]
    perf_rows, boot_rows, narrow_rows = [], [], []
    for win, cal, lcol, scol in schemes:
        sub = df[df[scol].isin(["train", "valid", "test"]) & df[lcol].notna()].copy()
        y = sub[lcol].astype(int).to_numpy()
        tr = (sub[scol] == "train").to_numpy()
        va = (sub[scol] == "valid").to_numpy()
        te = (sub[scol] == "test").to_numpy()
        scores = fit_and_score_models(sub, y, tr, va, te, FEATURES_V2)

        years_te = sub.loc[te, "year"].to_numpy()
        syms_te = sub.loc[te, "symbol"].to_numpy()
        yte = y[te]
        for m in MODELS:
            st = scores[m][te]
            tp5, k5, p5, r5, l5 = topk_metrics(years_te, syms_te, yte, st, 0.05)
            tp2, k2, p2, r2, l2 = topk_metrics(years_te, syms_te, yte, st, 0.02)
            perf_rows.append({
                "window": win, "口径": cal, "model": m,
                "train_n": int(tr.sum()), "train_pos": int(y[tr].sum()),
                "valid_n": int(va.sum()), "valid_pos": int(y[va].sum()),
                "test_n": int(te.sum()), "test_pos": int(yte.sum()),
                "prevalence": round(float(yte.mean()), 4),
                "test_AP": round(float(average_precision_score(yte, st)), 4),
                "test_AUC": round(float(roc_auc_score(yte, st)), 4),
                "top5_hits": f"{tp5}/{k5}", "top5_prec": round(float(p5), 4),
                "top5_rec": round(float(r5), 4), "top5_lift": round(float(l5), 2),
                "top2_hits": f"{tp2}/{k2}", "top2_prec": round(float(p2), 4),
                "top2_rec": round(float(r2), 4), "top2_lift": round(float(l2), 2),
            })

        sub_te = sub.loc[te].copy()
        fin_mask = ~((sub_te[lcol] == 1) & (sub_te["first_st_reason"] != "财务类"))
        y_fin = sub_te.loc[fin_mask, lcol].astype(int).to_numpy()
        yr_fin = sub_te.loc[fin_mask, "year"].to_numpy()
        sym_fin = sub_te.loc[fin_mask, "symbol"].to_numpy()
        for m in MODELS:
            s_fin = scores[m][te][fin_mask.to_numpy()]
            tp5, k5, p5, r5, l5 = topk_metrics(yr_fin, sym_fin, y_fin, s_fin, 0.05)
            narrow_rows.append({
                "window": win, "口径": cal, "model": m,
                "test_n": int(len(y_fin)), "fin_pos": int(y_fin.sum()),
                "test_AP": round(float(average_precision_score(y_fin, s_fin)), 4),
                "test_AUC": round(float(roc_auc_score(y_fin, s_fin)), 4),
                "top5_hits": f"{tp5}/{k5}", "top5_rec": round(float(r5), 4), "top5_lift": round(float(l5), 2),
            })

        uniq = np.unique(syms_te)
        groups = {u: np.where(syms_te == u)[0] for u in uniq}
        B = 1000
        boot_ap = {m: np.full(B, np.nan) for m in MODELS}
        for b in range(B):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([groups[uniq[j]] for j in pick])
            yb = yte[idx]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            for m in MODELS:
                boot_ap[m][b] = average_precision_score(yb, scores[m][te][idx])
        for a, b_ in [("M2_逻辑回归", "M0_常数分数"), ("M2_逻辑回归", "M1_-ROA"),
                      ("M3_随机森林", "M1_-ROA"), ("M4_GBDT", "M1_-ROA"),
                      ("M3_随机森林", "M2_逻辑回归"), ("M4_GBDT", "M2_逻辑回归")]:
            obs = average_precision_score(yte, scores[a][te]) - average_precision_score(yte, scores[b_][te])
            d = boot_ap[a] - boot_ap[b_]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            p2 = 2 * min((d <= 0).mean(), (d >= 0).mean())
            boot_rows.append({
                "window": win, "口径": cal, "compare": f"{a} - {b_}",
                "delta_AP": round(float(obs), 4), "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4), "p_boot": round(float(p2), 4),
            })

    pd.DataFrame(perf_rows).to_csv(out_dir / "v2_固定切分_五模型对比.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out_dir / "v2_统计推断_测试集.csv", index=False)
    pd.DataFrame(narrow_rows).to_csv(out_dir / "v2_窄口径财务类检验.csv", index=False)

    per_rows, all_detail = [], []
    for win, lcol, end_col, h, origins in [("W1", "w1_label", "w1_end", 1, [2020, 2021, 2022, 2023]),
                                           ("W2", "w2_label_cond", "w2_end", 2, [2020, 2021, 2022])]:
        for origin in origins:
            cutoff = origin - h - 1
            val_years = [cutoff - 1, cutoff]
            train_years = list(range(2012, val_years[0] - h))
            d = df[df[lcol].notna()].copy()
            d["fsp"] = np.where(d["year"].isin(train_years), "train",
                       np.where(d["year"].isin(val_years), "valid",
                       np.where(d["year"] == origin, "test", "")))
            d = d[d["fsp"] != ""].copy()
            tr, va, te = (d["fsp"] == "train").to_numpy(), (d["fsp"] == "valid").to_numpy(), (d["fsp"] == "test").to_numpy()
            y = d[lcol].astype(int).to_numpy()
            assert d.loc[tr, end_col].max() < d.loc[va, "dt"].min()
            assert d.loc[va, end_col].max() < d.loc[te, "dt"].min()

            scores = fit_and_score_models(d, y, tr, va, te, FEATURES_V2)
            yr_te, sym_te = d.loc[te, "year"].to_numpy(), d.loc[te, "symbol"].to_numpy()
            for m in MODELS:
                st, yt = scores[m][te], y[te]
                tp5, k5, p5, r5, l5 = topk_metrics(yr_te, sym_te, yt, st, 0.05)
                per_rows.append({
                    "window": win, "origin": origin, "model": m,
                    "train_years": f"{train_years[0]}-{train_years[-1]}",
                    "valid_years": f"{val_years[0]}-{val_years[-1]}",
                    "test_n": int(te.sum()), "test_pos": int(yt.sum()),
                    "test_AP": round(float(average_precision_score(yt, st)), 4),
                    "test_AUC": round(float(roc_auc_score(yt, st)), 4),
                    "top5_hits": f"{tp5}/{k5}", "top5_rec": round(float(r5), 4), "top5_lift": round(float(l5), 2),
                })
                for sym, lbl, sc in zip(sym_te, yt, st):
                    all_detail.append({"window": win, "origin": origin, "model": m,
                                       "symbol": sym, "label": int(lbl), "score": float(sc)})

    per_df = pd.DataFrame(per_rows)
    det_df = pd.DataFrame(all_detail)
    summ_rows = []
    for (win, m), g in per_df.groupby(["window", "model"], sort=False):
        dg = det_df[(det_df["window"] == win) & (det_df["model"] == m)]
        y, s = dg["label"].to_numpy(), dg["score"].to_numpy()
        tp5, k5, p5, r5, l5 = topk_metrics(dg["origin"].to_numpy(), dg["symbol"].to_numpy(), y, s, 0.05)
        summ_rows.append({
            "window": win, "model": m, "n_origins": int(g["origin"].nunique()),
            "AP_mean": round(float(g["test_AP"].mean()), 4),
            "AP_sd": round(float(g["test_AP"].std(ddof=1)), 4),
            "pooled_n": int(len(y)), "pooled_pos": int(y.sum()),
            "pooled_AP": round(float(average_precision_score(y, s)), 4),
            "pooled_AUC": round(float(roc_auc_score(y, s)), 4),
            "pooled_top5_hits": f"{tp5}/{k5}", "pooled_top5_prec": round(float(p5), 4),
            "pooled_top5_rec": round(float(r5), 4), "pooled_top5_lift": round(float(l5), 2),
        })
    per_df.to_csv(out_dir / "v2_滚动测试_分年.csv", index=False)
    pd.DataFrame(summ_rows).to_csv(out_dir / "v2_滚动测试_汇总.csv", index=False)
    print(f"全部完成，输出目录: {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=str, default=None, help="ml-for-team 仓库根目录路径")
    ap.add_argument("--out", type=str, default=None, help="输出目录（默认当前脚本所在目录/results）")
    args = ap.parse_args()
    repo_path = resolve_repo(args.repo)
    out_path = Path(args.out).resolve() if args.out else Path(__file__).resolve().parent / "results"
    run_all(repo_path, out_path)
