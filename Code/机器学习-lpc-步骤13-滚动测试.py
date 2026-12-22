# -*- coding: utf-8 -*-
"""
步骤13：滚动时间外测试（v1.4 严格早于 + 严格错期 + train+valid 重拟合）

目的：补充固定切分主检验的稳健性/泛化检验；不替换主检验。
规则：
  - 特征可得性：主口径仅 disclosure_status == '提前公布'（公布日严格早于决策日）。
  - 标签时点：对评分年 y，训练/验证样本的标签结束日必须严格早于下一阶段决策日：
      W1（12个月窗口）：可用年份上限 y-2；
      W2（24个月窗口）：可用年份上限 y-3。
  - 每折：取可用年份最后 2 年为验证集，其余更早年份（2012 起）为训练集；
          训练末年到验证首年之间同样满足窗口间隔（不重叠）。
  - 每折模型流程：训练集拟合预处理→验证集选 C / RF 深度→训练+验证重拟合→测试年评价。
  - 仅用严格早于口径；W2 主口径首年已 ST 记 0 沿用主口径标签。
输出：
  机器学习-lpc-滚动测试_分年.csv
  机器学习-lpc-滚动测试_汇总.csv
  机器学习-lpc-滚动测试_检查.json
  report/figures/fig8_滚动测试.png
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
C_GRID = [0.1, 1.0, 10.0]
DEPTH_GRID = [3, 5]
N_TREES = 200
MIN_LEAF = 20
TRAIN_START = 2012

FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES = FEATURES_BASE + ["ocf_ta", "ocf_td"]

# (window, label_col, end_col, horizon_years, origins)
SCHEMES = [
    ("W1", "w1_label", "w1_end", 1, [2020, 2021, 2022, 2023]),
    ("W2", "w2_label", "w2_end", 2, [2020, 2021, 2022]),
]
MODELS = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林"]


def fit_preprocess(X_train):
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, stat):
    lower, upper, median, scaler = stat
    return scaler.transform(X.fillna(median).clip(lower, upper, axis=1))


def topk_metrics(years, symbols, y, score, q):
    d = pd.DataFrame({"year": years, "symbol": symbols, "label": y, "score": score})
    hits = 0
    ktot = 0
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


def fold_frame(df, window, label_col, end_col, h, origin):
    """按 origin 与窗口生成本折 train/valid/test 子集。"""
    cutoff = origin - h - 1            # 可用标签年份上限
    val_years = [cutoff - 1, cutoff]   # 最后 2 年做验证
    v0 = val_years[0]
    train_max = v0 - h - 1             # 训练末年的标签结束日须早于验证决策日
    train_years = list(range(TRAIN_START, train_max + 1))
    test_years = [origin]

    sub = df[df[end_col].notna()].copy()  # 仅占位；下面按 label 非空筛
    d = df[df[label_col].notna()].copy()
    split = np.full(len(d), "", dtype=object)
    split[d["year"].isin(train_years).to_numpy()] = "train"
    split[d["year"].isin(val_years).to_numpy()] = "valid"
    split[d["year"].isin(test_years).to_numpy()] = "test"
    d["fold_split"] = split
    d = d[d["fold_split"] != ""].copy()
    return d, train_years, val_years, test_years


def run_fold(df, window, label_col, end_col, h, origin):
    sub, train_years, val_years, test_years = fold_frame(df, window, label_col, end_col, h, origin)
    tr = (sub["fold_split"] == "train").to_numpy()
    va = (sub["fold_split"] == "valid").to_numpy()
    te = (sub["fold_split"] == "test").to_numpy()
    trv = tr | va
    y = sub[label_col].astype(int).to_numpy()

    # 泄露与口径断言
    checks = {}
    if tr.sum() and va.sum():
        max_tr_end = pd.to_datetime(sub.loc[tr, end_col]).max()
        min_va_dt = pd.to_datetime(sub.loc[va, "dt"]).min()
        assert max_tr_end < min_va_dt, f"{window} origin {origin} train->valid 越界: {max_tr_end} >= {min_va_dt}"
        checks["train_max_end"] = str(max_tr_end.date()); checks["valid_min_dt"] = str(min_va_dt.date())
    if va.sum() and te.sum():
        max_va_end = pd.to_datetime(sub.loc[va, end_col]).max()
        min_te_dt = pd.to_datetime(sub.loc[te, "dt"]).min()
        assert max_va_end < min_te_dt, f"{window} origin {origin} valid->test 越界: {max_va_end} >= {min_te_dt}"
        checks["valid_max_end"] = str(max_va_end.date()); checks["test_min_dt"] = str(min_te_dt.date())
    assert sub["disclosure_status"].eq("提前公布").all(), "滚动测试混入非提前公布观测"
    assert checks, "空折"
    checks.update({
        "window": window, "origin": origin,
        "train_years": train_years, "valid_years": val_years, "test_years": test_years,
        "train_n": int(tr.sum()), "train_pos": int(y[tr].sum()),
        "valid_n": int(va.sum()), "valid_pos": int(y[va].sum()),
        "test_n": int(te.sum()), "test_pos": int(y[te].sum()),
    })
    assert checks["train_pos"] > 0 and checks["valid_pos"] > 0 and checks["test_pos"] > 0, f"{window} {origin} 某段无正例"

    # M0 常数 / M1 -ROA（训练集统计）
    X = sub[FEATURES].astype(float)
    stat_tr = fit_preprocess(X[tr])
    med_tr = stat_tr[2]
    scores = {}
    scores["M0_常数分数"] = np.full(len(sub), float(y[tr].mean()))
    scores["M1_-ROA"] = -X["roa"].fillna(med_tr["roa"]).to_numpy()

    # 7 项基础组选 C（训练集拟合/验证集选参）
    Xb = sub[FEATURES_BASE].astype(float)
    stat_b = fit_preprocess(Xb[tr])
    Xb_tr, Xb_va = transform(Xb[tr], stat_b), transform(Xb[va], stat_b)
    best_c, best_c_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xb_tr, y[tr])
        apv = average_precision_score(y[va], clf.predict_proba(Xb_va)[:, 1])
        if apv > best_c_ap:
            best_c_ap, best_c = apv, c
    # LR 9项：选参阶段验证 AP；选参冻结后 train+valid 重拟合
    lr_sel = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    lr_sel.fit(transform(X[tr], stat_tr), y[tr])
    lr_val_ap = average_precision_score(y[va], lr_sel.predict_proba(transform(X[va], stat_tr))[:, 1])
    stat_fit = fit_preprocess(X[trv])
    lr = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    lr.fit(transform(X[trv], stat_fit), y[trv])
    scores["M2_逻辑回归"] = lr.predict_proba(transform(X, stat_fit))[:, 1]

    # RF：训练集选深度；冻结后 train+valid 重拟合
    Xtr_f = X[tr].fillna(med_tr)
    Xva_f = X[va].fillna(med_tr)
    best_d, best_d_ap = None, -np.inf
    for d in DEPTH_GRID:
        rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=d, min_samples_leaf=MIN_LEAF,
                                    random_state=SEED, n_jobs=-1)
        rf.fit(Xtr_f, y[tr])
        apv = average_precision_score(y[va], rf.predict_proba(Xva_f)[:, 1])
        if apv > best_d_ap:
            best_d_ap, best_d = apv, d
    med_fit = X[trv].median()
    rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=best_d, min_samples_leaf=MIN_LEAF,
                                random_state=SEED, n_jobs=-1)
    rf.fit(X[trv].fillna(med_fit), y[trv])
    scores["M3_随机森林"] = rf.predict_proba(X.fillna(med_fit))[:, 1]

    rows = []
    years_te = sub.loc[te, "year"].to_numpy()
    sym_te = sub.loc[te, "symbol"].astype(str).str.zfill(6).to_numpy()
    for name in MODELS:
        s = scores[name]
        st = s[te]
        yt = y[te]
        k, tp, prec, rec, lift = topk_metrics(years_te, sym_te, yt, st, 0.05)
        k2, tp2, prec2, rec2, lift2 = topk_metrics(years_te, sym_te, yt, st, 0.02)
        rows.append({
            "window": window, "origin": origin, "model": name,
            "train_years": f"{train_years[0]}-{train_years[-1]}",
            "valid_years": f"{val_years[0]}-{val_years[-1]}",
            "test_years": f"{test_years[0]}",
            "train_n": int(tr.sum()), "train_pos": int(y[tr].sum()),
            "valid_n": int(va.sum()), "valid_pos": int(y[va].sum()),
            "test_n": int(te.sum()), "test_pos": int(y[te].sum()),
            "C": best_c if name == "M2_逻辑回归" else "",
            "rf_depth": best_d if name == "M3_随机森林" else "",
            "valid_AP_select": round(float(best_c_ap if name == "M2_逻辑回归" else (best_d_ap if name == "M3_随机森林" else np.nan)), 4) if name in ("M2_逻辑回归", "M3_随机森林") else np.nan,
            "test_AP": round(float(average_precision_score(yt, st)), 4),
            "test_AUC": round(float(roc_auc_score(yt, st)), 4),
            "top5_k": int(k), "top5_hits": int(tp), "top5_prec": round(float(prec), 4),
            "top5_rec": round(float(rec), 4), "top5_lift": round(float(lift), 2),
            "top2_k": int(k2), "top2_hits": int(tp2), "top2_prec": round(float(prec2), 4),
            "top2_rec": round(float(rec2), 4),
            "_score_test": st.tolist() if False else None,
        })
        rows[-1]["test_rows"] = [{
            "origin": origin, "symbol": sym, "label": int(lbl), "score": float(sc)
        } for sym, lbl, sc in zip(sym_te, yt, st)] if name == "M2_逻辑回归" else None
    # 保留全部模型测试明细到单独列表，供 pooled 指标
    test_detail = []
    for name in MODELS:
        s = scores[name]
        for sym, lbl, sc in zip(sym_te, y[te], s[te]):
            test_detail.append({"window": window, "origin": origin, "model": name,
                                "symbol": sym, "label": int(lbl), "score": float(sc)})
    for r in rows:
        r.pop("test_rows", None)
        r.pop("_score_test", None)
    return rows, checks, test_detail


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv", dtype={"symbol": str, "first_st_date": str})
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df = df[df["in_main_sample"].astype(bool)].copy()
    df["dt"] = pd.to_datetime(df["dt"])
    for c in ["w1_end", "w2_end"]:
        df[c] = pd.to_datetime(df[c])

    all_rows, all_checks, all_test = [], [], []
    for window, label_col, end_col, h, origins in SCHEMES:
        for origin in origins:
            rows, chk, test_detail = run_fold(df, window, label_col, end_col, h, origin)
            all_rows.extend(rows)
            all_checks.append(chk)
            all_test.extend(test_detail)
            print(f"[{window} origin={origin}] "
                  f"train={chk['train_years'][0]}-{chk['train_years'][-1]}({chk['train_n']}/{chk['train_pos']}) "
                  f"valid={chk['valid_years']}({chk['valid_n']}/{chk['valid_pos']}) "
                  f"test={origin}({chk['test_n']}/{chk['test_pos']})")
    per = pd.DataFrame(all_rows)
    per.to_csv(OUT / "机器学习-lpc-滚动测试_分年.csv", index=False)

    # 汇总：逐年 AP 均值±sd（按模型×窗口）+ pooled 指标（所有 origin 测试行合并）
    detail = pd.DataFrame(all_test)
    summ = []
    for (window, model), g in per.groupby(["window", "model"], sort=False):
        dg = detail[(detail["window"] == window) & (detail["model"] == model)]
        y = dg["label"].to_numpy()
        s = dg["score"].to_numpy()
        k, tp, prec, rec, lift = topk_metrics(dg["origin"].to_numpy(), dg["symbol"].to_numpy(), y, s, 0.05)
        k2, tp2, prec2, rec2, lift2 = topk_metrics(dg["origin"].to_numpy(), dg["symbol"].to_numpy(), y, s, 0.02)
        summ.append({
            "window": window, "model": model, "n_origins": int(g["origin"].nunique()),
            "AP_mean": round(float(g["test_AP"].mean()), 4),
            "AP_sd": round(float(g["test_AP"].std(ddof=1)), 4) if len(g) > 1 else np.nan,
            "AP_min": round(float(g["test_AP"].min()), 4),
            "AP_max": round(float(g["test_AP"].max()), 4),
            "pooled_n": int(len(y)), "pooled_pos": int(y.sum()),
            "pooled_AP": round(float(average_precision_score(y, s)), 4),
            "pooled_AUC": round(float(roc_auc_score(y, s)), 4),
            "pooled_top5_hits": int(tp), "pooled_top5_k": int(k),
            "pooled_top5_prec": round(float(prec), 4), "pooled_top5_rec": round(float(rec), 4),
            "pooled_top5_lift": round(float(lift), 2),
            "pooled_top2_hits": int(tp2), "pooled_top2_k": int(k2),
            "pooled_top2_prec": round(float(prec2), 4), "pooled_top2_rec": round(float(rec2), 4),
        })
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(OUT / "机器学习-lpc-滚动测试_汇总.csv", index=False)
    (OUT / "机器学习-lpc-滚动测试_检查.json").write_text(
        json.dumps({"rules": "strict earlier disclosure; label end strictly before next decision; train+valid refit",
                    "folds": all_checks}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 图：各 origin 测试 AP 折线
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"M0_常数分数": "#7f7f7f", "M1_-ROA": "#bf9000", "M2_逻辑回归": "#1f4e79", "M3_随机森林": "#c0504d"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, window in zip(axes, ["W1", "W2"]):
        gw = per[per["window"] == window]
        for m in MODELS:
            gm = gw[gw["model"] == m].sort_values("origin")
            ax.plot(gm["origin"], gm["test_AP"], marker="o", color=colors[m], label=m.replace("_", " "))
        ax.set_title(f"{window} 滚动测试：各 origin 测试 AP", fontsize=10.5)
        ax.set_xlabel("测试年（评分截面年份 year）")
        ax.set_ylabel("测试集 AP")
        ax.grid(alpha=0.25, linestyle="--")
        ax.set_xticks(sorted(gw["origin"].unique()))
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("图8　滚动时间外测试：严格早于 + 错期间隔 + train+valid 重拟合（v1.4）", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_滚动测试.png", dpi=160)
    plt.close(fig)
    print("\n滚动测试汇总：")
    print(summ_df.to_string(index=False))
    print(f"\n已生成：滚动测试_分年.csv / 汇总.csv / 检查.json / fig8_滚动测试.png")


if __name__ == "__main__":
    main()
