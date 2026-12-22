# -*- coding: utf-8 -*-
"""
步骤7：四模型对比 + 宽口径测试预测表（含第二窗条件分析）【v1.4 严格早于 + 7项选C + train+valid 重拟合】

四个主模型（严格对齐方案「常数分数 / 单指标 / 逻辑回归 / 随机森林」）：
  M0 常数分数   训练集正例率作常数。无信息下界，AP 理论值 = 正例率。
  M1 -ROA      资产收益率取反（单指标基准，越负越危险）。缺失用训练集中位数填补。
  M2 逻辑回归   L2 正则，9 项特征（7 基础 + 2 现金流）；C ∈ {0.1, 1, 10} 先用
                7 项基础组在验证集按 AP 选定，再固定沿用给 9 项主模型。
  M3 随机森林   200 棵树，min_samples_leaf=20，max_depth ∈ {3, 5}，验证集 AP 选优
                （与步骤6 超参数完全一致；对照，不作主模型）。

附加基线（仅进入名额比较/预测宽表，不计入四模型主表）：
  B0-a 净资产为负（lev > 1，财务类 ST 直接触发条件）
  B0-b 资产负债率（lev 降序）

口径：
  - 主样本 = in_main_sample（沪深主板非金融，已剔 422 家退出名单；按年板块/行业）。
  - v1.4 严格早于口径：仅提前公布进入主口径标签；固定切分为严格错期版本。
  - 选参阶段（训练集拟合、验证集选参）；冻结后在 train+valid 上重拟合后再评价测试集（ML1 流程）。
  - 主口径：W1 / W2 主分析（W2 首年已 ST 记 0）。
  - 条件分析：W2 条件分母（D1 时仍上市且尚未首次 ST；剔除首年已 ST 与 D1 前退市）。
  - 预测宽表含「口径」列：主口径 / 条件分析；同分按证券代码升序。

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出）
输出：
  机器学习-lpc-四模型对比.csv                 主口径 train / valid / test 的 AP、ROC-AUC、正例率
  机器学习-lpc-四模型对比_W2条件分析.csv       W2 条件分析的三段性能
  机器学习-lpc-宽口径测试预测.csv              测试集全量（窗口/口径/模型/公司/代码/截面/标签/分数/
                                               截面内排名/名额预警标记/首次戴帽公告日）
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
SEED = 42
C_GRID = [0.1, 1.0, 10.0]
DEPTH_GRID = [3, 5]
N_TREES = 200
MIN_LEAF = 20
QUOTAS = [0.02, 0.05, 0.10]

FEATURES_BASE = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",   # 7 项基础
]
FEATURES = FEATURES_BASE + [
    "ocf_ta", "ocf_td",                                            # 2 项现金流（主模型 9 项）
]

# (window, 口径, label_col, split_col)
WINDOWS = [
    ("W1", "主口径", "w1_label", "w1_split"),
    ("W2", "主口径", "w2_label", "w2_split"),
    ("W2", "条件分析", "w2_label_excl", "w2_split"),
]
MAIN_MODELS = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林"]


# ---------------------------------------------------------------- 预处理

def fit_preprocess(X_train, base_feats=None):
    """缩尾 1%/99% + 中位数填补 + 标准化，全部只在训练集拟合。"""
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, lower, upper, median, scaler):
    return scaler.transform(X.fillna(median).clip(lower, upper, axis=1))


def select_c_base(sub, label_col, split_col, y, tr, va):
    """7 项基础组在验证集选 C。"""
    Xb = sub[FEATURES_BASE].astype(float)
    Xb_tr = Xb[tr]
    lo, hi, med, sc = fit_preprocess(Xb_tr)
    Xtr_s = transform(Xb_tr, lo, hi, med, sc)
    Xva_s = transform(Xb[va], lo, hi, med, sc)
    best_c, best_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xtr_s, y[tr])
        ap = average_precision_score(y[va], clf.predict_proba(Xva_s)[:, 1])
        print(f"  [7项基础选C] C={c:>4} 验证集 AP={ap:.4f}")
        if ap > best_ap:
            best_ap, best_c = ap, c
    return best_c, best_ap


# ---------------------------------------------------------------- 单窗口建模

def run_window(df, window, scheme, label_col, split_col):
    """在一个窗口/口径上训练全部模型，返回宽表切片与模型性能行。"""
    mask = df[split_col].isin(["train", "valid", "test"]) & df[label_col].notna()
    sub = df[mask].copy()
    y = sub[label_col].astype(int).to_numpy()
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()

    # ---- 7 项基础组选 C，固定给 9 项主模型 ----
    best_c, base_val_ap = select_c_base(sub, label_col, split_col, y, tr, va)
    print(f"  [{window}/{scheme}] 7 项基础组选定 C={best_c}（验证集 AP={base_val_ap:.4f}）")

    # ---- 选参阶段（仅训练集拟合）：9 项主模型、M1 基准 ----
    X = sub[FEATURES].astype(float)
    Xtr = X[tr]
    trv = tr | va
    lower, upper, median, scaler = fit_preprocess(Xtr)
    Xtr_s = transform(Xtr, lower, upper, median, scaler)
    Xva_s = transform(X[va], lower, upper, median, scaler)
    ytr, yva = y[tr], y[va]

    scores = {}

    # ---- M0 常数分数：无信息下界 ----
    base_rate = float(ytr.mean())
    scores["M0_常数分数"] = np.full(len(sub), base_rate)
    print(f"  [{window}/{scheme}] M0 常数分数 = 训练集正例率 {base_rate:.4f}")

    # ---- M1 -ROA：单指标基准 ----
    scores["M1_-ROA"] = -X["roa"].fillna(median["roa"]).to_numpy()

    # ---- M2 逻辑回归：固定 7 项选定的 C；选参冻结后在 train+valid 重拟合 ----
    clf_sel = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_sel.fit(Xtr_s, ytr)
    val_ap9 = average_precision_score(yva, clf_sel.predict_proba(Xva_s)[:, 1])
    lower2, upper2, median2, scaler2 = fit_preprocess(X[trv])
    Xall_s2 = transform(X, lower2, upper2, median2, scaler2)
    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(transform(X[trv], lower2, upper2, median2, scaler2), y[trv])
    scores["M2_逻辑回归"] = clf.predict_proba(Xall_s2)[:, 1]
    print(f"  [{window}/{scheme}] M2 9项主模型 固定 C={best_c}（验证集 AP={val_ap9:.4f}，train+valid 重拟合）")

    # ---- M3 随机森林：验证集 AP 选 max_depth；选参冻结后在 train+valid 重拟合 ----
    Xtr_f = Xtr.fillna(median)
    Xva_f = X[va].fillna(median)
    best_d, best_rf_ap = None, -np.inf
    for d in DEPTH_GRID:
        rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=d,
                                    min_samples_leaf=MIN_LEAF,
                                    random_state=SEED, n_jobs=-1)
        rf.fit(Xtr_f, ytr)
        ap = average_precision_score(yva, rf.predict_proba(Xva_f)[:, 1])
        print(f"  [{window}/{scheme}] M3 RF max_depth={d} 验证集 AP={ap:.4f}")
        if ap > best_rf_ap:
            best_rf_ap, best_d = ap, d
    med2 = X[trv].median()
    rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=best_d,
                                min_samples_leaf=MIN_LEAF,
                                random_state=SEED, n_jobs=-1)
    rf.fit(X[trv].fillna(med2), y[trv])
    scores["M3_随机森林"] = rf.predict_proba(X.fillna(med2))[:, 1]
    print(f"  [{window}/{scheme}] M3 选定 max_depth={best_d}（验证集 AP={best_rf_ap:.4f}，train+valid 重拟合）")

    # ---- 附加基线 ----
    scores["B0a_净资产为负"] = (sub["lev"] > 1).to_numpy(dtype=float)
    scores["B0b_资产负债率"] = sub["lev"].fillna(0.0).to_numpy()

    # ---- 各模型 × 各切分的性能 ----
    perf_rows = []
    for name, sc in scores.items():
        for sp, m in (("train", tr), ("valid", va), ("test", te)):
            yy, ss = y[m], sc[m]
            if len(np.unique(yy)) < 2:
                ap, auc = np.nan, np.nan
            else:
                ap = average_precision_score(yy, ss)
                auc = roc_auc_score(yy, ss)
            perf_rows.append({
                "window": window, "口径": scheme, "model": name, "split": sp,
                "is_main_model": int(name in MAIN_MODELS),
                "n": int(m.sum()), "pos": int(yy.sum()),
                "prevalence": round(float(yy.mean()), 4) if len(yy) else np.nan,
                "AP": round(float(ap), 4) if not np.isnan(ap) else np.nan,
                "ROC_AUC": round(float(auc), 4) if not np.isnan(auc) else np.nan,
            })

    # ---- 宽表切片（含口径列） ----
    frames = []
    for name, sc in scores.items():
        frames.append(pd.DataFrame({
            "window": window,
            "口径": scheme,
            "model": name,
            "split": sub[split_col].to_numpy(),
            "listed_co_id": sub["listed_co_id"].to_numpy(),
            "symbol": sub["symbol"].astype(str).str.zfill(6).to_numpy(),
            "short_name": sub["short_name"].to_numpy(),
            "year": sub["year"].to_numpy(),
            "dt": sub["dt"].to_numpy(),
            "label": y,
            "score": sc,
            "first_st_date": sub["first_st_date"].to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True), perf_rows


# ---------------------------------------------------------------- 入口

def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv",
                     dtype={"symbol": str, "first_st_date": str})
    df["symbol"] = df["symbol"].str.zfill(6)
    df = df[df["in_main_sample"].astype(bool)].copy()
    print(f"带标签建模表（主样本：沪深主板非金融，剔 422 家退出名单）: {len(df)} 行 / "
          f"{df['listed_co_id'].nunique()} 主体")

    wides, perfs = [], []
    for window, scheme, label_col, split_col in WINDOWS:
        print(f"\n===== {window} {scheme} =====")
        wide_w, perf_w = run_window(df, window, scheme, label_col, split_col)
        wides.append(wide_w)
        perfs.extend(perf_w)

    wide = pd.concat(wides, ignore_index=True)
    perf = pd.DataFrame(perfs)

    # ---- 测试集宽口径预测：截面内排名与名额预警标记（同分按证券代码升序） ----
    test = wide[wide["split"] == "test"].copy()
    test = test.sort_values(
        ["window", "口径", "model", "year", "score", "symbol"],
        ascending=[True, True, True, True, False, True], kind="stable")
    grp = test.groupby(["window", "口径", "model", "year"], sort=False)
    test["rank_in_year"] = grp.cumcount() + 1
    test["n_in_year"] = grp["score"].transform("size")
    for q in QUOTAS:
        k = np.ceil(test["n_in_year"] * q).astype(int)
        test[f"flag_{int(q * 100)}pct"] = (test["rank_in_year"] <= k).astype(int)

    cols = ["window", "口径", "model", "listed_co_id", "symbol", "short_name",
            "year", "dt", "label", "score", "rank_in_year", "n_in_year",
            "flag_2pct", "flag_5pct", "flag_10pct", "first_st_date"]
    test = test[cols].sort_values(
        ["window", "口径", "model", "year", "rank_in_year"]).reset_index(drop=True)

    wide_path = OUT / "机器学习-lpc-宽口径测试预测.csv"
    perf_path = OUT / "机器学习-lpc-四模型对比.csv"
    perf_cond_path = OUT / "机器学习-lpc-四模型对比_W2条件分析.csv"
    test.to_csv(wide_path, index=False)
    perf[perf["口径"] == "主口径"].to_csv(perf_path, index=False)
    perf[perf["口径"] == "条件分析"].to_csv(perf_cond_path, index=False)

    # ---- 控制台摘要 ----
    print(f"\n{'=' * 72}")
    print("四模型测试集对比（主口径）")
    print("=" * 72)
    t = perf[(perf["split"] == "test") & (perf["口径"] == "主口径") & (perf["is_main_model"] == 1)]
    for window in ["W1", "W2"]:
        r = t[t["window"] == window]
        if r.empty:
            continue
        pos, n = int(r.iloc[0]["pos"]), int(r.iloc[0]["n"])
        print(f"\n{window}：正例 {pos} / 样本 {n}（正例率 {pos / n * 100:.2f}%）")
        print(f"  {'模型':<14}{'AP':<9}{'ROC-AUC':<10}{'相对常数倍数'}")
        base_ap = r[r["model"] == "M0_常数分数"].iloc[0]["AP"]
        for _, row in r.iterrows():
            ratio = f"{row['AP'] / base_ap:.1f}×" if base_ap else "—"
            print(f"  {row['model']:<14}{row['AP']:<9.4f}"
                  f"{(row['ROC_AUC'] if not pd.isna(row['ROC_AUC']) else float('nan')):<10.4f}{ratio}")

    tc = perf[(perf["split"] == "test") & (perf["口径"] == "条件分析") & (perf["is_main_model"] == 1)]
    if len(tc):
        pos, n = int(tc.iloc[0]["pos"]), int(tc.iloc[0]["n"])
        print(f"\nW2 条件分析测试集：正例 {pos} / 样本 {n}（正例率 {pos / n * 100:.2f}%）")
        print(tc[["model", "AP", "ROC_AUC"]].to_string(index=False))

    print(f"\n宽口径测试预测: {wide_path}")
    print(f"  {len(test)} 行；窗口/口径组合: {test.groupby(['window', '口径']).size().to_dict()}")
    print(f"  模型: {', '.join(test['model'].unique())}")
    print(f"  字段: {', '.join(cols)}")
    print(f"四模型对比: {perf_path}（主口径 {int((perf['口径'] == '主口径').sum())} 行）；"
          f"W2条件分析: {perf_cond_path}（{len(tc)} 行）")


if __name__ == "__main__":
    main()
