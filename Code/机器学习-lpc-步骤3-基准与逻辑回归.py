# -*- coding: utf-8 -*-
"""
步骤3：规则基线 + 逻辑回归（对接真实建模表）【v1.4 严格早于 + 验证选参后 train+valid 重拟合】

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出）
输出：机器学习-lpc-预测分数.csv（window/split/listed_co_id/symbol/year/dt/label + 四类分数）

口径：
  - 主样本 = in_main_sample（沪深主板非金融，且不在 422 家退出名单；按年板块/行业）
  - B0-c 随机：随机打分（下限参照，兼作评价代码自检，AP 应≈正例率）
  - B0-a 净资产为负：lev > 1 记 1（等价净资产<0，财务类 ST 直接触发条件）
  - B0-b 资产负债率：按 lev 降序（经典困境先行指标）
  - 主模型：L2 逻辑回归，9 项特征（7 基础 + 2 现金流）；
    C ∈ {0.1, 1, 10} 先用 7 项基础组在验证集按 AP 选定，再固定沿用给 9 项主模型。
      选参阶段（仅训练集拟合预处理+拟合模型、验证集选参）；选定后按 ML1 在训练+验证上
重拟合预处理与模型，再对测试集评价（temporally clean；不触碰测试集）。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

OUT = Path(__file__).resolve().parent
SEED = 42
C_GRID = [0.1, 1.0, 10.0]

FEATURES_BASE = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",   # 7 项基础
]
FEATURES = FEATURES_BASE + [
    "ocf_ta", "ocf_td",                                            # 2 项现金流（主模型 9 项）
]

WINDOWS = [("W1", "w1_label", "w1_split"), ("W2", "w2_label", "w2_split")]


def fit_preprocess(X_train):
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, lower, upper, median, scaler):
    return scaler.transform(X.fillna(median).clip(lower, upper, axis=1))


def select_c(sub, label_col, split_col):
    """用 7 项基础组在验证集选 C（同一窗口各特征组沿用同一 C）。"""
    y = sub[label_col].astype(int)
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    Xb = sub[FEATURES_BASE].astype(float)
    lo, hi, med, sc = fit_preprocess(Xb[tr])
    Xtr_s = transform(Xb[tr], lo, hi, med, sc)
    Xva_s = transform(Xb[va], lo, hi, med, sc)
    best_c, best_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xtr_s, y[tr])
        ap = average_precision_score(y[va], clf.predict_proba(Xva_s)[:, 1])
        if ap > best_ap:
            best_ap, best_c = ap, c
    return best_c, best_ap


def run_window(df, window, label_col, split_col):
    sub = df[(df[split_col].isin(["train", "valid", "test"])) & df[label_col].notna()].copy()
    y = sub[label_col].astype(int)

    # 1) 7 项基础组在验证集选 C，固定沿用
    best_c, best_base_ap = select_c(sub, label_col, split_col)
    print(f"  [{window}] 7 项基础组选定 C={best_c}（验证集 AP={best_base_ap:.4f}）")

    # 2) 9 项主模型：先训练集拟合、验证集评价（选参信息）；随后 train+valid 重拟合
    X = sub[FEATURES].astype(float)
    train_mask = sub[split_col] == "train"
    val_mask = sub[split_col] == "valid"
    trainval_mask = train_mask | val_mask
    lower, upper, median, scaler = fit_preprocess(X[train_mask])
    Xtr = transform(X[train_mask], lower, upper, median, scaler)
    Xva = transform(X[val_mask], lower, upper, median, scaler)

    clf_sel = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_sel.fit(Xtr, y[train_mask])
    ap_val = average_precision_score(y[val_mask], clf_sel.predict_proba(Xva)[:, 1])

    # 按 ML1 课件：选参冻结后合并 train+valid 重拟合预处理与模型
    lower, upper, median, scaler = fit_preprocess(X[trainval_mask])
    Xfit = transform(X[trainval_mask], lower, upper, median, scaler)
    Xall = transform(X, lower, upper, median, scaler)
    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(Xfit, y[trainval_mask])
    print(f"  [{window}] 9 项主模型 固定 C={best_c}，验证集 AP={ap_val:.4f}（选参后 train+valid 重拟合）")

    # 规则基线（不需训练）
    score_b0c = np.random.RandomState(SEED).rand(len(sub))
    score_b0a = (sub["lev"] > 1).astype(float).fillna(0.0).to_numpy()
    score_b0b = sub["lev"].fillna(0.0).to_numpy()
    score_lr = clf.predict_proba(Xall)[:, 1]

    out = pd.DataFrame({
        "window": window,
        "split": sub[split_col].to_numpy(),
        "listed_co_id": sub["listed_co_id"].to_numpy(),
        "symbol": sub["symbol"].astype(str).str.zfill(6).to_numpy(),
        "year": sub["year"].to_numpy(),
        "dt": sub["dt"].to_numpy(),
        "label": y.to_numpy(),
        "score_b0c": score_b0c,
        "score_b0a": score_b0a,
        "score_b0b": score_b0b,
        "score_lr": score_lr,
    })
    return out


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv", dtype={"symbol": str})
    df["symbol"] = df["symbol"].str.zfill(6)
    df = df[df["in_main_sample"].astype(bool)].copy()
    print(f"主样本（沪深主板非金融，剔 422 家退出名单）: {len(df)} 行 / {df['listed_co_id'].nunique()} 主体")
    results = [run_window(df, w, l, s) for w, l, s in WINDOWS]
    pred = pd.concat(results, ignore_index=True)
    pred.to_csv(OUT / "机器学习-lpc-预测分数.csv", index=False)
    print(f"已生成预测分数: {OUT / '机器学习-lpc-预测分数.csv'}")
    print("字段: window / split / listed_co_id / symbol / year / dt / label / "
          "score_b0c(随机) / score_b0a(净资产为负) / score_b0b(资产负债率) / score_lr(逻辑回归)")


if __name__ == "__main__":
    main()
