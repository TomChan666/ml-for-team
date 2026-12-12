# -*- coding: utf-8 -*-
"""
步骤3：规则基线 + 逻辑回归（对接真实建模表）

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出）
输出：机器学习-lpc-预测分数.csv（window/split/listed_co_id/year/dt/label + 四类分数）

按 docs/研究口径约定_v1.1.md 第⑩条：
  - B0-c 随机：随机打分（下限参照，兼作评价代码自检，AP 应≈正例率）
  - B0-a 净资产为负：lev > 1 记 1（等价净资产<0，财务类 ST 直接触发条件）
  - B0-b 资产负债率：按 lev 降序（经典困境先行指标）
  - 主模型：L2 逻辑回归，C ∈ {0.1, 1, 10} 验证集按 AP 选优

预处理（缩尾 1%/99% / 中位数填补 / 标准化）只在训练集拟合，再套用到验证/测试集。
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

FEATURES = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",   # 7 项基础
    "ocf_ta", "ocf_td",                                            # 2 项现金流
    "d_roa", "d_lev", "d_ocf_ta",                                  # 3 项变化量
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


def run_window(df, window, label_col, split_col):
    sub = df[(df[split_col].isin(["train", "valid", "test"])) & df[label_col].notna()].copy()
    X = sub[FEATURES].astype(float)
    y = sub[label_col].astype(int)

    train_mask = sub[split_col] == "train"
    val_mask = sub[split_col] == "valid"
    test_mask = sub[split_col] == "test"
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    # 预处理（只在训练集拟合）
    lower, upper, median, scaler = fit_preprocess(X_train)
    Xtr = transform(X_train, lower, upper, median, scaler)
    Xva = transform(X_val, lower, upper, median, scaler)

    # 逻辑回归：验证集按 AP 选 C
    best_c, best_ap, best_clf = None, -np.inf, None
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xtr, y_train)
        ap = average_precision_score(y_val, clf.predict_proba(Xva)[:, 1])
        print(f"  [{window}] C={c:>4} 验证集 AP={ap:.4f}")
        if ap > best_ap:
            best_ap, best_c, best_clf = ap, c, clf

    # 规则基线（不需训练）
    score_b0c = np.random.RandomState(SEED).rand(len(sub))                 # 随机
    score_b0a = (sub["lev"] > 1).astype(float).fillna(0.0).to_numpy()      # 净资产为负（lev>1）
    score_b0b = sub["lev"].fillna(0.0).to_numpy()                          # 资产负债率
    score_lr = best_clf.predict_proba(transform(X, lower, upper, median, scaler))[:, 1]

    out = pd.DataFrame({
        "window": window,
        "split": sub[split_col].to_numpy(),
        "listed_co_id": sub["listed_co_id"].to_numpy(),
        "year": sub["year"].to_numpy(),
        "dt": sub["dt"].to_numpy(),
        "label": y.to_numpy(),
        "score_b0c": score_b0c,
        "score_b0a": score_b0a,
        "score_b0b": score_b0b,
        "score_lr": score_lr,
    })
    print(f"  [{window}] 选定 C={best_c}，验证集 AP={best_ap:.4f}\n")
    return out


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv")
    results = [run_window(df, w, l, s) for w, l, s in WINDOWS]
    pred = pd.concat(results, ignore_index=True)
    pred.to_csv(OUT / "机器学习-lpc-预测分数.csv", index=False)
    print(f"已生成预测分数: {OUT / '机器学习-lpc-预测分数.csv'}")
    print("字段: window / split / listed_co_id / year / dt / label / "
          "score_b0c(随机) / score_b0a(净资产为负) / score_b0b(资产负债率) / score_lr(逻辑回归)")


if __name__ == "__main__":
    main()
