# -*- coding: utf-8 -*-
"""
机器学习-lpc-步骤3-基准与逻辑回归.py
====================================
读入步骤2的带标签数据，训练并生成三种「风险分数」：
  1. 常数基准  ：所有样本同分 = 训练期事件率（无区分能力，作为下界参照）；
  2. 单指标基准：-ROA（资产收益率取反，ROA 越低分数越高）；
  3. 逻辑回归  ：L2 正则，在验证集按平均精确率(AP)从 C = {0.1, 1, 10} 中选最优。

预处理（缩尾 / 中位数填补 / 标准化）只在训练集拟合，再套用到验证与测试集，防信息泄露。
对「未来一年」和「满一年」两个窗口分别训练。

输出：机器学习-lpc-预测分数.csv（含窗口、切分、样本标识、标签与三类分数）。

运行：
    python 机器学习-lpc-步骤3-基准与逻辑回归.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-示例数据_带标签.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-预测分数.csv")

SEED = 42
C_GRID = [0.1, 1.0, 10.0]

FEATURES = [
    # 7 项基础指标
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
    # 2 项现金流增量
    "ocf_ta", "ocf_td",
    # 3 项变化量
    "d_roa", "d_lev", "d_ocf_ta",
]


def fit_preprocess(X_train):
    """在训练集上拟合预处理参数（缩尾界限 / 中位数 / 标准化），返回可复用的参数。"""
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, lower, upper, median, scaler):
    """用训练集拟合的参数对任意数据做同样的预处理。"""
    X = X.fillna(median).clip(lower, upper, axis=1)
    return scaler.transform(X)


def run_window(df, window):
    """
    对单个窗口（1y 或 2y）做训练 + 基准 + 逻辑回归，返回该窗口的预测结果表。
    """
    split_col = f"split_{window}"
    label_col = f"label_{window}"

    # 只保留有切分标签且非左删失（标签非 NaN）的样本
    sub = df[(df[split_col].isin(["train", "val", "test"])) & df[label_col].notna()].copy()
    X = sub[FEATURES]
    y = sub[label_col].astype(int)

    train_mask = sub[split_col] == "train"
    val_mask = sub[split_col] == "val"
    test_mask = sub[split_col] == "test"

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # 预处理（只在训练集拟合）
    lower, upper, median, scaler = fit_preprocess(X_train)
    Xtr = transform(X_train, lower, upper, median, scaler)
    Xva = transform(X_val, lower, upper, median, scaler)
    Xte = transform(X_test, lower, upper, median, scaler)

    # 1) 常数基准 = 训练期事件率
    const_score = y_train.mean()

    # 2) 单指标基准 = -ROA
    roa_neg = (-X["roa"]).to_numpy()

    # 3) 逻辑回归：验证集按 AP 选 C
    best_c, best_ap = None, -np.inf
    best_clf = None
    for c in C_GRID:
        clf = LogisticRegression(penalty="l2", C=c, solver="lbfgs",
                                 max_iter=2000, random_state=SEED)
        clf.fit(Xtr, y_train)
        ap = average_precision_score(y_val, clf.predict_proba(Xva)[:, 1])
        print(f"  [窗口 {window}] C={c:>4}  验证集 AP = {ap:.4f}")
        if ap > best_ap:
            best_ap, best_c, best_clf = ap, c, clf

    # 用选定的 C 生成所有样本的逻辑回归分数
    lr_score_all = best_clf.predict_proba(transform(X, lower, upper, median, scaler))[:, 1]

    out = pd.DataFrame({
        "window": window,
        "split": sub[split_col].to_numpy(),
        "listed_co_id": sub["listed_co_id"].to_numpy(),
        "dt": sub["dt"].to_numpy(),
        "label": y.to_numpy(),
        "score_const": const_score,
        "score_roa": roa_neg,
        "score_lr": lr_score_all,
    })
    print(f"  [窗口 {window}] 选定 C = {best_c}，验证集 AP = {best_ap:.4f}\n")
    return out


def main():
    df = pd.read_csv(IN_CSV, dtype={"symbol": str})

    results = []
    for window in ["1y", "2y"]:
        results.append(run_window(df, window))

    pred = pd.concat(results, ignore_index=True)
    pred.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已生成预测分数：{OUT_CSV}")
    print(f"字段：window / split / listed_co_id / dt / label / score_const / score_roa / score_lr")


if __name__ == "__main__":
    main()
