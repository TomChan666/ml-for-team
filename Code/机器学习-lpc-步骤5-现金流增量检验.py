# -*- coding: utf-8 -*-
"""
步骤5：现金流增量检验（H2）

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出）
输出：机器学习-lpc-现金流增量检验.csv

检验 H2：在「相同样本、相同逻辑回归设定」下，加入经营现金流比率能否改善风险排序。

对比两组特征：
  基础组        : 7 项基础 + 3 项变化量（10 项，不含现金流）
  基础+现金流组 : 7 项基础 + 3 项变化量 + 2 项现金流（12 项）

关键设计：
  - 正则强度 C 先用「基础组」在验证集选定，再固定沿用给「基础+现金流组」，
    保证两组差别只来自现金流指标，而非调参不同。
  - 预处理（缩尾 / 中位数填补 / 标准化）各自在训练集拟合。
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

FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
                 "d_roa", "d_lev", "d_ocf_ta"]          # 10 项（不含现金流）
FEATURES_CF = ["ocf_ta", "ocf_td"]                       # 2 项现金流
FEATURES_BASE_CF = FEATURES_BASE + FEATURES_CF           # 12 项（全部）
WINDOWS = [("W1", "w1_label", "w1_split", "未来一年"), ("W2", "w2_label", "w2_split", "满一年")]


def fit_preprocess(X_train):
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, lower, upper, median, scaler):
    return scaler.transform(X.fillna(median).clip(lower, upper, axis=1))


def run_group(sub, features, label_col, split_col, fixed_C=None):
    y = sub[label_col].astype(int)
    train_mask = sub[split_col] == "train"
    val_mask = sub[split_col] == "valid"
    test_mask = sub[split_col] == "test"
    X = sub[features]
    lower, upper, median, scaler = fit_preprocess(X[train_mask])
    Xtr = transform(X[train_mask], lower, upper, median, scaler)
    Xva = transform(X[val_mask], lower, upper, median, scaler)
    Xte = transform(X[test_mask], lower, upper, median, scaler)
    ytr, yva, yte = y[train_mask], y[val_mask], y[test_mask]

    if fixed_C is None:
        best_c, best_ap = None, -np.inf
        for c in C_GRID:
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(Xtr, ytr)
            ap = average_precision_score(yva, clf.predict_proba(Xva)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c
        chosen_c = best_c
    else:
        chosen_c = fixed_C

    clf = LogisticRegression(C=chosen_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(Xtr, ytr)
    ap_test = average_precision_score(yte, clf.predict_proba(Xte)[:, 1])
    ap_val = average_precision_score(yva, clf.predict_proba(Xva)[:, 1])
    return ap_test, ap_val, chosen_c


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv")
    rows = []
    for window, label_col, split_col, win_name in WINDOWS:
        sub = df[(df[split_col].isin(["train", "valid", "test"])) & df[label_col].notna()].copy()
        ap_base, ap_base_val, c_star = run_group(sub, FEATURES_BASE, label_col, split_col)
        ap_cf, ap_cf_val, _ = run_group(sub, FEATURES_BASE_CF, label_col, split_col, fixed_C=c_star)
        diff = ap_cf - ap_base
        n_test = int((sub[split_col] == "test").sum())
        n_pos = int(sub.loc[sub[split_col] == "test", label_col].sum())

        rows.append({"window": window, "特征组": "基础组(10项)", "选定C": c_star,
                     "验证集AP": round(ap_base_val, 4), "测试集AP": round(ap_base, 4),
                     "测试正例数": n_pos, "测试样本数": n_test})
        rows.append({"window": window, "特征组": "基础+现金流(12项)", "选定C": c_star,
                     "验证集AP": round(ap_cf_val, 4), "测试集AP": round(ap_cf, 4),
                     "测试正例数": n_pos, "测试样本数": n_test})

        print(f"\n窗口 {win_name}（{window}）C 固定 = {c_star}：")
        print(f"  基础组(10项)      AP = {ap_base:.4f}")
        print(f"  基础+现金流(12项)  AP = {ap_cf:.4f}")
        print(f"  >>> 现金流增量 = {diff:+.4f}  "
              f"{'（H2 成立：现金流改善排序）' if diff > 0 else '（现金流未改善排序）'}")

    pd.DataFrame(rows).to_csv(OUT / "机器学习-lpc-现金流增量检验.csv", index=False)
    print(f"\n已生成: {OUT / '机器学习-lpc-现金流增量检验.csv'}")


if __name__ == "__main__":
    main()
