# -*- coding: utf-8 -*-
"""
机器学习-lpc-步骤5-现金流增量检验.py
====================================
检验 H2：在「相同样本、相同逻辑回归设定」下，加入经营现金流比率能否改善风险排序。

对比两组特征：
  基础组        : 7 项基础指标
  基础+现金流组 : 7 项基础 + 2 项现金流（ocf_ta = 经营现金流/总资产，ocf_td = 经营现金流/总负债）

关键设计（与研究口径约定一致）：
  - 正则强度 C 先用「基础组」在验证集选定，再固定沿用给「基础+现金流组」，
    保证两组差别只来自现金流指标，而非调参不同。
  - 预处理（缩尾 / 中位数填补 / 标准化）各自在训练集拟合。

输出：机器学习-lpc-现金流增量检验.csv + 控制台对照表。

运行：
    python 机器学习-lpc-步骤5-现金流增量检验.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-示例数据_带标签.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-现金流增量检验.csv")

SEED = 42
C_GRID = [0.1, 1.0, 10.0]

FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES_CF = ["ocf_ta", "ocf_td"]
FEATURES_BASE_CF = FEATURES_BASE + FEATURES_CF


def fit_preprocess(X_train):
    """在训练集上拟合预处理参数（缩尾界限 / 中位数 / 标准化）。"""
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, lower, upper, median, scaler):
    """用训练集拟合的参数对任意数据做同样预处理。"""
    X = X.fillna(median).clip(lower, upper, axis=1)
    return scaler.transform(X)


def run_group(sub, features, split_col, label_col, fixed_C=None):
    """
    对一组特征做逻辑回归，返回 (test集AP, 验证集AP, 选定的C)。
    若 fixed_C 为 None，则在验证集上按 AP 从 C_GRID 选优；否则用 fixed_C。
    """
    y = sub[label_col].astype(int)
    train_mask = sub[split_col] == "train"
    val_mask = sub[split_col] == "val"
    test_mask = sub[split_col] == "test"

    X = sub[features]
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    lower, upper, median, scaler = fit_preprocess(X_train)
    Xtr = transform(X_train, lower, upper, median, scaler)
    Xva = transform(X_val, lower, upper, median, scaler)
    Xte = transform(X_test, lower, upper, median, scaler)

    if fixed_C is None:
        best_c, best_ap = None, -np.inf
        for c in C_GRID:
            clf = LogisticRegression(penalty="l2", C=c, solver="lbfgs",
                                     max_iter=2000, random_state=SEED)
            clf.fit(Xtr, y_train)
            ap = average_precision_score(y_val, clf.predict_proba(Xva)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c
        chosen_c = best_c
    else:
        chosen_c = fixed_C

    clf = LogisticRegression(penalty="l2", C=chosen_c, solver="lbfgs",
                             max_iter=2000, random_state=SEED)
    clf.fit(Xtr, y_train)
    ap_test = average_precision_score(y_test, clf.predict_proba(Xte)[:, 1])
    ap_val = average_precision_score(y_val, clf.predict_proba(Xva)[:, 1])
    return ap_test, ap_val, chosen_c


def main():
    df = pd.read_csv(IN_CSV, dtype={"symbol": str})

    rows = []
    for window in ["1y", "2y"]:
        split_col = f"split_{window}"
        label_col = f"label_{window}"
        # 相同样本（同一批公司年度），只保留有切分标签且标签非 NaN 的观测
        sub = df[(df[split_col].isin(["train", "val", "test"])) & df[label_col].notna()].copy()

        # 基础组：验证集选 C
        ap_base, ap_base_val, c_star = run_group(sub, FEATURES_BASE, split_col, label_col)
        # 基础+现金流组：固定 C*（与基础组相同设定）
        ap_basecf, ap_basecf_val, _ = run_group(sub, FEATURES_BASE_CF, split_col, label_col, fixed_C=c_star)

        diff = ap_basecf - ap_base
        n_test = int((sub[split_col] == "test").sum())
        n_pos_test = int(sub.loc[sub[split_col] == "test", label_col].sum())

        rows.append({
            "window": window,
            "特征组": "基础组(7项)",
            "选定C": c_star,
            "验证集AP": round(ap_base_val, 4),
            "测试集AP": round(ap_base, 4),
            "测试正例数": n_pos_test,
            "测试样本数": n_test,
        })
        rows.append({
            "window": window,
            "特征组": "基础+现金流(9项)",
            "选定C": c_star,
            "验证集AP": round(ap_basecf_val, 4),
            "测试集AP": round(ap_basecf, 4),
            "测试正例数": n_pos_test,
            "测试样本数": n_test,
        })
        win_name = "未来一年" if window == "1y" else "满一年"
        print(f"\n窗口 {win_name}（C 固定 = {c_star}）：")
        print(f"  基础组        AP = {ap_base:.4f}")
        print(f"  基础+现金流组  AP = {ap_basecf:.4f}")
        print(f"  >>> 现金流增量 = {diff:+.4f}  {'（H2 成立：现金流改善排序）' if diff > 0 else '（现金流未改善排序）'}")

    report = pd.DataFrame(rows)
    report.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n已生成：{OUT_CSV}")


if __name__ == "__main__":
    main()
