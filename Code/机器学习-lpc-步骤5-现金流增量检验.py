# -*- coding: utf-8 -*-
"""
步骤5：现金流增量检验（H2）【相邻两份年报共同子样本 · 7/9/12 项】

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出）
输出：机器学习-lpc-现金流增量检验.csv

检验 H2：在「相同样本、相同逻辑回归设定」下，加入经营现金流比率能否改善风险排序。

对比三组特征（v1.2 原则）：7 项基础（不含现金流或其变化量）→ 9 项（+2 现金流，主模型）
→ 12 项（+3 变化量，扩展）。
  - 仅在「相邻两份年报可用」的共同子样本上比较：即 12 项特征全部可计算（无缺失、
    无需中位数填补）的观测；同时报告覆盖率（共同子样本 / 该窗口全部有效切分样本）。
  - 正则强度 C 先用 7 项基础组在共同子样本的验证集选定，再固定沿用给 9 项与 12 项组。
  - 主样本 = in_main_sample（沪深主板非金融，已剔 422 家退出名单）。
  - 选参阶段预处理与模型只在训练集拟合；选参冻结后在训练+验证上重拟合（ML1 流程）。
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

FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]  # 7 项基础
FEATURES_CF = ["ocf_ta", "ocf_td"]                                             # 2 项现金流
FEATURES_CHG = ["d_roa", "d_lev", "d_ocf_ta"]                                  # 3 项变化量
FEATURES_9 = FEATURES_BASE + FEATURES_CF                                      # 9 项（主模型）
FEATURES_12 = FEATURES_9 + FEATURES_CHG                                       # 12 项（扩展）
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
    trainval_mask = train_mask | val_mask
    X = sub[features]

    # 选参阶段：预处理与模型都只在训练集拟合；验证集仅评价
    lower, upper, median, scaler = fit_preprocess(X[train_mask])
    Xtr = transform(X[train_mask], lower, upper, median, scaler)
    Xva = transform(X[val_mask], lower, upper, median, scaler)

    if fixed_C is None:
        best_c, best_ap = None, -np.inf
        for c in C_GRID:
            clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(Xtr, y[train_mask])
            ap = average_precision_score(y[val_mask], clf.predict_proba(Xva)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c
        chosen_c = best_c
    else:
        chosen_c = fixed_C

    clf_sel = LogisticRegression(C=chosen_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_sel.fit(Xtr, y[train_mask])
    ap_val = average_precision_score(y[val_mask], clf_sel.predict_proba(Xva)[:, 1])

    # 按 ML1：选参冻结后预处理与模型在训练+验证上重拟合
    lower, upper, median, scaler = fit_preprocess(X[trainval_mask])
    Xfit = transform(X[trainval_mask], lower, upper, median, scaler)
    Xte = transform(X[test_mask], lower, upper, median, scaler)
    clf = LogisticRegression(C=chosen_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(Xfit, y[trainval_mask])
    ap_test = average_precision_score(y[test_mask], clf.predict_proba(Xte)[:, 1])
    return ap_test, ap_val, chosen_c


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv", dtype={"symbol": str})
    df = df[df["in_main_sample"].astype(bool)].copy()
    rows = []
    for window, label_col, split_col, win_name in WINDOWS:
        sub_all = df[(df[split_col].isin(["train", "valid", "test"])) & df[label_col].notna()].copy()
        common_mask = sub_all[FEATURES_12].notna().all(axis=1)
        sub = sub_all[common_mask].copy()
        n_valid = len(sub_all)
        n_common = len(sub)
        coverage = n_common / n_valid if n_valid else np.nan
        cov_split = sub_all.assign(_ok=common_mask).groupby(split_col)["_ok"].mean().round(4).to_dict()
        print(f"\n窗口 {win_name}（{window}）共同子样本：{n_common} / {n_valid} = {coverage:.1%}；"
              f"分切分覆盖率 {cov_split}")

        ap7, ap7_val, c_star = run_group(sub, FEATURES_BASE, label_col, split_col)
        ap9, ap9_val, _ = run_group(sub, FEATURES_9, label_col, split_col, fixed_C=c_star)
        ap12, ap12_val, _ = run_group(sub, FEATURES_12, label_col, split_col, fixed_C=c_star)
        n_test = int((sub[split_col] == "test").sum())
        n_pos = int(sub.loc[sub[split_col] == "test", label_col].sum())

        for grp, ap_val, ap_te in [("基础组(7项)", ap7_val, ap7),
                                   ("基础+现金流(9项,主模型)", ap9_val, ap9),
                                   ("扩展组(12项)", ap12_val, ap12)]:
            rows.append({"window": window, "特征组": grp, "选定C": c_star,
                         "验证集AP": round(ap_val, 4), "测试集AP": round(ap_te, 4),
                         "测试正例数": n_pos, "测试样本数": n_test,
                         "有效切分样本数": n_valid, "共同子样本数": n_common,
                         "共同子样本覆盖率": round(coverage, 4)})

        print(f"  C 固定 = {c_star}（7 项基础组验证集选定）：")
        print(f"  基础组(7项)            AP = {ap7:.4f}")
        print(f"  基础+现金流(9项,主模型) AP = {ap9:.4f}")
        print(f"  扩展组(12项)           AP = {ap12:.4f}")
        print(f"  >>> 现金流增量(9-7) = {ap9 - ap7:+.4f}  "
              f"{'（H2 成立：现金流改善排序）' if ap9 - ap7 > 0 else '（现金流未改善排序）'}")
        print(f"  >>> 变化量增量(12-9) = {ap12 - ap9:+.4f}")

    pd.DataFrame(rows).to_csv(OUT / "机器学习-lpc-现金流增量检验.csv", index=False)
    print(f"\n已生成: {OUT / '机器学习-lpc-现金流增量检验.csv'}")


if __name__ == "__main__":
    main()
