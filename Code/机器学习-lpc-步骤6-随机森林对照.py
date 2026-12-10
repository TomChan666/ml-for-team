# -*- coding: utf-8 -*-
"""
机器学习-lpc-步骤6-随机森林对照.py
==================================
比较逻辑回归与随机森林的排序能力，回答「随机森林是否有增益」。

随机森林设定（与研究口径约定一致）：
  - n_estimators = 200（固定树数）
  - min_samples_leaf = 20（最少叶节点样本数）
  - max_depth 在 {3, 5} 两档中，用验证集按平均精确率(AP)选定

特征统一用「基础 + 现金流」9 项（与主模型一致）。
评价：测试集 AP + ROC-AUC（正例率、PR 曲线可后续补充）。

输出：机器学习-lpc-随机森林对照.csv + 控制台对照表。

运行：
    python 机器学习-lpc-步骤6-随机森林对照.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-示例数据_带标签.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-随机森林对照.csv")

SEED = 42
C_GRID = [0.1, 1.0, 10.0]
MAX_DEPTH_GRID = [3, 5]

FEATURES = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size", "ocf_ta", "ocf_td"]


def prepare(sub, split_col, label_col):
    """按窗口取出 train/val/test 并做预处理（缩放仅用于逻辑回归）。"""
    y = sub[label_col].astype(int)
    train_mask = sub[split_col] == "train"
    val_mask = sub[split_col] == "val"
    test_mask = sub[split_col] == "test"

    X = sub[FEATURES]
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # 中位数填补（树模型也能用，需在训练集 fit）
    median = X_train.median()
    Xtr_fill = X_train.fillna(median)
    Xva_fill = X_val.fillna(median)
    Xte_fill = X_test.fillna(median)

    # 标准化（仅逻辑回归用）
    scaler = StandardScaler().fit(Xtr_fill)
    Xtr_scaled = scaler.transform(Xtr_fill)
    Xva_scaled = scaler.transform(Xva_fill)
    Xte_scaled = scaler.transform(Xte_fill)

    return (Xtr_fill, Xva_fill, Xte_fill, Xtr_scaled, Xva_scaled, Xte_scaled,
            y_train, y_val, y_test)


def eval_lr(Xtr, ytr, Xva, yva, Xte, yte):
    """逻辑回归：验证集选 C，返回测试集 (AP, AUC) 与选定 C。"""
    best_c, best_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(penalty="l2", C=c, solver="lbfgs",
                                 max_iter=2000, random_state=SEED)
        clf.fit(Xtr, ytr)
        ap = average_precision_score(yva, clf.predict_proba(Xva)[:, 1])
        if ap > best_ap:
            best_ap, best_c = ap, c
    clf = LogisticRegression(penalty="l2", C=best_c, solver="lbfgs",
                             max_iter=2000, random_state=SEED)
    clf.fit(Xtr, ytr)
    ap = average_precision_score(yte, clf.predict_proba(Xte)[:, 1])
    auc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    return ap, auc, best_c


def eval_rf(Xtr, ytr, Xva, yva, Xte, yte):
    """随机森林：验证集选 max_depth，返回测试集 (AP, AUC) 与选定 depth。"""
    best_d, best_ap = None, -np.inf
    for d in MAX_DEPTH_GRID:
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                    max_depth=d, random_state=SEED, n_jobs=-1)
        rf.fit(Xtr, ytr)
        ap = average_precision_score(yva, rf.predict_proba(Xva)[:, 1])
        if ap > best_ap:
            best_ap, best_d = ap, d
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                max_depth=best_d, random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, ytr)
    ap = average_precision_score(yte, rf.predict_proba(Xte)[:, 1])
    auc = roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
    return ap, auc, best_d


def main():
    df = pd.read_csv(IN_CSV, dtype={"symbol": str})

    rows = []
    for window in ["1y", "2y"]:
        split_col = f"split_{window}"
        label_col = f"label_{window}"
        sub = df[(df[split_col].isin(["train", "val", "test"])) & df[label_col].notna()].copy()

        (Xtr_f, Xva_f, Xte_f, Xtr_s, Xva_s, Xte_s, ytr, yva, yte) = prepare(sub, split_col, label_col)

        ap_lr, auc_lr, c_star = eval_lr(Xtr_s, ytr, Xva_s, yva, Xte_s, yte)
        ap_rf, auc_rf, d_star = eval_rf(Xtr_f, ytr, Xva_f, yva, Xte_f, yte)

        n_test = int((sub[split_col] == "test").sum())
        n_pos = int(yte.sum())

        rows.append({
            "window": window, "模型": "逻辑回归",
            "超参数": f"C={c_star}", "测试集AP": round(ap_lr, 4),
            "ROC_AUC": round(auc_lr, 4), "测试正例数": n_pos, "测试样本数": n_test,
        })
        rows.append({
            "window": window, "模型": "随机森林",
            "超参数": f"max_depth={d_star}", "测试集AP": round(ap_rf, 4),
            "ROC_AUC": round(auc_rf, 4), "测试正例数": n_pos, "测试样本数": n_test,
        })

        win_name = "未来一年" if window == "1y" else "满一年"
        print(f"\n窗口 {win_name}（测试集，正例 {n_pos} / 样本 {n_test}）：")
        print(f"  逻辑回归  C={c_star:<4}      AP = {ap_lr:.4f}  AUC = {auc_lr:.4f}")
        print(f"  随机森林  max_depth={d_star}  AP = {ap_rf:.4f}  AUC = {auc_rf:.4f}")
        print(f"  >>> 随机森林 - 逻辑回归 = {ap_rf - ap_lr:+.4f}")

    report = pd.DataFrame(rows)
    report.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n已生成：{OUT_CSV}")


if __name__ == "__main__":
    main()
