# -*- coding: utf-8 -*-
"""
步骤6：随机森林对照【v1.3 样本 + C 由 7 项基础组选参】

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出）
输出：机器学习-lpc-随机森林对照.csv

随机森林设定（对齐研究口径）：
  - n_estimators = 200（固定树数）
  - min_samples_leaf = 20（最少叶节点样本数）
  - max_depth 在 {3, 5} 两档中，用验证集按平均精确率(AP)选定
逻辑回归对照：
  - 9 项特征，C ∈ {0.1, 1, 10} 先用 7 项基础组在验证集选优，再固定沿用给 9 项；
  - 选参阶段（训练集拟合、验证集选参）；选参冻结后在训练+验证上重拟合预处理与模型（ML1 流程）。
  - RF 只做中位数填补（训练/重拟合阶段中位数）。

主样本限定 in_main_sample（沪深主板非金融，剔除 422 家退出名单）。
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
MAX_DEPTH_GRID = [3, 5]
FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES = FEATURES_BASE + ["ocf_ta", "ocf_td"]
WINDOWS = [("W1", "w1_label", "w1_split", "未来一年"), ("W2", "w2_label", "w2_split", "满一年")]


def lr_matrices(sub, feats, label_col, split_col):
    y = sub[label_col].astype(int)
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()
    X = sub[feats].astype(float)
    Xtr = X[tr]
    lo, hi, med = Xtr.quantile(0.01), Xtr.quantile(0.99), Xtr.median()
    def _lr(d):
        return d.fillna(med).clip(lo, hi, axis=1)
    scaler = StandardScaler().fit(_lr(Xtr))
    return (scaler.transform(_lr(Xtr)), scaler.transform(_lr(X[va])),
            scaler.transform(_lr(X[te])), y[tr].to_numpy(), y[va].to_numpy(), y[te].to_numpy())


def eval_lr(sub, label_col, split_col):
    # 1) 7 项基础组验证集选 C
    Xb_tr, Xb_va, _, ytr, yva, _ = lr_matrices(sub, FEATURES_BASE, label_col, split_col)
    best_c, best_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xb_tr, ytr)
        ap = average_precision_score(yva, clf.predict_proba(Xb_va)[:, 1])
        if ap > best_ap:
            best_ap, best_c = ap, c
    # 2) 固定 C 给 9 项主模型；选参冻结后在 train+valid 上重拟合预处理与模型
    y = sub[label_col].astype(int)
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()
    trv = tr | va
    X = sub[FEATURES].astype(float)
    Xfit_raw = X[trv]
    lo, hi, med = Xfit_raw.quantile(0.01), Xfit_raw.quantile(0.99), Xfit_raw.median()
    def _lr(d):
        return d.fillna(med).clip(lo, hi, axis=1)
    scaler = StandardScaler().fit(_lr(Xfit_raw))
    Xfit = scaler.transform(_lr(Xfit_raw))
    Xte = scaler.transform(_lr(X[te]))
    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(Xfit, y[trv].to_numpy())
    p = clf.predict_proba(Xte)[:, 1]
    return average_precision_score(y[te].to_numpy(), p), roc_auc_score(y[te].to_numpy(), p), best_c


def eval_rf(sub, label_col, split_col):
    y = sub[label_col].astype(int)
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()
    X = sub[FEATURES].astype(float)
    med = X[tr].median()
    Xtr, Xva, Xte = X[tr].fillna(med), X[va].fillna(med), X[te].fillna(med)
    ytr, yva, yte = y[tr], y[va], y[te]
    best_d, best_ap = None, -np.inf
    for d in MAX_DEPTH_GRID:
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                    max_depth=d, random_state=SEED, n_jobs=-1)
        rf.fit(Xtr, ytr)
        ap = average_precision_score(yva, rf.predict_proba(Xva)[:, 1])
        if ap > best_ap:
            best_ap, best_d = ap, d
    # 选参冻结后在 train+valid 上重拟合（中位数也只用 train+valid）
    trv = tr | va
    med = X[trv].median()
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                max_depth=best_d, random_state=SEED, n_jobs=-1)
    rf.fit(X[trv].fillna(med), y[trv])
    p = rf.predict_proba(X[te].fillna(med))[:, 1]
    return average_precision_score(yte, p), roc_auc_score(yte, p), best_d


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv", dtype={"symbol": str})
    df = df[df["in_main_sample"].astype(bool)].copy()
    rows = []
    for window, label_col, split_col, win_name in WINDOWS:
        sub = df[(df[split_col].isin(["train", "valid", "test"])) & df[label_col].notna()].copy()
        ap_lr, auc_lr, c_star = eval_lr(sub, label_col, split_col)
        ap_rf, auc_rf, d_star = eval_rf(sub, label_col, split_col)
        n_test, n_pos = int((sub[split_col] == "test").sum()), int(sub.loc[sub[split_col] == "test", label_col].sum())

        rows.append({"window": window, "模型": "逻辑回归", "超参数": f"C={c_star}",
                     "测试集AP": round(ap_lr, 4), "ROC_AUC": round(auc_lr, 4),
                     "测试正例数": n_pos, "测试样本数": n_test})
        rows.append({"window": window, "模型": "随机森林", "超参数": f"max_depth={d_star}",
                     "测试集AP": round(ap_rf, 4), "ROC_AUC": round(auc_rf, 4),
                     "测试正例数": n_pos, "测试样本数": n_test})

        print(f"\n窗口 {win_name}（{window}）测试集，正例 {n_pos} / 样本 {n_test}：")
        print(f"  逻辑回归  7项选C→C={c_star:<4}      AP = {ap_lr:.4f}  AUC = {auc_lr:.4f}")
        print(f"  随机森林  max_depth={d_star}  AP = {ap_rf:.4f}  AUC = {auc_rf:.4f}")
        print(f"  >>> 随机森林 - 逻辑回归 = {ap_rf - ap_lr:+.4f}")

    pd.DataFrame(rows).to_csv(OUT / "机器学习-lpc-随机森林对照.csv", index=False)
    print(f"\n已生成: {OUT / '机器学习-lpc-随机森林对照.csv'}")


if __name__ == "__main__":
    main()
