# -*- coding: utf-8 -*-
"""
机器学习-lpc-步骤4-评价与名额.py
=================================
读入步骤3的预测分数，对「未来一年」「满一年」两个窗口分别计算：

  1. 排序能力：平均精确率(AP) + ROC-AUC（常数 / -ROA / 逻辑回归 三种分数对比）；
  2. 筛查能力：分数前 5%（另列 2%、10%）名额下的查准率、召回率、命中/误报/漏报。
     —— 名额按「每个预测截面」取前 k 名（向上取整），同分按证券代码(ListedCoID)排序。

输出：
  - 控制台打印完整评价报告；
  - 机器学习-lpc-评价报告.csv（逐窗口 × 分数 × 名额档位的指标）。

运行：
    python 机器学习-lpc-步骤4-评价与名额.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-预测分数.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-评价报告.csv")

SCORES = ["score_const", "score_roa", "score_lr"]
SCORE_NAMES = {"score_const": "常数基准", "score_roa": "-ROA 基准", "score_lr": "逻辑回归"}
QUOTAS = [0.02, 0.05, 0.10]


def quota_metrics(g, score_col, quota):
    """
    对单个截面分组 g（含 label 与分数列）取前 quota 名额（向上取整、同分按 ListedCoID 升序），
    返回 (命中 TP, 误报 FP)。
    """
    k = int(np.ceil(len(g) * quota))
    g_sorted = g.sort_values([score_col, "listed_co_id"], ascending=[False, True])
    sel = g_sorted.head(k)
    tp = int((sel["label"] == 1).sum())
    fp = int((sel["label"] == 0).sum())
    return tp, fp


def evaluate_window(pred, window):
    """对单个窗口的测试集做 AP / ROC-AUC / 名额分析，返回记录列表。"""
    sub = pred[(pred["window"] == window) & (pred["split"] == "test")].copy()
    y = sub["label"].astype(int)
    total_pos = int(y.sum())
    rows = []

    for sc in SCORES:
        # 排序能力
        ap = average_precision_score(y, sub[sc])
        if len(np.unique(y)) > 1:
            auc = roc_auc_score(y, sub[sc])
        else:
            auc = np.nan

        # 名额分析（按预测截面分别取前 k 名）
        for quota in QUOTAS:
            tp = fp = 0
            for _, g in sub.groupby(sub["dt"].str[:4]):
                t, f = quota_metrics(g, sc, quota)
                tp += t
                fp += f
            fn = total_pos - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / total_pos if total_pos > 0 else 0.0

            rows.append({
                "window": window,
                "score": SCORE_NAMES[sc],
                "quota": quota,
                "AP": round(ap, 4),
                "ROC_AUC": round(auc, 4) if not np.isnan(auc) else np.nan,
                "命中TP": tp,
                "误报FP": fp,
                "漏报FN": fn,
                "查准率": round(precision, 4),
                "召回率": round(recall, 4),
                "测试正例数": total_pos,
                "测试样本数": len(sub),
            })
    return rows


def main():
    pred = pd.read_csv(IN_CSV)

    all_rows = []
    for window in ["1y", "2y"]:
        all_rows.extend(evaluate_window(pred, window))

    report = pd.DataFrame(all_rows)
    report.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 打印报告
    for window in ["1y", "2y"]:
        win_name = "未来一年" if window == "1y" else "满一年"
        print(f"\n{'=' * 60}\n窗口：{win_name}（测试集）\n{'=' * 60}")
        r = report[report["window"] == window]
        # 排序能力（取 quota=0.05 那一行展示 AP/AUC）
        for sc in SCORE_NAMES.values():
            row = r[(r["score"] == sc) & (r["quota"] == 0.05)].iloc[0]
            auc_str = f"{row['ROC_AUC']:.4f}" if not pd.isna(row["ROC_AUC"]) else "N/A"
            print(f"  {sc:<8} AP = {row['AP']:.4f}   ROC-AUC = {auc_str}")
        print(f"  测试正例数 = {r.iloc[0]['测试正例数']} / 样本数 = {r.iloc[0]['测试样本数']}")
        print(f"\n  {'分数':<10}{'名额':<6}{'查准率':<8}{'召回率':<8}{'命中':<6}{'误报':<6}{'漏报':<6}")
        for _, row in r.iterrows():
            print(f"  {row['score']:<10}{row['quota']:<6.0%}{row['查准率']:<8.4f}"
                  f"{row['召回率']:<8.4f}{row['命中TP']:<6}{row['误报FP']:<6}{row['漏报FN']:<6}")

    print(f"\n已生成评价报告：{OUT_CSV}")


if __name__ == "__main__":
    main()
