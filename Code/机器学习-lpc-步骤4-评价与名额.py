# -*- coding: utf-8 -*-
"""
步骤4：评价与名额分析（AP / ROC-AUC / lift / 名额命中）【同分按证券代码升序】

输入：机器学习-lpc-预测分数.csv（步骤3 产出）
输出：机器学习-lpc-评价报告.csv

口径：
  - 主指标 AP + 名额命中率 + lift（lift = 命中率 ÷ 正例率）
  - 不报准确率（正例稀少时是废指标）
  - 名额按每个预测截面取前 k（向上取整、同分按证券代码升序），前 5% 为主、另列 2%/10%
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
SCORES = ["score_b0c", "score_b0a", "score_b0b", "score_lr"]
SCORE_NAMES = {"score_b0c": "B0-c 随机", "score_b0a": "B0-a 净资产为负",
               "score_b0b": "B0-b 资产负债率", "score_lr": "逻辑回归"}
QUOTAS = [0.02, 0.05, 0.10]
WINDOWS = [("W1", "未来一年"), ("W2", "满一年")]


def quota_tp_fp(g, score_col, quota):
    k = int(np.ceil(len(g) * quota))
    # 同分按证券代码升序（六位字符串）
    sel = g.sort_values([score_col, "symbol"], ascending=[False, True]).head(k)
    return int((sel["label"] == 1).sum()), int((sel["label"] == 0).sum())


def evaluate_window(pred, window):
    sub = pred[(pred["window"] == window) & (pred["split"] == "test")].copy()
    y = sub["label"].astype(int)
    total_pos = int(y.sum())
    total_n = len(sub)
    prevalence = total_pos / total_n if total_n else 0.0
    rows = []

    for sc in SCORES:
        ap = average_precision_score(y, sub[sc])
        auc = roc_auc_score(y, sub[sc]) if len(np.unique(y)) > 1 else np.nan
        for quota in QUOTAS:
            tp = fp = 0
            for _, g in sub.groupby(sub["year"]):
                t, f = quota_tp_fp(g, sc, quota)
                tp += t
                fp += f
            fn = total_pos - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / total_pos if total_pos > 0 else 0.0
            lift = precision / prevalence if prevalence > 0 else np.nan
            rows.append({
                "window": window, "score": SCORE_NAMES[sc], "quota": quota,
                "AP": round(ap, 4),
                "ROC_AUC": round(auc, 4) if not np.isnan(auc) else np.nan,
                "命中TP": tp, "误报FP": fp, "漏报FN": fn,
                "查准率": round(precision, 4), "召回率": round(recall, 4),
                "lift": round(lift, 3) if not np.isnan(lift) else np.nan,
                "测试正例数": total_pos, "测试样本数": total_n,
            })
    return rows


def main():
    pred = pd.read_csv(OUT / "机器学习-lpc-预测分数.csv", dtype={"symbol": str})
    pred["symbol"] = pred["symbol"].str.zfill(6)
    all_rows = []
    for w, _ in WINDOWS:
        all_rows.extend(evaluate_window(pred, w))
    report = pd.DataFrame(all_rows)
    report.to_csv(OUT / "机器学习-lpc-评价报告.csv", index=False)

    for window, win_name in WINDOWS:
        r = report[report["window"] == window]
        pos = r.iloc[0]["测试正例数"]; n = r.iloc[0]["测试样本数"]
        print(f"\n{'='*64}\n{win_name}（{window}）测试集：正例 {pos} / 样本 {n}（正例率 {pos/n*100:.2f}%）\n{'='*64}")
        print(f"  {'分数':<14}{'AP':<8}{'ROC-AUC':<9}{'名额':<6}{'查准率':<8}{'召回率':<8}{'lift':<7}{'命中/误报/漏报'}")
        for _, row in r.iterrows():
            auc = f"{row['ROC_AUC']:.4f}" if not pd.isna(row["ROC_AUC"]) else "N/A"
            print(f"  {row['score']:<14}{row['AP']:<8.4f}{auc:<9}"
                  f"{row['quota']:<6.0%}{row['查准率']:<8.4f}{row['召回率']:<8.4f}"
                  f"{row['lift']:<7}{int(row['命中TP'])}/{int(row['误报FP'])}/{int(row['漏报FN'])}")
    print(f"\n已生成评价报告: {OUT / '机器学习-lpc-评价报告.csv'}")


if __name__ == "__main__":
    main()
