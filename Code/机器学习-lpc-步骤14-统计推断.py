# -*- coding: utf-8 -*-
"""
步骤14：主结果统计推断（v1.4 严格口径）
- 按公司 (symbol) 聚类 bootstrap 1000 次：AP、AUC 及关键 AP 差值的 95% CI 与双侧 bootstrap p；
- 前5%名额命中：对随机期望的超几何检验 p；查准率/召回率 Wilson 95% CI。
输出：机器学习-lpc-统计推断_测试集.csv
说明：探索性多重比较未校正；只对预先指定的主模型/对照比较报告。
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
SEED = 42
B = 1000
MODELS = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林"]
PAIRS = [("M2_逻辑回归", "M0_常数分数"), ("M2_逻辑回归", "M1_-ROA"), ("M3_随机森林", "M2_逻辑回归")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-宽口径测试预测.csv", dtype={"symbol": str})
    rows = []
    rng = np.random.default_rng(SEED)
    for win, cal in [("W1", "主口径"), ("W2", "主口径"), ("W2", "条件分析")]:
        sub = df[(df["window"] == win) & (df["口径"] == cal)].copy()
        piv = sub.pivot_table(index=["symbol", "listed_co_id", "year"], columns="model",
                              values=["score", "label"], aggfunc="first")
        y = piv[("label", "M2_逻辑回归")].to_numpy().astype(int)
        years = piv.index.get_level_values("year").to_numpy()
        syms = piv.index.get_level_values("symbol").to_numpy()
        S = {m: piv[("score", m)].to_numpy() for m in MODELS}
        obs_ap = {m: average_precision_score(y, S[m]) for m in MODELS}
        obs_auc = {m: roc_auc_score(y, S[m]) for m in MODELS}

        uniq = np.unique(syms)
        groups = {u: np.where(syms == u)[0] for u in uniq}
        boot_ap = {m: np.full(B, np.nan) for m in MODELS}
        boot_auc = {m: np.full(B, np.nan) for m in MODELS}
        for b in range(B):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([groups[uniq[j]] for j in pick])
            yb = y[idx]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            for m in MODELS:
                boot_ap[m][b] = average_precision_score(yb, S[m][idx])
                boot_auc[m][b] = roc_auc_score(yb, S[m][idx])

        for m in MODELS:
            lo, hi = np.nanpercentile(boot_ap[m], [2.5, 97.5])
            lo2, hi2 = np.nanpercentile(boot_auc[m], [2.5, 97.5])
            rows.append({"window": win, "口径": cal, "metric": f"AP_{m}", "estimate": round(obs_ap[m], 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4), "p": np.nan,
                         "note": "firm-cluster bootstrap 1000"})
            rows.append({"window": win, "口径": cal, "metric": f"AUC_{m}", "estimate": round(obs_auc[m], 4),
                         "ci_low": round(lo2, 4), "ci_high": round(hi2, 4), "p": np.nan,
                         "note": "firm-cluster bootstrap 1000"})
        for a, b_ in PAIRS:
            d = boot_ap[a] - boot_ap[b_]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            p2 = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"window": win, "口径": cal, "metric": f"delta_AP_{a}_minus_{b_}",
                         "estimate": round(obs_ap[a] - obs_ap[b_], 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "p": round(float(p2), 4), "note": "cluster bootstrap paired; uncorrected"})
        # 前5%名额（按年 ceil(0.05*n)，同分按 symbol）
        for m in ["M1_-ROA", "M2_逻辑回归", "M3_随机森林"]:
            hits = 0; ktot = 0
            for yr in np.unique(years):
                ix = np.where(years == yr)[0]
                k = int(math.ceil(len(ix) * 0.05))
                order = sorted(ix, key=lambda i: (-S[m][i], syms[i]))
                hits += int(y[order[:k]].sum()); ktot += k
            n = len(y); pos = int(y.sum())
            exp_hits = ktot * pos / n
            p_hyp = float(hypergeom.sf(hits - 1, n, pos, ktot))
            pl, ph = wilson(hits, ktot); rl, rh = wilson(hits, pos)
            rows.append({"window": win, "口径": cal, "metric": f"top5_hits_{m}",
                         "estimate": f"{hits}/{ktot}", "ci_low": np.nan, "ci_high": np.nan,
                         "p": round(p_hyp, 6),
                         "note": f"random expected={exp_hits:.2f}; precision CI[{pl:.3f},{ph:.3f}]; recall CI[{rl:.3f},{rh:.3f}]"})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "机器学习-lpc-统计推断_测试集.csv", index=False)
    print(out.to_string(index=False))
    print(f"\n已生成：{OUT / '机器学习-lpc-统计推断_测试集.csv'}")


if __name__ == "__main__":
    main()
