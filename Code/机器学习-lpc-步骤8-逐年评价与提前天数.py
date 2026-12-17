# -*- coding: utf-8 -*-
"""
步骤8：逐年评价 + 提前天数 + 名额比较 + 原因分组【v1.3 样本 + 口径列 + 相对基准增量】

输入：机器学习-lpc-宽口径测试预测.csv（步骤7 产出，含口径列）
      机器学习-lpc-建模表_带标签.csv（取首次戴帽原因分组）
输出：
  机器学习-lpc-逐年评价.csv               （含 AP 及相对 M0/M1 基准增量）
  机器学习-lpc-提前天数汇总.csv
  机器学习-lpc-提前天数明细.csv
  机器学习-lpc-名额比较.csv               （主口径；含 AP 及相对基准增量）
  机器学习-lpc-名额比较_W2条件分析.csv    （第二窗条件分母的名额筛查）
  机器学习-lpc-原因分组.csv               （原因分组核对：命中/漏报/召回/提前天数）

依据：docs/研究口径约定_v1.2.md 第⑨条；v1.3 定稿事件表与样本分母。
主口径输出只用「口径 = 主口径」；条件分析单独输出。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score

OUT = Path(__file__).resolve().parent
QUOTAS = [2, 5, 10]
MAIN_MODELS = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林"]
ALL_MODELS = MAIN_MODELS + ["B0a_净资产为负", "B0b_资产负债率"]
WINDOW_NAMES = {"W1": "未来一年", "W2": "满一年"}


def load():
    test = pd.read_csv(OUT / "机器学习-lpc-宽口径测试预测.csv",
                       dtype={"symbol": str, "first_st_date": str})
    test["symbol"] = test["symbol"].str.zfill(6)
    order = {m: i for i, m in enumerate(ALL_MODELS)}
    test["model_order"] = test["model"].map(order).fillna(99)
    test = test.sort_values(["window", "口径", "model_order", "year", "rank_in_year"])
    print(f"宽口径测试预测: {len(test)} 行 / {test['model'].nunique()} 模型 / "
          f"{test['window'].nunique()} 窗口；口径: {test['口径'].value_counts().to_dict()}")
    return test


# ---------------------------------------------------------------- 1. 逐年评价

def by_year(test):
    rows = []
    for (window, model, year), g in test.groupby(["window", "model", "year"], sort=False):
        n = len(g)
        pos = int(g["label"].sum())
        prev = pos / n if n else np.nan
        if 0 < pos < n:
            ap = average_precision_score(g["label"], g["score"])
        else:
            ap = np.nan
        sel = g[g["flag_5pct"] == 1]
        tp = int(sel["label"].sum())
        fp = int(len(sel) - tp)
        fn = int(pos - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / pos if pos else np.nan
        lift = precision / prev if prev and not np.isnan(prev) else np.nan
        rows.append({
            "window": window, "model": model, "year": int(year),
            "n": n, "pos": pos, "prevalence": round(prev, 4),
            "AP": round(float(ap), 4) if not np.isnan(ap) else np.nan,
            "名额k": int(len(sel)),
            "命中TP": tp, "误报FP": fp, "漏报FN": fn,
            "查准率": round(precision, 4),
            "召回率": round(float(recall), 4) if not np.isnan(recall) else np.nan,
            "lift": round(float(lift), 3) if not np.isnan(lift) else np.nan,
            "备注": "" if 0 < pos < n else ("当年无正例" if pos == 0 else "当年全为正例"),
        })
    df = pd.DataFrame(rows)
    # 相对基准增量（同窗口、同年份的 M0 常数 / M1 -ROA AP）
    ref = df.set_index(["window", "year", "model"])["AP"].to_dict()
    def delta(row, base):
        a = row["AP"]
        b = ref.get((row["window"], row["year"], base), np.nan)
        if pd.isna(a) or pd.isna(b):
            return np.nan
        return round(float(a - b), 4)
    df["AP增量_vs_M0"] = df.apply(lambda r: delta(r, "M0_常数分数"), axis=1)
    df["AP增量_vs_M1"] = df.apply(lambda r: delta(r, "M1_-ROA"), axis=1)
    return df


# ---------------------------------------------------------------- 2. 提前天数

def advance_days(test):
    hit = test[(test["flag_5pct"] == 1) & (test["label"] == 1)].copy()
    hit["dt_ts"] = pd.to_datetime(hit["dt"], errors="coerce")
    hit["first_st_ts"] = pd.to_datetime(hit["first_st_date"], errors="coerce")
    hit["advance_days"] = (hit["first_st_ts"] - hit["dt_ts"]).dt.days

    detail = hit[["window", "model", "listed_co_id", "symbol", "short_name",
                  "year", "dt", "first_st_date", "advance_days", "rank_in_year"]].copy()
    detail = detail.sort_values(["window", "model", "advance_days"]).reset_index(drop=True)

    rows = []
    for (window, model), g in detail.groupby(["window", "model"], sort=False):
        d = g["advance_days"].dropna()
        rows.append({
            "window": window, "model": model,
            "命中数": int(len(g)),
            "有效天数": int(len(d)),
            "平均天数": round(float(d.mean()), 1) if len(d) else np.nan,
            "中位天数": round(float(d.median()), 1) if len(d) else np.nan,
            "最短": int(d.min()) if len(d) else np.nan,
            "P25": round(float(d.quantile(0.25)), 1) if len(d) else np.nan,
            "P75": round(float(d.quantile(0.75)), 1) if len(d) else np.nan,
            "最长": int(d.max()) if len(d) else np.nan,
            "超过180天占比": round(float((d > 180).mean()), 3) if len(d) else np.nan,
        })
    return pd.DataFrame(rows), detail


# ---------------------------------------------------------------- 3. 名额比较

def quota_compare(test):
    rows = []
    for (window, model), g in test.groupby(["window", "model"], sort=False):
        n = len(g)
        pos = int(g["label"].sum())
        prev = pos / n if n else np.nan
        ap = average_precision_score(g["label"], g["score"]) if (0 < pos < n) else np.nan
        for q in QUOTAS:
            sel = g[g[f"flag_{q}pct"] == 1]
            k = len(sel)
            tp = int(sel["label"].sum())
            fp = int(k - tp)
            fn = int(pos - tp)
            precision = tp / k if k else 0.0
            recall = tp / pos if pos else np.nan
            rows.append({
                "window": window, "model": model, "quota": f"{q}%",
                "名额k": k,
                "命中TP": tp, "误报FP": fp, "漏报FN": fn,
                "查准率": round(precision, 4),
                "召回率": round(float(recall), 4) if not np.isnan(recall) else np.nan,
                "lift": round(precision / prev, 3) if prev else np.nan,
                "AP": round(float(ap), 4) if not np.isnan(ap) else np.nan,
                "测试正例数": pos, "测试样本数": n,
            })
    df = pd.DataFrame(rows)
    # 相对基准增量（跨年汇总口径）
    ref = {}
    for window in df["window"].unique():
        sub = test[(test["window"] == window) & (test["model"].isin(["M0_常数分数", "M1_-ROA"]))]
        for m in ["M0_常数分数", "M1_-ROA"]:
            g = sub[sub["model"] == m]
            pos = int(g["label"].sum())
            ref[(window, m)] = average_precision_score(g["label"], g["score"]) if 0 < pos < len(g) else np.nan
    def delta(row, base):
        a = row["AP"]; b = ref.get((row["window"], base), np.nan)
        if pd.isna(a) or pd.isna(b):
            return np.nan
        return round(float(a - b), 4)
    df["AP增量_vs_M0"] = df.apply(lambda r: delta(r, "M0_常数分数"), axis=1)
    df["AP增量_vs_M1"] = df.apply(lambda r: delta(r, "M1_-ROA"), axis=1)
    return df


# ---------------------------------------------------------------- 4. 原因分组

def reason_group(test):
    lab = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv",
                      usecols=["listed_co_id", "year", "first_st_reason"])
    lab = lab.drop_duplicates(["listed_co_id", "year"])
    t = test.merge(lab, left_on=["listed_co_id", "year"], right_on=["listed_co_id", "year"],
                   how="left")
    t["原因分组"] = t["first_st_reason"].fillna("未分类")
    pos_df = t[t["label"] == 1].copy()
    pos_df["dt_ts"] = pd.to_datetime(pos_df["dt"], errors="coerce")
    pos_df["first_st_ts"] = pd.to_datetime(pos_df["first_st_date"], errors="coerce")
    pos_df["advance_days"] = (pos_df["first_st_ts"] - pos_df["dt_ts"]).dt.days
    rows = []
    for window in sorted(t["window"].unique()):
        for model in MAIN_MODELS:
            g_all = pos_df[(pos_df["window"] == window) & (pos_df["model"] == model)]
            sel_all = t[(t["window"] == window) & (t["model"] == model) & (t["flag_5pct"] == 1)]
            fp_total = int((sel_all["label"] == 0).sum())
            total_pos = int(len(g_all))
            for reason, gg in g_all.groupby("原因分组"):
                hit = gg[gg["flag_5pct"] == 1]
                tp = int(len(hit))
                fn = int(total_pos * 0 + len(gg) - tp)
                days = hit["advance_days"].dropna()
                rows.append({
                    "window": window, "model": model, "原因分组": reason,
                    "测试正例数": int(len(gg)),
                    "名额命中TP": tp, "漏报FN": int(fn),
                    "召回率": round(tp / len(gg), 4) if len(gg) else np.nan,
                    "命中占该模型命中比": round(tp / max(int(g_all["flag_5pct"].sum()), 1), 4),
                    "名额内误报FP(全模型)": fp_total,
                    "提前天数中位数": round(float(days.median()), 1) if len(days) else np.nan,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 入口

def main():
    all_test = load()
    test = all_test[all_test["口径"] == "主口径"].copy()
    cond = all_test[all_test["口径"] == "条件分析"].copy()
    print(f"主口径测试预测 {len(test)} 行；条件分析测试预测 {len(cond)} 行")

    yr = by_year(test)
    yr.to_csv(OUT / "机器学习-lpc-逐年评价.csv", index=False)

    adv_sum, adv_detail = advance_days(test)
    adv_sum.to_csv(OUT / "机器学习-lpc-提前天数汇总.csv", index=False)
    adv_detail.to_csv(OUT / "机器学习-lpc-提前天数明细.csv", index=False)

    qc = quota_compare(test)
    qc.to_csv(OUT / "机器学习-lpc-名额比较.csv", index=False)

    if len(cond):
        qc_cond = quota_compare(cond)
        qc_cond.to_csv(OUT / "机器学习-lpc-名额比较_W2条件分析.csv", index=False)
        print(f"\nW2 条件分析名额比较（前5%）：")
        for _, row in qc_cond[qc_cond["quota"] == "5%"].iterrows():
            print(f"  {row['model']:<14} 命中 {int(row['命中TP']):>2}/{int(row['名额k']):>3} "
                  f"查准 {row['查准率']:.4f} 召回 {row['召回率']:.4f} lift {row['lift']:.2f} AP {row['AP']:.4f}")

    rg = reason_group(test)
    rg.to_csv(OUT / "机器学习-lpc-原因分组.csv", index=False)

    # ---------------- 控制台摘要 ----------------
    for window in ["W1", "W2"]:
        print(f"\n{'=' * 76}")
        print(f"{window} {WINDOW_NAMES[window]}：逐年评价（前 5% 名额）")
        print("=" * 76)
        r = yr[(yr["window"] == window) & (yr["model"].isin(MAIN_MODELS))]
        piv_ap = r.pivot(index="model", columns="year", values="AP").reindex(MAIN_MODELS)
        print("AP（列为截面年份，NaN = 当年无正例）")
        print(piv_ap.round(3).to_string())
        piv_rec = r.pivot(index="model", columns="year", values="召回率").reindex(MAIN_MODELS)
        print("\n前 5% 名额召回率")
        print(piv_rec.round(2).to_string())

    print(f"\n{'=' * 76}")
    print("提前天数：前 5% 名额命中正例，Dt → 首次戴帽公告日（主口径）")
    print("=" * 76)
    a = adv_sum[adv_sum["model"].isin(MAIN_MODELS)]
    for window in ["W1", "W2"]:
        print(f"\n{window} {WINDOW_NAMES[window]}")
        print(f"  {'模型':<14}{'命中':<6}{'平均':<9}{'中位':<9}{'最短':<6}{'最长':<6}{'>180天'}")
        for _, row in a[a["window"] == window].iterrows():
            print(f"  {row['model']:<14}{int(row['命中数']):<6}"
                  f"{row['平均天数']:<9}{row['中位天数']:<9}"
                  f"{int(row['最短']):<6}{int(row['最长']):<6}{row['超过180天占比']:.0%}")

    print(f"\n{'=' * 76}")
    print("名额比较：2% / 5% / 10%（测试集整体，跨年汇总，主口径）")
    print("=" * 76)
    q = qc[qc["model"].isin(MAIN_MODELS)]
    for window in ["W1", "W2"]:
        print(f"\n{window} {WINDOW_NAMES[window]}")
        print(f"  {'模型':<14}{'名额':<6}{'命中':<6}{'误报':<6}{'查准率':<9}{'召回率':<9}{'lift'}")
        for _, row in q[q["window"] == window].iterrows():
            print(f"  {row['model']:<14}{row['quota']:<6}{int(row['命中TP']):<6}"
                  f"{int(row['误报FP']):<6}{row['查准率']:<9.4f}"
                  f"{row['召回率']:<9.4f}{row['lift']:.2f}")

    print("\n原因分组（M2 逻辑回归，前5%名额）：")
    for window in ["W1", "W2"]:
        x = rg[(rg["window"] == window) & (rg["model"] == "M2_逻辑回归")]
        print(x[["原因分组", "测试正例数", "名额命中TP", "漏报FN", "召回率", "提前天数中位数"]].to_string(index=False))

    print("\n已生成：逐年评价 / 提前天数汇总与明细 / 名额比较 / 名额比较_W2条件分析 / 原因分组")


if __name__ == "__main__":
    main()
