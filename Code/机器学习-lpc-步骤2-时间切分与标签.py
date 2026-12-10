# -*- coding: utf-8 -*-
"""
机器学习-lpc-步骤2-时间切分与标签.py
====================================
读入步骤1生成的示例数据，完成三件事：
  1. 唯一键检查：确认 (ListedCoID + Dt) 无重复；
  2. 时间对齐检查：防 look-ahead——特征只能来自「披露日 <= Dt」的财报；
  3. 两窗口标签 + 时间切分：
       - 未来一年窗：Dt < 事件日 <= Dt+1
       - 满一年窗  ：Dt+1 < 事件日 <= Dt+2
    并实现左删失（事件已发生则剔除风险集）、重复事件（只记首次）与时间切分。

输出：机器学习-lpc-示例数据_带标签.csv（含 split_1y/split_2y/label_1y/label_2y 等列）。

运行：
    python 机器学习-lpc-步骤2-时间切分与标签.py
"""
import os
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-示例数据.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-示例数据_带标签.csv")

# 时间切分（按评分截面 Dt 的年份），与研究口径约定一致
SPLIT_1Y = {  # 未来一年窗
    "train": range(2015, 2021),  # 2015~2020
    "val": range(2021, 2023),    # 2021~2022
    "test": range(2023, 2026),   # 2023~2025
}
SPLIT_2Y = {  # 满一年窗（组间留空一个截面 2020）
    "train": range(2015, 2020),  # 2015~2019
    "val": range(2021, 2022),    # 2021
    "test": range(2023, 2025),   # 2023~2024
}


def parse_date(s):
    """解析日期字符串，空串返回 None（表示无事件）。"""
    if not s or str(s).strip() == "" or pd.isna(s):
        return None
    return pd.Timestamp(s)


def assign_labels(df):
    """
    为每条记录生成两套标签。
    返回 df（新增 label_1y / label_2y / excluded_reason 三列）。
    标签取值：1=窗内首次警示；0=随访完整且窗内无事件；NaN=左删失(剔除)/其他不可用。
    """
    label_1y = []
    label_2y = []
    excluded = []

    for _, r in df.iterrows():
        dt = pd.Timestamp(r["dt"])
        ev = parse_date(r["first_st_date"])

        # 左删失：事件已发生（首次警示公告日 <= 评分截面），从风险集剔除
        if ev is not None and ev <= dt:
            label_1y.append(np.nan)
            label_2y.append(np.nan)
            excluded.append("excluded_before_event")
            continue

        # 未来一年窗：Dt < 事件 <= Dt+1
        if ev is not None and dt < ev <= dt + pd.DateOffset(years=1):
            l1 = 1
        else:
            l1 = 0  # 无事件，或事件在更远未来（随访完整且窗内无事件）

        # 满一年窗：Dt+1 < 事件 <= Dt+2
        if ev is not None and dt + pd.DateOffset(years=1) < ev <= dt + pd.DateOffset(years=2):
            l2 = 1
        else:
            l2 = 0

        label_1y.append(l1)
        label_2y.append(l2)
        excluded.append("")

    df = df.copy()
    df["label_1y"] = label_1y
    df["label_2y"] = label_2y
    df["excluded_reason"] = excluded
    return df


def assign_split(df):
    """按 Dt 年份给每个窗口打 train/val/test 标签。"""
    year = pd.to_datetime(df["dt"]).dt.year

    def _split(year_series, spec):
        out = pd.Series("", index=df.index, dtype=object)
        for name, yrs in spec.items():
            out[year_series.isin(list(yrs))] = name
        return out

    df = df.copy()
    df["split_1y"] = _split(year, SPLIT_1Y)
    df["split_2y"] = _split(year, SPLIT_2Y)
    return df


def main():
    df = pd.read_csv(IN_CSV, dtype={"symbol": str})

    # 1) 唯一键检查
    dup = df.duplicated(subset=["listed_co_id", "dt"]).sum()
    if dup:
        raise ValueError(f"唯一键 (ListedCoID + Dt) 存在 {dup} 条重复，请先处理。")
    print(f"唯一键检查通过：{len(df)} 条记录无重复。")

    # 2) 时间对齐检查（防 look-ahead）
    df["disclose_date"] = pd.to_datetime(df["disclose_date"])
    df["dt_dt"] = pd.to_datetime(df["dt"])
    leak = (df["disclose_date"] > df["dt_dt"]).sum()
    print(f"时间对齐检查：披露日 > 截面日的记录 {leak} 条（应剔除，示例中通常为 0）。")
    # 示例数据中披露日均 <= Dt；真实数据中泄漏的观测应从主样本排除并计数。
    df = df[df["disclose_date"] <= df["dt_dt"]].copy()

    # 3) 生成两套标签 + 时间切分
    df = assign_labels(df)
    df = assign_split(df)

    # 4) 落盘
    cols = list(df.columns)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 5) 打印摘要
    print(f"已生成带标签数据：{OUT_CSV}")
    print("\n== 未来一年窗（label_1y） ==")
    print(df.groupby("split_1y")["label_1y"].agg(
        总数="size", 正例="sum", 正例率=lambda s: round(s.mean(), 4)))
    print("\n== 满一年窗（label_2y） ==")
    print(df.groupby("split_2y")["label_2y"].agg(
        总数="size", 正例="sum", 正例率=lambda s: round(s.mean(), 4)))
    n_excl = (df["excluded_reason"] != "").sum()
    print(f"\n左删失（已首次警示，剔除）记录数：{n_excl}")


if __name__ == "__main__":
    main()
