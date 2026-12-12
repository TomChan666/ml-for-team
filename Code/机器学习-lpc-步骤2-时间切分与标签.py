# -*- coding: utf-8 -*-
"""
步骤2：时间切分与两窗口标签（对接真实建模表）

输入：机器学习-lpc-建模表.csv（步骤1 产出）
输出：机器学习-lpc-建模表_带标签.csv（含 w1_label/w2_label/w1_split/w2_split）

按 docs/研究口径约定_v1.1.md 与 docs/接口问题清单.md 修正（4 处冲突全部落实）：
  1. 删除 disclose_date 检查（真实数据无披露日，统一 Dt=次年4/30 保守口径）——问题4
  2. 时间切分：W1 训练2015-19/验证2020-21/测试2022-23；W2 训练2014-18/验证2019-20/测试2021-22——问题1
  3. 右删失：随访不足记 NaN 剔除（不再错记负例）——问题2
  4. W2 第一年已 ST 的观测剔除并单独计数（不再记 0）——问题3
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA_END = pd.Timestamp("2025-12-30")  # 事件数据截止日（STK_ITEMCHANGE 最大日期）

# 时间切分（截面年份 year，对齐 v1.1 第⑦条）
SPLIT_W1 = {"train": (2015, 2019), "valid": (2020, 2021), "test": (2022, 2023)}
SPLIT_W2 = {"train": (2014, 2018), "valid": (2019, 2020), "test": (2021, 2022)}


def assign_split(year, spec):
    for k, (lo, hi) in spec.items():
        if lo <= year <= hi:
            return k
    return ""  # 不在切分范围（基期年份或随访不足）


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表.csv")

    # ---------- 唯一键检查 ----------
    dup = df.duplicated(["listed_co_id", "year"]).sum()
    print(f"唯一键 (listed_co_id, year) 重复数: {dup}")
    assert dup == 0, "唯一键存在重复，需先处理"

    # ---------- 时间字段 ----------
    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")   # 评分截面
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")    # 首次戴帽日（NaN=无事件）
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)                      # (year+2)-04-30
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)                      # (year+3)-04-30

    # ---------- 删失判定 ----------
    left_censor = df["event"].notna() & (df["event"] <= df["dt"])          # 评分时已首次戴帽 -> 剔除
    w1_complete = df["w1_end"] <= DATA_END                                 # W1 随访完整（year<=2023）
    w2_complete = df["w2_end"] <= DATA_END                                 # W2 随访完整（year<=2022）
    w1_pos = (df["event"] > df["dt"]) & (df["event"] <= df["w1_end"])      # W1 正例
    w2_first_year_st = (df["event"] > df["dt"]) & (df["event"] <= df["w1_end"])  # 第一年已 ST
    w2_pos = (df["event"] > df["w1_end"]) & (df["event"] <= df["w2_end"])  # W2 正例
    w1_neg = df["event"].isna() | (df["event"] > df["w1_end"])             # W1 负例候选
    w2_neg = df["event"].isna() | (df["event"] > df["w2_end"])             # W2 负例候选

    # ---------- 标签（1/0/NaN；NaN=左删失/右删失/W2第一年已ST 剔除） ----------
    w1_label = pd.Series(np.nan, index=df.index)
    w1_label[w1_pos] = 1.0
    w1_label[w1_neg & w1_complete] = 0.0

    w2_label = pd.Series(np.nan, index=df.index)
    w2_label[w2_pos] = 1.0
    w2_label[w2_neg & w2_complete] = 0.0   # w2_first_year_st 保持 NaN（剔除）

    df["w1_label"] = w1_label
    df["w2_label"] = w2_label
    df["w1_split"] = df["year"].map(lambda y: assign_split(y, SPLIT_W1))
    df["w2_split"] = df["year"].map(lambda y: assign_split(y, SPLIT_W2))

    # ---------- 统计输出 ----------
    print(f"左删失（评分时已首次戴帽）: {left_censor.sum()}")
    print(f"W1 右删失（随访不足）: {(~w1_complete).sum()}")
    print(f"W2 右删失（随访不足）: {(~w2_complete).sum()}")
    print(f"W2 第一年已 ST 剔除: {w2_first_year_st.sum()}")

    def report(label_col, split_col, name):
        d = df[df[split_col] != ""]
        print(f"\n===== {name} =====")
        for s in ["train", "valid", "test"]:
            sub = d[d[split_col] == s]
            pos = (sub[label_col] == 1).sum()
            tot = sub[label_col].notna().sum()
            print(f"  {s:6s}: 正例 {pos:4d} / 有效 {tot:5d} / 正例率 {pos/tot*100:.2f}%")

    report("w1_label", "w1_split", "W1 未来一年")
    report("w2_label", "w2_split", "W2 满一年")

    out_path = OUT / "机器学习-lpc-建模表_带标签.csv"
    df.to_csv(out_path, index=False)
    print(f"\n带标签数据已写出: {out_path}")


if __name__ == "__main__":
    main()
