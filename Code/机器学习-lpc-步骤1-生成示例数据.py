# -*- coding: utf-8 -*-
"""
机器学习-lpc-步骤1-生成示例数据.py
==================================
生成一份模拟的「公司—预测截面」面板数据，作为整个程序骨架的输入示例。

字段口径对齐真实数据（TomChan666/ml-for-team 的 dev/TomChan666 分支 8 份工作簿）合并后的形态：
  - 唯一键        : ListedCoID + Dt（上市公司主体 ID + 预测截面日期）
  - 时间字段      : EndDate(报告期) / 披露日(年报首发披露日) / 首次警示公告日(事件日)
  - 财务指标      : 12 项 = 7 基础 + 2 现金流 + 3 变化量（与研究口径约定一致）

说明：
  - 这是「示例表」，字段口径与真实数据对齐，但数值为模拟生成，
    用于先跑通「时间切分 → 两窗口标签 → 基准 → 逻辑回归 → 评价」全流程；
    真实数据到位后，用相同的字段名替换即可，下游脚本无需改动。
  - 运行后会生成 机器学习-lpc-示例数据.csv（与脚本同目录）。

运行（建议用 Anaconda 的 Python，含 sklearn/pandas/numpy）：
    python 机器学习-lpc-步骤1-生成示例数据.py
"""
import os
import numpy as np
import pandas as pd

# ============ 全局配置 ============
SEED = 42                      # 随机种子，保证可复现
N_FIRMS = 300                  # 模拟公司数
ST_FRACTION = 0.20             # 约 20% 的公司会在样本期内首次被 ST（稀有事件，示例略调高以保证测试集正例足够）
YEARS = list(range(2015, 2026))  # 评分截面年份，共 11 个截面（Dt = 每年 4 月 30 日）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(SCRIPT_DIR, "机器学习-lpc-示例数据.csv")

rng = np.random.default_rng(SEED)


def _clip(x, lo, hi):
    """把数值裁剪到 [lo, hi] 区间，避免出现极端值。"""
    return np.clip(x, lo, hi)


def make_financials(st, rng):
    """
    生成一家公司在某个截面上的 12 项财务指标。
    st=True 表示该公司是「困境公司」（未来会被首次 ST），其指标系统性更差，
    这样逻辑回归才能从财务指标里学到预警信号。
    返回 dict，键为指标名。
    """
    if st:
        # 困境公司：盈利差、杠杆高、现金流弱
        roa = rng.normal(-0.06, 0.05)
        opm = rng.normal(-0.10, 0.08)
        lev = rng.normal(0.75, 0.12)
        wc_ta = rng.normal(-0.05, 0.10)
        ocf_ta = rng.normal(-0.03, 0.06)
        ocf_td = rng.normal(-0.05, 0.10)
    else:
        # 正常公司
        roa = rng.normal(0.04, 0.03)
        opm = rng.normal(0.08, 0.06)
        lev = rng.normal(0.45, 0.15)
        wc_ta = rng.normal(0.15, 0.12)
        ocf_ta = rng.normal(0.05, 0.04)
        ocf_td = rng.normal(0.10, 0.10)

    aturn = rng.normal(0.60, 0.25)          # 资产周转率
    rev_growth = rng.normal(0.10 if not st else -0.05, 0.20)  # 营收增长率
    size = rng.normal(21.5, 1.0)            # ln(总资产)，对应约百亿级规模

    # 变化量（相邻两年做差），用小幅噪声模拟
    d_roa = rng.normal(0.0, 0.02)
    d_lev = rng.normal(0.0, 0.03)
    d_ocf_ta = rng.normal(0.0, 0.02)

    return {
        "roa": _clip(roa, -0.5, 0.3),
        "opm": _clip(opm, -0.6, 0.5),
        "lev": _clip(lev, 0.02, 1.2),
        "wc_ta": _clip(wc_ta, -0.6, 0.6),
        "aturn": _clip(aturn, 0.01, 3.0),
        "rev_growth": _clip(rev_growth, -0.9, 2.0),
        "size": size,
        "ocf_ta": _clip(ocf_ta, -0.5, 0.5),
        "ocf_td": _clip(ocf_td, -0.8, 1.0),
        "d_roa": _clip(d_roa, -0.3, 0.3),
        "d_lev": _clip(d_lev, -0.3, 0.3),
        "d_ocf_ta": _clip(d_ocf_ta, -0.3, 0.3),
    }


def main():
    rows = []

    # 1) 生成公司主体，并决定哪些是「困境公司」（会被首次 ST）
    n_st = int(round(N_FIRMS * ST_FRACTION))
    firm_ids = list(range(100001, 100001 + N_FIRMS))
    is_st = [True] * n_st + [False] * (N_FIRMS - n_st)
    rng.shuffle(is_st)

    # 2) 为困境公司分配「首次警示公告日」：随机落在某事件年份的 5/1~12/31 之间
    #    （4/30 截面之后、当年之内），保证「同年截面=未来一年正例、前一年截面=满一年正例」。
    #    事件年份取 2016~2025，以覆盖未来一年(2023-25)与满一年(2023-24)两个测试窗口。
    event_date = {}  # firm_id -> pd.Timestamp 或 None
    for i, fid in enumerate(firm_ids):
        if is_st[i]:
            ev_year = int(rng.integers(2016, 2026))          # 事件年份
            ev_month = int(rng.integers(5, 13))              # 5~12 月
            ev_day = int(rng.integers(1, 29))                # 1~28 日
            event_date[fid] = pd.Timestamp(year=ev_year, month=ev_month, day=ev_day)
        else:
            event_date[fid] = None

    # 3) 逐公司 × 逐年生成截面记录
    for i, fid in enumerate(firm_ids):
        symbol = f"{fid % 100000:06d}"                       # 6 位证券代码（模拟）
        st = is_st[i]
        ev = event_date[fid]

        for yr in YEARS:
            dt = pd.Timestamp(year=yr, month=4, day=30)      # 评分截面 Dt
            end_date = pd.Timestamp(year=yr - 1, month=12, day=31)  # 报告期（上一财年末）

            # 披露日：正常在报告期次年的 1~4 月（即 Dt 之前），模拟届时已公开
            disc_month = int(rng.integers(1, 5))
            disc_day = int(rng.integers(1, 29))
            disclose_date = pd.Timestamp(year=yr, month=disc_month, day=disc_day)

            fin = make_financials(st, rng)

            rows.append({
                "listed_co_id": fid,
                "symbol": symbol,
                "dt": dt.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
                "disclose_date": disclose_date.strftime("%Y-%m-%d"),
                "first_st_date": ev.strftime("%Y-%m-%d") if ev is not None else "",
                **fin,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 4) 打印摘要
    n_st_firms = sum(is_st)
    n_pos = int((df["first_st_date"] != "").sum())
    print(f"已生成示例数据：{OUT_CSV}")
    print(f"  记录数         : {len(df)}")
    print(f"  公司数         : {N_FIRMS}（其中困境公司 {n_st_firms} 家）")
    print(f"  含事件日的记录 : {n_pos}")
    print(f"  截面年份       : {YEARS[0]} ~ {YEARS[-1]}")
    print(f"  指标字段       : {list(df.columns[6:])}")


if __name__ == "__main__":
    main()
