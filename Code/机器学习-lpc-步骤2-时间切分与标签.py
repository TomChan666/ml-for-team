# -*- coding: utf-8 -*-
"""
步骤2：时间切分与两窗口标签（对接真实建模表）【v1.4 严格早于 + 严格错期切分】

输入：机器学习-lpc-建模表.csv（步骤1 产出）
输出：
  机器学习-lpc-建模表_带标签.csv
  机器学习-lpc-样本异常清单.csv
  机器学习-lpc-晚报剔除清单.csv
  机器学习-lpc-筛选流水.csv          （按窗口/口径/评分年的互斥筛选流水）
  机器学习-lpc-退市无警示记零清单.csv（正式退市且退市前无警示记 0，单列）
  机器学习-lpc-标签未知原因统计.csv

口径（v1.4）：
  1. 评分时点：CSMAR 实际公布日，按《04-5》只有日期时约定「公布日严格早于决策日」：
       - 主口径仅保留「提前公布」；当日公布、晚报、无披露日均不进入主口径标签（置 NaN，保留行）；
       - 当日公布保留口径（w1_label_eod 等）仅作稳健性对照。
  2. 样本：主样本 = 沪深主板非金融、且不在 422 家退出名单（in_main_sample）；
     退出名单整家退出建模样本（保留在表内，状态列标出）。
  3. 严格错期固定切分（训练/验证标签结束日必须严格早于下一阶段最早决策日）：
     W1：训练 2015—2018 / 验证 2020 / 测试 2022—2023；
     W2 主分析：训练 2014—2015 / 验证 2018 / 测试 2021—2022。
  4. W2 主分析：第一年已首次 ST 记 0 并单独报告数量（w2_feature... 列）；
     W2 条件分析（w2_label_excl）＝ D 时在险，且 D1 时仍上市、尚未首次警示：
        首年已首次 ST 剔除；D1 前已退市剔除（不仅剔除首年已 ST）。
  5. 右删失：随访不足记 NaN 剔除（不记负例）。
  6. 正式退市且退市前无警示：记 0 并单列（标志列 + 清单文件）。
  7. 时点异常（评分日尚未上市 / 评分日前已退市）：行保留、代码不改，标签 NaN，
     另落盘异常清单；每个标签列附 *_label_status 说明未知/剔除原因。
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA_END = pd.Timestamp("2025-12-30")  # 事件数据截止日（STK_ITEMCHANGE 最大日期）

# 时间切分（截面年份 year）
SPLIT_W1 = {"train": (2015, 2018), "valid": (2020, 2020), "test": (2022, 2023)}
SPLIT_W2 = {"train": (2014, 2015), "valid": (2018, 2018), "test": (2021, 2022)}


def assign_split(year, spec):
    for k, (lo, hi) in spec.items():
        if lo <= year <= hi:
            return k
    return ""  # 不在切分范围（基期年份 / 右删失 / 空档年份）


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表.csv")

    dup = df.duplicated(["listed_co_id", "year"]).sum()
    print(f"唯一键 (listed_co_id, year) 重复数: {dup}")
    assert dup == 0, "唯一键存在重复，需先处理"

    for col in ["disclosure_status", "is_main_board", "timing_status",
                "is_excluded_pre2014", "in_main_sample"]:
        if col not in df.columns:
            raise KeyError(f"建模表缺少 {col} 列，请先用新版步骤1 重建建模表")

    df["is_main_board"] = df["is_main_board"].astype(bool)
    df["is_excluded_pre2014"] = df["is_excluded_pre2014"].astype(bool)
    df["in_main_sample"] = df["in_main_sample"].astype(bool)

    # ---------- 时间字段 ----------
    df["dt"] = pd.to_datetime((df["year"] + 1).astype(str) + "-04-30")
    df["event"] = pd.to_datetime(df["first_st_date"], errors="coerce")
    df["delist_ts"] = pd.to_datetime(df["delist_date"], errors="coerce")
    df["w1_end"] = df["dt"] + pd.DateOffset(years=1)
    df["w2_end"] = df["dt"] + pd.DateOffset(years=2)
    df["d1"] = df["w1_end"]

    # ---------- 剔除标记 ----------
    excluded = df["is_excluded_pre2014"]
    timing_bad = df["timing_status"] != "正常"
    late = df["disclosure_status"] == "晚报"
    same_day = df["disclosure_status"] == "当日公布"
    no_disc = df["disclosure_status"] == "无披露日"
    # v1.4 主口径：仅提前公布；当日公布不进入主口径（置标签 NaN，保留行）
    info_bad = timing_bad | late | no_disc | same_day
    info_bad_eod = timing_bad | late | no_disc  # 稳健性对照：4/30 日终保留当日
    left_censor = df["event"].notna() & (df["event"] <= df["dt"])
    w1_complete = df["w1_end"] <= DATA_END
    w2_complete = df["w2_end"] <= DATA_END
    w1_pos = (df["event"] > df["dt"]) & (df["event"] <= df["w1_end"])
    w2_first_year_st = (df["event"] > df["dt"]) & (df["event"] <= df["w1_end"])
    w2_pos = (df["event"] > df["w1_end"]) & (df["event"] <= df["w2_end"])
    w1_neg = df["event"].isna() | (df["event"] > df["w1_end"])
    w2_neg = df["event"].isna() | (df["event"] > df["w2_end"])
    # D1 前已退市（含首年退市；评分日之前退市已在 timing_bad 中）
    delist_by_d1 = df["delist_ts"].notna() & (df["delist_ts"] <= df["dt"] + pd.DateOffset(years=1))
    delist_by_w1_end = df["delist_ts"].notna() & (df["delist_ts"] <= df["w1_end"])
    delist_by_w2_end = df["delist_ts"].notna() & (df["delist_ts"] <= df["w2_end"])

    # ---------- 标签 ----------
    legacy1 = pd.Series(np.nan, index=df.index)
    legacy1[w1_pos] = 1.0
    legacy1[w1_neg & w1_complete] = 0.0
    legacy2 = pd.Series(np.nan, index=df.index)
    legacy2[w2_pos] = 1.0
    legacy2[w2_neg & w2_complete] = 0.0

    # W1 主口径（严格早于）
    w1_label = legacy1.copy()
    w1_label[info_bad | excluded] = np.nan

    # W2 主口径：有效随访中第一年已 ST 记 0（仅剔除 退出/左删失/时点异常/晚报/当日公布/右删失）
    base_valid_w2 = ~excluded & ~left_censor & ~info_bad & w2_complete
    w2_label = pd.Series(np.nan, index=df.index)
    w2_label[base_valid_w2] = 0.0
    w2_label[base_valid_w2 & w2_pos] = 1.0

    # W2 条件分析：D 时在险 + D1 时仍上市且未首次 ST
    cond_valid_w2 = base_valid_w2 & ~w2_first_year_st & ~delist_by_d1
    w2_label_excl = pd.Series(np.nan, index=df.index)
    w2_label_excl[cond_valid_w2] = 0.0
    w2_label_excl[cond_valid_w2 & w2_pos] = 1.0

    # 对照口径（仅作稳健性）：4/30 日终保留当日公布，其余判断同主口径
    w1_label_eod = legacy1.copy()
    w1_label_eod[info_bad_eod | excluded] = np.nan
    base_valid_w2_eod = ~excluded & ~left_censor & ~info_bad_eod & w2_complete
    w2_label_eod = pd.Series(np.nan, index=df.index)
    w2_label_eod[base_valid_w2_eod] = 0.0
    w2_label_eod[base_valid_w2_eod & w2_pos] = 1.0
    cond_valid_w2_eod = base_valid_w2_eod & ~w2_first_year_st & ~delist_by_d1
    w2_label_excl_eod = pd.Series(np.nan, index=df.index)
    w2_label_excl_eod[cond_valid_w2_eod] = 0.0
    w2_label_excl_eod[cond_valid_w2_eod & w2_pos] = 1.0

    df["w1_label"] = w1_label
    df["w2_label"] = w2_label
    df["w2_label_excl"] = w2_label_excl
    df["w1_label_eod"] = w1_label_eod
    df["w2_label_eod"] = w2_label_eod
    df["w2_label_excl_eod"] = w2_label_excl_eod
    df["w1_split"] = df["year"].map(lambda y: assign_split(y, SPLIT_W1))
    df["w2_split"] = df["year"].map(lambda y: assign_split(y, SPLIT_W2))

    # 严格错期自检：前一段的窗口结束日必须严格早于后一段最早决策日
    for sp, end_col in [("w1_split", "w1_end"), ("w2_split", "w2_end")]:
        for a, b in [("train", "valid"), ("valid", "test")]:
            da = df.loc[df[sp] == a, end_col]
            db = df.loc[df[sp] == b, "dt"]
            if len(da) and len(db):
                assert da.max() < db.min(), (
                    f"{sp} {a}->{b} 时间越界: max(end)={da.max()} >= min(dt)={db.min()}"
                )

    # 单列标志：退市无警示记 0、首年已 ST 记 0
    w1_valid = ~excluded & ~left_censor & ~info_bad & w1_complete
    # 「退市前无警示」= 窗口内无事件发生（首次警示日缺失，或晚于退市日）
    delist_no_event = df["event"].isna() | (df["event"] > df["delist_ts"])
    df["w1_delist_no_event_zero"] = w1_valid & w1_label.eq(0) & delist_by_w1_end & delist_no_event
    df["w2_first_year_st_zero"] = base_valid_w2 & w2_label.eq(0) & w2_first_year_st
    df["w2_delist_no_event_zero"] = base_valid_w2 & w2_label.eq(0) & delist_by_w2_end & delist_no_event
    df["w2_cond_pre_d1_delist_excluded"] = base_valid_w2 & delist_by_d1
    df["w2_cond_first_year_st_excluded"] = base_valid_w2 & w2_first_year_st

    # ---------- 逐行标签状态（未知/剔除原因单列） ----------
    def status_col(window, cond=False):
        st = pd.Series("", index=df.index, dtype=object)
        st[:] = "有效-负例"
        # 无效原因按优先顺序（互斥，便于核对）
        m = excluded
        st[m] = "退出名单（2014前已戴帽）"
        m = ~excluded & left_censor
        st[m] = "左删失（评分时已戴帽）"
        m = ~excluded & ~left_censor & timing_bad
        st[m] = "时点异常-" + df.loc[m, "timing_status"]
        m = ~excluded & ~left_censor & ~timing_bad & late
        st[m] = "晚报（公布日晚于4/30）"
        m = ~excluded & ~left_censor & ~timing_bad & ~late & same_day
        st[m] = "当日公布（严格早于口径剔除）"
        m = ~excluded & ~left_censor & ~timing_bad & ~late & ~same_day & no_disc
        st[m] = "无披露日"
        comp = w1_complete if window == "W1" else w2_complete
        m = ~excluded & ~left_censor & ~info_bad & ~comp
        st[m] = "右删失（随访不足）"
        if window == "W1":
            valid = w1_valid
            st[valid & w1_label.eq(1)] = "有效-正例"
            st[valid & w1_label.eq(0) & df["w1_delist_no_event_zero"]] = "有效-负例（退市前无警示记0）"
        elif not cond:
            valid = base_valid_w2
            st[valid & w2_label.eq(1)] = "有效-正例"
            st[valid & w2_label.eq(0) & w2_first_year_st] = "有效-负例（首年已ST记0）"
            st[valid & w2_label.eq(0) & ~w2_first_year_st & df["w2_delist_no_event_zero"]] = "有效-负例（退市前无警示记0）"
        else:
            # 条件分析：先标出条件剔除，再在剩余有效中分正/负
            st[base_valid_w2 & w2_first_year_st] = "条件剔除-首年已首次ST"
            st[base_valid_w2 & ~w2_first_year_st & delist_by_d1] = "条件剔除-D1前退市"
            st[cond_valid_w2 & w2_label_excl.eq(1)] = "有效-正例"
            st[cond_valid_w2 & w2_label_excl.eq(0) & df["w2_delist_no_event_zero"]] = "有效-负例（退市前无警示记0）"
        return st

    df["w1_label_status"] = status_col("W1")
    df["w2_label_status"] = status_col("W2", cond=False)
    df["w2_excl_label_status"] = status_col("W2", cond=True)

    # 自检：有效（标签非空）的行不得为退出/时点异常/晚报/无披露日
    for col, sc, lab in [("w1", "w1_split", "w1_label"),
                         ("w2", "w2_split", "w2_label"),
                         ("w2_cond", "w2_split", "w2_label_excl")]:
        entered = df[lab].notna()
        assert df.loc[entered, "timing_status"].eq("正常").all(), f"{col}: 时点异常观测计入标签"
        assert df.loc[entered, "disclosure_status"].eq("提前公布").all(), \
            f"{col}: 仅提前公布可进入 v1.4 主口径标签"
        assert not df.loc[entered, "is_excluded_pre2014"].any(), f"{col}: 退出名单计入标签"

    # ---------- 统计输出 ----------
    print(f"左删失（评分时已首次戴帽）: {left_censor.sum()}")
    print(f"时点异常（评分日尚未上市）: {(df['timing_status'] == '评分日尚未上市').sum()} 行；"
          f"其中同时已戴帽 {(left_censor & (df['timing_status'] == '评分日尚未上市')).sum()} 行")
    print(f"时点异常（评分日前已退市）: {(df['timing_status'] == '评分日前已退市').sum()} 行；"
          f"其中同时已戴帽 {(left_censor & (df['timing_status'] == '评分日前已退市')).sum()} 行")
    print(f"披露时点: {df['disclosure_status'].value_counts().to_dict()}")
    print(f"晚报剔除行（全表）: {late.sum()}；其中主样本 {int((late & df['in_main_sample']).sum())}")
    print(f"当日公布剔除行（严格早于，全表）: {same_day.sum()}；其中主样本 {int((same_day & df['in_main_sample']).sum())}")
    print(f"W1 右删失（随访不足，全表）: {(~w1_complete).sum()}")
    print(f"W2 右删失（随访不足，全表）: {(~w2_complete).sum()}")
    n_fy = int((base_valid_w2 & w2_first_year_st).sum())
    n_fy_main = int((base_valid_w2 & w2_first_year_st & df["in_main_sample"]).sum())
    print(f"W2 第一年已首次 ST（主口径记 0，单列）: 全表 {n_fy} 行；主样本 {n_fy_main} 行")
    print(f"W2 条件分析剔除: 首年已首次 ST {int((base_valid_w2 & w2_first_year_st & df['in_main_sample']).sum())} 行；"
          f"D1 前已退市 {int((base_valid_w2 & ~w2_first_year_st & delist_by_d1 & df['in_main_sample']).sum())} 行（主样本）")
    print(f"正式退市且退市前无警示记 0（主样本）: W1 {int((df['w1_delist_no_event_zero'] & df['in_main_sample']).sum())} 行；"
          f"W2 {int((df['w2_delist_no_event_zero'] & df['in_main_sample']).sum())} 行")

    # 标签未知原因统计
    def tally(col, mask):
        t = df.loc[mask, col].value_counts().rename_axis("原因").reset_index(name="行数")
        return t
    stat = []
    for w, sc, base in [("W1", "w1_split", df["in_main_sample"]),
                        ("W2主分析", "w2_split", df["in_main_sample"]),
                        ("W2条件分析", "w2_split", df["in_main_sample"])]:
        col = {"W1": "w1_label_status", "W2主分析": "w2_label_status",
               "W2条件分析": "w2_excl_label_status"}[w]
        t = tally(col, base)
        t.insert(0, "窗口", w)
        stat.append(t)
    stat = pd.concat(stat, ignore_index=True)[["窗口", "原因", "行数"]]
    stat.to_csv(OUT / "机器学习-lpc-标签未知原因统计.csv", index=False)

    # ---------- 窗口级时点异常清单（与预测分数表逐行可对） ----------
    rows = []
    for w, sc, ly, lc in [("W1", "w1_split", legacy1, "w1_label"), ("W2", "w2_split", legacy2, "w2_label")]:
        sub = df[timing_bad & (df[sc] != "")].copy()
        sub["window"] = w
        sub["split"] = sub[sc]
        sub["legacy_label"] = ly[sub.index]
        sub["label_after_exclusion"] = sub[lc]
        rows.append(sub[["window", "split", "listed_co_id", "symbol", "short_name",
                         "year", "dt", "listing_date", "delist_date", "timing_status",
                         "legacy_label", "label_after_exclusion"]])
    anom = pd.concat(rows, ignore_index=True).sort_values(
        ["window", "timing_status", "symbol", "year"]).reset_index(drop=True)
    anom.to_csv(OUT / "机器学习-lpc-样本异常清单.csv", index=False)
    print(f"\n窗口级时点异常清单: {len(anom)} 行")

    # ---------- 晚报剔除清单 ----------
    late_cols = ["listed_co_id", "symbol", "short_name", "year", "dt", "disclose_date",
                 "board", "is_main_board", "in_main_sample", "timing_status", "first_st_date",
                 "disclosure_status"]
    late_df = df[late][late_cols].copy()
    late_df["days_late"] = (pd.to_datetime(late_df["disclose_date"]) -
                            pd.to_datetime(late_df["dt"])).dt.days
    late_df = late_df.sort_values(["in_main_sample", "board", "year", "symbol"],
                                  ascending=[False, True, True, True]).reset_index(drop=True)
    late_df.to_csv(OUT / "机器学习-lpc-晚报剔除清单.csv", index=False)
    print(f"晚报剔除清单: {len(late_df)} 行（主样本 {int(late_df['in_main_sample'].sum())} 行）")

    # ---------- 当日公布剔除清单（严格早于口径） ----------
    same_df = df[same_day][late_cols].copy()
    same_df["days_before_dt"] = (pd.to_datetime(same_df["dt"]) -
                                  pd.to_datetime(same_df["disclose_date"])).dt.days
    same_df = same_df.sort_values(["in_main_sample", "board", "year", "symbol"]).reset_index(drop=True)
    same_df.to_csv(OUT / "机器学习-lpc-当日公布剔除清单.csv", index=False)
    print(f"当日公布剔除清单: {len(same_df)} 行（主样本 {int(same_df['in_main_sample'].sum())} 行）")

    # ---------- 退市无警示记零清单 ----------
    zero_rows = []
    for w, flag_col, lab in [("W1", "w1_delist_no_event_zero", "w1_label"),
                             ("W2主分析", "w2_delist_no_event_zero", "w2_label")]:
        sub = df[df[flag_col] & df["in_main_sample"]].copy()
        if len(sub):
            sub["window"] = w
            sub["split"] = sub["w1_split"] if w == "W1" else sub["w2_split"]
            sub["window_end"] = sub["w1_end"] if w == "W1" else sub["w2_end"]
            sub["label"] = sub[lab]
            zero_rows.append(sub[["window", "split", "listed_co_id", "symbol", "short_name",
                                  "year", "dt", "window_end", "first_st_date", "delist_date",
                                  "label"]])
    zero = pd.concat(zero_rows, ignore_index=True) if zero_rows else pd.DataFrame(
        columns=["window", "split", "listed_co_id", "symbol", "short_name", "year",
                 "dt", "window_end", "first_st_date", "delist_date", "label"])
    zero.to_csv(OUT / "机器学习-lpc-退市无警示记零清单.csv", index=False)
    print(f"退市无警示记零清单: {len(zero)} 行（主样本）")

    # ---------- 互斥筛选流水（按窗口 × 口径范围 × 评分年） ----------
    schemes = [
        ("W1", "w1_label", "w1_split", False),
        ("W2主分析", "w2_label", "w2_split", False),
        ("W2条件分析", "w2_label_excl", "w2_split", True),
    ]
    scopes = [("主板非金融", df["is_main_board"]), ("含双创非金融", pd.Series(True, index=df.index))]
    flow_rows = []
    for scheme, lab, spcol, cond in schemes:
        for scope_name, scope_mask in scopes:
            base = df[scope_mask].copy()
            years = sorted(base["year"].unique())
            groups = [(y, base[base["year"] == y]) for y in years] + [("全部", base)]
            for yr, g in groups:
                idx = g.index
                rem = pd.Series(True, index=idx)
                row = {"窗口": scheme, "范围": scope_name, "评分年": yr, "起始行数": len(g)}
                steps = [
                    ("退出名单", excluded.loc[idx]),
                    ("左删失", left_censor.loc[idx]),
                    ("时点异常-尚未上市", (df.loc[idx, "timing_status"] == "评分日尚未上市")),
                    ("时点异常-已退市", (df.loc[idx, "timing_status"] == "评分日前已退市")),
                    ("晚报", late.loc[idx]),
                    ("当日公布", same_day.loc[idx]),
                    ("无披露日", no_disc.loc[idx]),
                ]
                for name, cond_s in steps:
                    c = rem & pd.Series(np.asarray(cond_s), index=idx)
                    row[f"剔除-{name}"] = int(c.sum())
                    rem &= ~c
                comp = w1_complete if scheme == "W1" else w2_complete
                # 右删失 = 随访不足（窗口未走完）；先于「不在切分年」判定，避免被窗口外年份吞掉
                c = rem & ~pd.Series(np.asarray(comp.loc[idx]), index=idx)
                row["剔除-右删失"] = int(c.sum())
                rem &= ~c
                c = rem & pd.Series((g[spcol] == "").to_numpy(), index=idx)
                row["剔除-不在切分年/空档"] = int(c.sum())
                rem &= ~c
                if cond:
                    c = rem & pd.Series(np.asarray(w2_first_year_st.loc[idx]), index=idx)
                    row["剔除-条件(首年已ST)"] = int(c.sum())
                    rem &= ~c
                    c = rem & pd.Series(np.asarray((~w2_first_year_st & delist_by_d1).loc[idx]), index=idx)
                    row["剔除-条件(D1前退市)"] = int(c.sum())
                    rem &= ~c
                else:
                    row["剔除-条件(首年已ST)"] = 0
                    row["剔除-条件(D1前退市)"] = 0
                gv = g.loc[rem]
                row["有效样本"] = int(len(gv))
                row["训练"] = int((gv[spcol] == "train").sum())
                row["验证"] = int((gv[spcol] == "valid").sum())
                row["测试"] = int((gv[spcol] == "test").sum())
                row["有效正例"] = int(gv[lab].sum())
                row["有效负例"] = int(len(gv) - gv[lab].sum())
                row["负例-首年已ST记0"] = int((gv[lab].eq(0) & gv["w2_first_year_st_zero"]).sum()) if scheme != "W1" and not cond else 0
                row["负例-退市无警示记0"] = int((gv[lab].eq(0) & (gv["w1_delist_no_event_zero"] if scheme == "W1" else gv["w2_delist_no_event_zero"])).sum())
                flow_rows.append(row)
    flow = pd.DataFrame(flow_rows)
    flow.to_csv(OUT / "机器学习-lpc-筛选流水.csv", index=False)
    print(f"筛选流水: {len(flow)} 行")

    # ---------- 分窗口/切分描述（主样本） ----------
    def report(label_col, split_col, name):
        d = df[(df[split_col] != "") & df["in_main_sample"]]
        print(f"\n===== {name}（主样本：沪深主板非金融，已剔 422 家退出名单）=====")
        for s in ["train", "valid", "test"]:
            sub = d[d[split_col] == s]
            sub = sub[sub[label_col].notna()]
            pos = int((sub[label_col] == 1).sum())
            tot = len(sub)
            years = f"{int(sub['year'].min())}-{int(sub['year'].max())}" if tot else "—"
            print(f"  {s:6s}: 正例 {pos:4d} / 有效 {tot:5d} / 正例率 {pos/tot*100:.2f}% / 年份 {years}")

    report("w1_label", "w1_split", "W1 未来一年")
    report("w2_label", "w2_split", "W2 满一年（主口径：首年已ST记0，组间留空档）")
    report("w2_label_excl", "w2_split", "W2 条件分析（D1 时仍上市且未首次ST）")
    main_df = df[df["in_main_sample"]]
    print("\n全表（含双创、不含退出名单）W1/W2 有效样本行数（仅参考）:",
          int(((df.loc[~excluded, "w1_split"] != "") & df.loc[~excluded, "w1_label"].notna()).sum()),
          int(((df.loc[~excluded, "w2_split"] != "") & df.loc[~excluded, "w2_label"].notna()).sum()))
    print("W2 未纳入切分年（2016、2017、2019、2020）行数（主样本）:",
          main_df[main_df["year"].isin([2016, 2017, 2019, 2020])].shape[0])

    out_path = OUT / "机器学习-lpc-建模表_带标签.csv"
    df.to_csv(out_path, index=False)
    print(f"\n带标签数据已写出: {out_path}")


if __name__ == "__main__":
    main()
