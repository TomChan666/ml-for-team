# -*- coding: utf-8 -*-
"""
步骤1：从真实数据构建建模表（公司—截面面板）

输入（真实数据，已同步到本地库）：
  - data/processed/fs_combas_annual.parquet   资产负债表（合并、年报）
  - data/processed/fs_comins_annual.parquet   利润表（合并、年报）
  - data/processed/fs_comscfd_annual.parquet  现金流量表（直接法、合并、年报）
  - data/raw/STK_ITEMCHANGE.xlsx              证券简称与上市状态变更记录
  - data/raw/STK_LISTEDCOINFOANL.xlsx         上市公司年度名录（含 ListedCoID、行业）

输出：
  - 机器学习-lpc-建模表.csv                    每个 (ListedCoID, 截面年份) 一行，
                                               含 12 项特征 + first_st_date + 原因分类 + 板块 + 行业

依据：docs/研究口径约定_v1.1.md（2026-12-12 冻结）
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent

FIN = {"S1501", "S1502", "S1503"}      # 财务类
OTHER = {"S1504", "S1506", "S1507", "S1508", "S1512", "S1514"}  # 其他（S1508=破产重整）
NORM = {"S1511"}                        # 规范类（未按期披露年报等，单列）


def classify_reason(reason_id):
    """警示原因归类：财务类 / 其他 / 混合 / 规范类 / 待核实（v1.1 第③条）。"""
    s = "" if pd.isna(reason_id) else str(reason_id).strip()
    if s in ("", "nan", "None"):
        return "待核实"
    codes = set(s.split(","))
    known = FIN | OTHER | NORM
    if codes - known:          # 含无法映射的码
        return "待核实"
    has_fin = bool(codes & FIN)
    has_other = bool(codes & OTHER)
    has_norm = bool(codes & NORM)
    n_kinds = sum([has_fin, has_other, has_norm])
    if n_kinds >= 2:
        return "混合"
    if has_fin:
        return "财务类"
    if has_other:
        return "其他"
    return "规范类"


def board_of(sym):
    """按证券代码前三位判断板块；北交所/新三板/B股返回 DROP（剔除）。"""
    if sym.startswith(("600", "601", "603", "605")):
        return "SH_main"
    if sym.startswith(("000", "001", "002", "003")):
        return "SZ_main"
    if sym.startswith(("300", "301")):
        return "ChiNext"
    if sym.startswith("688"):
        return "STAR"
    return "DROP"


def is_st_like(v):
    """变更前/后值是否以 ST/*ST 开头（v1.1 口径，不分大小写）。

    注意：旧式 "S" 前缀（未股改标记）如 "SST 佳通"、"S*ST 前锋" 不以 ST 开头，
    会被本口径漏判，属 2006—2007 年历史遗留（仅 3 家），远早于训练期，不影响建模。
    """
    return isinstance(v, str) and v.upper().startswith(("ST", "*ST"))


def main():
    print("=" * 60)
    print("读取真实数据 ...")
    bs = pd.read_parquet(DATA / "processed" / "fs_combas_annual.parquet")
    is_ = pd.read_parquet(DATA / "processed" / "fs_comins_annual.parquet")
    cf = pd.read_parquet(DATA / "processed" / "fs_comscfd_annual.parquet")
    nl = pd.read_excel(DATA / "raw" / "STK_LISTEDCOINFOANL.xlsx", header=0, skiprows=[1, 2])
    it = pd.read_excel(DATA / "raw" / "STK_ITEMCHANGE.xlsx", header=0, skiprows=[1, 2])
    print(f"  财报三表: {bs.shape[0]}/{is_.shape[0]}/{cf.shape[0]} 行")
    print(f"  名录表: {nl.shape[0]} 行 | 事件表: {it.shape[0]} 行")

    # ---------- 1. Symbol -> ListedCoID 映射（取最晚 EndDate） ----------
    nl["symbol"] = nl["Symbol"].astype(str).str.zfill(6)
    nl = nl.sort_values("EndDate")
    sym2co = nl.drop_duplicates("symbol", keep="last").set_index("symbol")["ListedCoID"].to_dict()
    # 每个 ListedCoID 的最新 symbol / 行业 / 上市信息
    co_latest = nl.drop_duplicates("ListedCoID", keep="last").set_index("ListedCoID")
    co_latest["board"] = co_latest["symbol"].map(board_of)
    co_latest["is_financial"] = co_latest["IndustryCode"].astype(str).str.startswith("J")
    print(f"  Symbol->ListedCoID 映射 {len(sym2co)} 个；ListedCoID 去重 {len(co_latest)} 个")

    # ---------- 2. 三表合并（合并报表、年报，主键 stkcd+accper） ----------
    bs_use = bs[["stkcd", "accper", "short_name", "total_assets", "total_liabilities",
                 "total_current_assets", "total_current_liabilities", "total_equity"]]
    is_use = is_[["stkcd", "accper", "revenue", "operating_profit", "net_profit"]]
    cf_use = cf[["stkcd", "accper", "cfo_net"]]
    m = bs_use.merge(is_use, on=["stkcd", "accper"], how="left")
    m = m.merge(cf_use, on=["stkcd", "accper"], how="left")

    m["listed_co_id"] = m["stkcd"].map(sym2co)
    m["year"] = m["accper"].str[:4].astype(int)
    n_before_map = len(m)
    m = m[m["listed_co_id"].notna()].copy()
    m["listed_co_id"] = m["listed_co_id"].astype(int)
    m = m.drop_duplicates(["listed_co_id", "year"])
    print(f"  合并后 {n_before_map} 行；映射后去重 {m.shape[0]} 行")

    # ---------- 3. 计算 12 项特征（v1.1 第⑤条，单位=元） ----------
    m = m.sort_values(["listed_co_id", "year"])

    # 基础比率（分母非正/缺失 -> NaN；负值保留）
    m["roa"] = m["net_profit"] / m["total_assets"].where(m["total_assets"] > 0)
    m["opm"] = m["operating_profit"] / m["revenue"].where(m["revenue"] > 0)
    m["lev"] = m["total_liabilities"] / m["total_assets"].where(m["total_assets"] > 0)
    m["wc_ta"] = (m["total_current_assets"] - m["total_current_liabilities"]) / \
        m["total_assets"].where(m["total_assets"] > 0)
    m["ocf_ta"] = m["cfo_net"] / m["total_assets"].where(m["total_assets"] > 0)
    m["ocf_td"] = m["cfo_net"] / m["total_liabilities"].where(m["total_liabilities"] > 0)
    m["size"] = np.log(m["total_assets"].where(m["total_assets"] > 0) / 1_000_000)

    # 上年值（严格取 year-1，缺年则 NaN）
    prev_cols = ["listed_co_id", "year", "total_assets", "revenue", "roa", "lev", "ocf_ta"]
    prev = m[prev_cols].copy()
    prev["year"] = prev["year"] + 1
    prev = prev.rename(columns={
        "total_assets": "total_assets_prev", "revenue": "revenue_prev",
        "roa": "roa_prev", "lev": "lev_prev", "ocf_ta": "ocf_ta_prev",
    })
    m = m.merge(prev, on=["listed_co_id", "year"], how="left")

    m["aturn"] = m["revenue"] / \
        ((m["total_assets"] + m["total_assets_prev"]) / 2).where((m["total_assets"] + m["total_assets_prev"]) > 0)
    m["rev_growth"] = m["revenue"] / m["revenue_prev"].where(m["revenue_prev"] > 0) - 1
    m["d_roa"] = m["roa"] - m["roa_prev"]
    m["d_lev"] = m["lev"] - m["lev_prev"]
    m["d_ocf_ta"] = m["ocf_ta"] - m["ocf_ta_prev"]

    # ---------- 4. 首次戴帽事件（726 个首次事件，非 851 条记录） ----------
    it = it[it["ChangedItem"] == "证券简称"].copy()
    it["before_st"] = it["ValueBefore"].map(is_st_like)
    it["after_st"] = it["ValueAfter"].map(is_st_like)
    put_on = it[(~it["before_st"]) & (it["after_st"])].copy()
    put_on["reason"] = put_on["ReasonID"].map(classify_reason)
    off = it[it["before_st"] & (~it["after_st"])]
    first = put_on.sort_values("DeclareDate").groupby("InstitutionID", as_index=False).first()
    first = first.rename(columns={
        "InstitutionID": "listed_co_id", "DeclareDate": "first_st_date", "reason": "first_st_reason"})
    first = first[["listed_co_id", "first_st_date", "first_st_reason"]]
    first["listed_co_id"] = first["listed_co_id"].astype(int)
    print(f"  戴帽记录 {len(put_on)} 条 / 摘帽记录 {len(off)} 条 -> 首次事件 {len(first)} 个")
    print("  戴帽记录原因分布（含重复戴帽，对齐 v1.1 第③条）:\n" + put_on["reason"].value_counts().to_string())
    print("  首次事件原因分布（去重后）:\n" + first["first_st_reason"].value_counts().to_string())

    # ---------- 5. 关联事件 + 名录信息 ----------
    m = m.merge(first, on="listed_co_id", how="left")
    m = m.join(co_latest[["board", "is_financial", "IndustryName", "IndustryCode"]], on="listed_co_id")

    # ---------- 6. 样本范围过滤（v1.1 第①条） ----------
    n0 = len(m)
    m = m[m["board"] != "DROP"].copy()                       # 剔北交所/新三板/B股
    n1 = len(m)
    m = m[~m["is_financial"]].copy()                          # 剔金融业
    n2 = len(m)
    m["dt"] = (m["year"] + 1).astype(str) + "-04-30"          # 评分截面
    m["end_date"] = m["year"].astype(str) + "-12-31"          # 报告期
    print(f"  过滤: {n0} -> 剔板块 {n1} -> 剔金融 {n2}")

    # ---------- 7. 输出 ----------
    cols = [
        "listed_co_id", "symbol", "short_name", "year", "end_date", "dt",
        "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
        "ocf_ta", "ocf_td", "d_roa", "d_lev", "d_ocf_ta",
        "first_st_date", "first_st_reason", "board", "IndustryCode", "IndustryName",
    ]
    m["symbol"] = m["stkcd"]
    out = m[cols].sort_values(["listed_co_id", "year"]).reset_index(drop=True)
    out_path = OUT / "机器学习-lpc-建模表.csv"
    out.to_csv(out_path, index=False)
    print(f"\n建模表已写出: {out_path}")
    print(f"  行数 {len(out)} / 主体数 {out['listed_co_id'].nunique()} / 截面年份 {out['year'].min()}—{out['year'].max()}")
    print("  各年行数:")
    print(out.groupby("year").size().to_string())
    print("  特征缺失率:")
    feat_cols = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
                 "ocf_ta", "ocf_td", "d_roa", "d_lev", "d_ocf_ta"]
    print((out[feat_cols].isna().mean() * 100).round(2).to_string())


if __name__ == "__main__":
    main()
