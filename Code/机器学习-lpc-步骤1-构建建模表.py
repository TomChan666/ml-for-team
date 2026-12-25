# -*- coding: utf-8 -*-
"""
步骤1：从真实数据构建建模表（公司—截面面板）【v1.3 换表 + 按年判定 + 身份解析】

输入（真实数据，已同步到本地库）：
  - data/processed/fs_combas_annual.parquet   资产负债表（合并、年报）
  - data/processed/fs_comins_annual.parquet   利润表（合并、年报）
  - data/processed/fs_comscfd_annual.parquet  现金流量表（直接法、合并、年报）
  - data/processed/st_first_events.csv         事件标签表（v1.3 定稿：540 个终身首次事件，1998 起全历史）
  - data/processed/excluded_pre2014_st_mainboard.csv  退出名单（422 家，2014 前已戴帽且在原主样本内）
  - data/raw/STK_LISTEDCOINFOANL.xlsx         上市公司年度名录（含 ListedCoID、行业、板块代码）
  - data/raw/CG_Co.xlsx                       证券上市日期（ListedDate，按代码）
  - data/raw/TRDNEW_Co.xlsx                   证券退市日期（DelistedDate，按代码）
  - data/raw/IAR_Rept.xlsx                    年报实际披露日（Reptyp=4，Annodt）

输出：
  - 机器学习-lpc-建模表.csv                    每个 (ListedCoID, 截面年份) 一行
  - 机器学习-lpc-多代码与名录异常明细.csv      多代码主体逐年选码、缺名录代码、上市日冲突
  - 机器学习-lpc-披露日未匹配记录.csv          披露日匹配双侧未匹配（财报有/披露无，披露有/财报无）

依据：docs/研究口径约定_v1.3.md（事件表定稿；540 事件 + 422 退出名单）
      + docs/研究口径约定_v1.2.md（按评分时适用的板块、行业、上市状态与警示史判断；
        多代码隔离；保留原始输入与双侧未匹配记录）
      + docs/研究口径约定_v1.1.1.md（特征口径）

改动（2026-12-16，按 v1.3 换表 + 核查出的模型侧修正）：
  ① 名录表按「公司—年度」取当年记录：行业、金融业标记、板块均按年判定（不再用最新值回填全历史）；
  ② 有效代码按「公司—年度」确定：默认取名录当年 Symbol；若该代码在年末尚未上市而同一主体
     已有其他在上市代码（如 103768 中航电测 300114→中航成飞 302132，FY2024 于 2025-02-17 才启用
     新代码），改用当年年末仍在上市的代码；多代码主体不再按行序去重，逐年对照明细另存；
  ③ 板块按证券代码分类补入 302（创业板）、689（科创板）；
  ④ 事件表改读 v1.3 的 540 表；422 家退出名单保留在表内并打标 is_excluded_pre2014，
     in_main_sample = is_main_board & ~is_excluded_pre2014（步骤3 起据此过滤主样本）；
  ⑤ 上市/退市时点按主体层面判定（同一主体任一代码在评分日 dt 有效上市即视为在险），
     不再因单一历史代码退市而误判整家已退市。
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent

YEAR_MIN, YEAR_MAX = 2012, 2025


def board_of(sym):
    """按证券代码前三位判断板块；北交所/新三板/B股返回 DROP（剔除）。"""
    if sym.startswith(("600", "601", "603", "605")):
        return "SH_main"
    if sym.startswith(("000", "001", "002", "003")):
        return "SZ_main"
    if sym.startswith(("300", "301", "302")):
        return "ChiNext"
    if sym.startswith(("688", "689")):
        return "STAR"
    return "DROP"


def main():
    print("=" * 66)
    print("读取真实数据 ...")
    bs = pd.read_parquet(DATA / "processed" / "fs_combas_annual.parquet")
    is_ = pd.read_parquet(DATA / "processed" / "fs_comins_annual.parquet")
    cf = pd.read_parquet(DATA / "processed" / "fs_comscfd_annual.parquet")
    nl = pd.read_excel(DATA / "raw" / "STK_LISTEDCOINFOANL.xlsx", header=0, skiprows=[1, 2])
    cg = pd.read_excel(DATA / "raw" / "CG_Co.xlsx", header=0, skiprows=[1, 2], dtype={"Stkcd": str})
    tr = pd.read_excel(DATA / "raw" / "TRDNEW_Co.xlsx", header=0, skiprows=[1, 2], dtype={"Stkcd": str})
    iar = pd.read_excel(DATA / "raw" / "IAR_Rept.xlsx", header=0, skiprows=[1, 2], dtype={"Stkcd": str})
    print(f"  财报三表: {bs.shape[0]}/{is_.shape[0]}/{cf.shape[0]} 行")
    print(f"  名录表: {nl.shape[0]} 行 | 上市日表: {cg.shape[0]} 行 | 退市日表: {tr.shape[0]} 行")

    detail_rows = []   # 多代码与名录异常明细

    # ---------- 1. 代码属性：上市日 / 退市日（按代码） ----------
    cg["symbol"] = cg["Stkcd"].astype(str).str.zfill(6)
    cg["listing_date"] = pd.to_datetime(cg["ListedDate"], errors="coerce")
    cg = cg.drop_duplicates("symbol")
    list_map = cg.set_index("symbol")["listing_date"].to_dict()
    tr["symbol"] = tr["Stkcd"].astype(str).str.zfill(6)
    tr["delist_date"] = pd.to_datetime(tr["DelistedDate"], errors="coerce")
    tr = tr.drop_duplicates("symbol")
    delist_map = tr.set_index("symbol")["delist_date"].to_dict()

    # ---------- 2. 名录表：公司—年度网格（2012—2025），行业/板块按年 ----------
    nl["symbol"] = nl["Symbol"].astype(str).str.zfill(6)
    nl["year"] = pd.to_datetime(nl["EndDate"]).dt.year
    nl["board"] = nl["symbol"].map(board_of)
    nl["is_financial"] = nl["IndustryCode"].astype(str).str.startswith("J")
    # 上市日冲突（名录 LISTINGDATE vs CG ListedDate，按代码留一行）
    nlx = nl.merge(cg[["symbol", "listing_date"]], on="symbol", how="left")
    nlx["ld_nl"] = pd.to_datetime(nlx["LISTINGDATE"], errors="coerce")
    conflict = nlx.dropna(subset=["ld_nl", "listing_date"]).copy()
    conflict["diff_days"] = (conflict["ld_nl"] - conflict["listing_date"]).abs().dt.days
    conflict = conflict[conflict["diff_days"] > 1].drop_duplicates("symbol")
    for _, r in conflict.iterrows():
        detail_rows.append({
            "异常类型": "上市日冲突（名录 vs CG）",
            "listed_co_id": int(r["ListedCoID"]), "symbol": r["symbol"], "year": "",
            "明细": f"名录LISTINGDATE={r['ld_nl']:%Y-%m-%d}; CG ListedDate={r['listing_date']:%Y-%m-%d}; "
                    f"差={int(r['diff_days'])}天",
        })

    grid_rows = []
    for co, d in nl.groupby("ListedCoID"):
        d = d.set_index("year")[["symbol", "IndustryCode", "IndustryName"]].reindex(
            range(YEAR_MIN, YEAR_MAX + 1))
        d[["symbol", "IndustryCode", "IndustryName"]] = d[["symbol", "IndustryCode", "IndustryName"]].ffill().bfill()
        d["listed_co_id"] = int(co)
        grid_rows.append(d.reset_index())
    grid = pd.concat(grid_rows, ignore_index=True).rename(columns={"symbol": "nl_symbol"})

    # 同一主体的全部历史代码（来自名录）
    co_codes = {int(co): sorted(d["symbol"].unique())
                for co, d in nl.groupby("ListedCoID")}
    multi_cos = {co: cs for co, cs in co_codes.items() if len(cs) > 1}

    def active_at(codes, dt):
        out = []
        for c in codes:
            ld = list_map.get(c, pd.NaT)
            dd = delist_map.get(c, pd.NaT)
            if pd.notna(ld) and ld <= dt and (pd.isna(dd) or dd > dt):
                out.append(c)
        return out

    # 逐年确定有效代码：默认名录当年 Symbol；见模块说明 ②
    chosen = []
    for co, y, sym_nl in zip(grid["listed_co_id"], grid["year"], grid["nl_symbol"]):
        yend = pd.Timestamp(year=int(y), month=12, day=31)
        codes = co_codes.get(int(co), [])
        act = active_at(codes, yend)
        rule = "名录年度代码"
        sym_use = sym_nl
        if act and sym_nl not in act:
            sym_use = sorted(act)[0]
            rule = "按年末在上市代码修正"
        elif not act:
            rule = "年末无在上市代码（沿用名录代码）"
        chosen.append((sym_use, ",".join(act), rule))
    grid["valid_symbol"] = [x[0] for x in chosen]
    grid["active_codes_yearend"] = [x[1] for x in chosen]
    grid["code_rule"] = [x[2] for x in chosen]

    # ---------- 3. 三表合并 + 按有效代码匹配 ----------
    bs_use = bs[["stkcd", "accper", "short_name", "total_assets", "total_liabilities",
                 "total_current_assets", "total_current_liabilities", "total_equity"]]
    is_use = is_[["stkcd", "accper", "revenue", "operating_profit", "net_profit"]]
    cf_use = cf[["stkcd", "accper", "cfo_net"]]
    fin = bs_use.merge(is_use, on=["stkcd", "accper"], how="left")
    fin = fin.merge(cf_use, on=["stkcd", "accper"], how="left")
    fin["year"] = fin["accper"].str[:4].astype(int)
    fin["stkcd"] = fin["stkcd"].astype(str).str.zfill(6)
    # v1.5：保留含 2011 的完整面板用于计算 2012 年滞后/变化量；主建模表仍只保留 2012—2025
    fin_all = fin.copy()
    fin = fin[fin["year"].between(YEAR_MIN, YEAR_MAX)].copy()

    # 未匹配名录的财报代码（缺名录）→ 明细另存
    nl_symbols = set(nl["symbol"].unique())
    log = fin["stkcd"].map(lambda s: s in nl_symbols)
    unmapped = fin[~log]
    if len(unmapped):
        for code, g in unmapped.groupby("stkcd"):
            detail_rows.append({
                "异常类型": "缺名录（财报代码无法映射 ListedCoID）",
                "listed_co_id": "", "symbol": code, "year": "",
                "明细": f"行数={len(g)}; 年份={int(g['year'].min())}-{int(g['year'].max())}; "
                        f"简称={g['short_name'].dropna().iloc[-1] if g['short_name'].notna().any() else ''}",
            })
    print(f"  财报合计 {len(fin)} 行；缺名录代码 {unmapped['stkcd'].nunique()} 个 / {len(unmapped)} 行（不入建模表）")

    n_before = len(fin)
    m = fin.merge(grid[["listed_co_id", "year", "valid_symbol", "nl_symbol", "IndustryCode",
                        "IndustryName", "active_codes_yearend", "code_rule"]],
                  left_on=["stkcd", "year"], right_on=["valid_symbol", "year"], how="inner")
    print(f"  按「公司—年度有效代码」匹配: {n_before} -> {len(m)} 行 / {m['listed_co_id'].nunique()} 主体")
    assert m.duplicated(["listed_co_id", "year"]).sum() == 0, "唯一键 (ListedCoID, year) 重复"

    # 多代码主体逐年明细（6 家）
    for co in sorted(multi_cos):
        codes = multi_cos[co]
        for y in range(YEAR_MIN, YEAR_MAX + 1):
            fin_codes = sorted(set(fin.loc[(fin["stkcd"].isin(codes)) & (fin["year"] == y), "stkcd"]))
            g = grid[(grid["listed_co_id"] == co) & (grid["year"] == y)]
            if g.empty:
                continue
            r = g.iloc[0]
            detail_rows.append({
                "异常类型": "多代码主体逐年选码", "listed_co_id": co,
                "symbol": r["valid_symbol"], "year": int(y),
                "明细": f"名录年度代码={r['nl_symbol']}; 财报候选={','.join(fin_codes)}; "
                        f"年末在上市={r['active_codes_yearend'] or '无'}; 选用={r['valid_symbol']}; 规则={r['code_rule']}",
            })
    print(f"  多代码主体: {len(multi_cos)} 家 → {', '.join(f'{c}({len(v)}码)' for c, v in multi_cos.items())}")

    m = m.copy()
    m["symbol"] = m["stkcd"]
    m["board"] = m["symbol"].map(board_of)
    m["is_financial"] = m["IndustryCode"].astype(str).str.startswith("J")

    # ---------- 4. 计算 12 项特征（同 v1.1 第⑤条，单位=元） ----------
    m = m.sort_values(["listed_co_id", "year"])
    m["roa"] = m["net_profit"] / m["total_assets"].where(m["total_assets"] > 0)
    m["opm"] = m["operating_profit"] / m["revenue"].where(m["revenue"] > 0)
    m["lev"] = m["total_liabilities"] / m["total_assets"].where(m["total_assets"] > 0)
    m["wc_ta"] = (m["total_current_assets"] - m["total_current_liabilities"]) / \
        m["total_assets"].where(m["total_assets"] > 0)
    m["ocf_ta"] = m["cfo_net"] / m["total_assets"].where(m["total_assets"] > 0)
    m["ocf_td"] = m["cfo_net"] / m["total_liabilities"].where(m["total_liabilities"] > 0)
    m["size"] = np.log(m["total_assets"].where(m["total_assets"] > 0) / 1_000_000)

    prev_cols = ["listed_co_id", "year", "total_assets", "revenue", "roa", "lev", "ocf_ta"]
    prev = m[prev_cols].copy()
    prev["year"] = prev["year"] + 1
    # v1.5：2011 年财报作为 2012 年的滞后基期（仅在 2012 行使用；2013 起仍用 m 内相邻年）
    f11 = fin_all[fin_all["year"] == 2011].copy()
    if len(f11):
        f11["roa"] = f11["net_profit"] / f11["total_assets"].where(f11["total_assets"] > 0)
        f11["lev"] = f11["total_liabilities"] / f11["total_assets"].where(f11["total_assets"] > 0)
        f11["ocf_ta"] = f11["cfo_net"] / f11["total_assets"].where(f11["total_assets"] > 0)
        code2co = (m.loc[m["year"] == 2012, ["stkcd", "listed_co_id"]]
                   .drop_duplicates("stkcd").set_index("stkcd")["listed_co_id"].to_dict())
        f11["listed_co_id"] = f11["stkcd"].map(code2co)
        f11 = f11.dropna(subset=["listed_co_id"]).drop_duplicates("listed_co_id")
        p11 = f11[["listed_co_id", "year", "total_assets", "revenue", "roa", "lev", "ocf_ta"]].copy()
        p11["year"] = 2012
        prev = pd.concat([prev, p11], ignore_index=True)
    prev = prev.drop_duplicates(["listed_co_id", "year"], keep="last")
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

    # ---------- 5. 首次戴帽事件（v1.3：540 表）+ 退出名单（422 家） ----------
    lab_path = DATA / "processed" / "st_first_events.csv"
    lab = pd.read_csv(lab_path, encoding="utf-8-sig")
    lab["listed_co_id"] = lab["listed_co_id"].astype(int)
    lab["first_st_date"] = pd.to_datetime(lab["first_st_date"], errors="coerce")
    first = lab.drop_duplicates("listed_co_id").copy()
    first["first_st_reason"] = first["reason_class"] if "reason_class" in first.columns else None
    first = first[["listed_co_id", "first_st_date", "first_st_reason"]]
    print(f"  事件标签表 {lab_path.name}: {len(first)} 个首次戴帽事件（v1.3 定稿：终身首次·1998 起全历史）")
    print("  首次事件原因分布（reason_class）:\n" + first["first_st_reason"].value_counts().to_string())

    excl_path = DATA / "processed" / "excluded_pre2014_st_mainboard.csv"
    excl = pd.read_csv(excl_path, encoding="utf-8-sig")
    excl_ids = set(excl["listed_co_id"].astype(int))
    print(f"  退出名单 {excl_path.name}: {len(excl_ids)} 家（2014 前已戴帽且在原主样本内）")

    m = m.merge(first, on="listed_co_id", how="left")
    m["is_excluded_pre2014"] = m["listed_co_id"].isin(excl_ids)

    # ---------- 6. 主体层面上市/退市状态（评分日 dt 是否在险） ----------
    co_interval = {}
    for co, codes in co_codes.items():
        pairs = []
        for c in codes:
            ld = list_map.get(c, pd.NaT)
            dd = delist_map.get(c, pd.NaT)
            pairs.append((ld, dd))
        lds = [x[0] for x in pairs if pd.notna(x[0])]
        dds = [x[1] for x in pairs if pd.notna(x[1])]
        co_interval[co] = {
            "listing_date": min(lds) if lds else pd.NaT,
            "delist_date": max(dds) if (len(dds) == len(pairs) and dds) else pd.NaT,
            "pairs": pairs,
        }

    m["dt_ts"] = pd.to_datetime((m["year"] + 1).astype(str) + "-04-30")
    m["listing_date"] = m["listed_co_id"].map(lambda c: co_interval[c]["listing_date"])
    m["delist_date"] = m["listed_co_id"].map(lambda c: co_interval[c]["delist_date"])

    def timing_of(co, dt):
        pairs = co_interval[co]["pairs"]
        if any(pd.notna(ld) and ld <= dt and (pd.isna(dd) or dd > dt) for ld, dd in pairs):
            return "正常"
        if all(pd.isna(ld) or ld > dt for ld, dd in pairs):
            return "评分日尚未上市"
        return "评分日前已退市"

    m["timing_status"] = [timing_of(int(c), d) for c, d in zip(m["listed_co_id"], m["dt_ts"])]

    # ---------- 7. 年报实际披露日（IAR_Rept，Reptyp=4）：按有效代码 + 报告期 ----------
    iar = iar[iar["Reptyp"] == 4].copy()
    iar["symbol"] = iar["Stkcd"].astype(str).str.zfill(6)
    iar["accper"] = pd.to_datetime(iar["Accper"], errors="coerce").dt.strftime("%Y-%m-%d")
    iar["disclose_date"] = pd.to_datetime(iar["Annodt"], errors="coerce")
    iar = iar.dropna(subset=["symbol", "accper", "disclose_date"])
    iar["year"] = iar["accper"].str[:4].astype(int)
    dup_disc = int(iar.duplicated(["symbol", "accper"]).sum())
    disc_map = iar.drop_duplicates(["symbol", "accper"]).set_index(
        ["symbol", "accper"])["disclose_date"].to_dict()
    print(f"  年报披露日表: {len(iar)} 行（Reptyp=4），(代码,报告期) 重复 {dup_disc}，"
          f"日期 {iar['disclose_date'].min():%Y-%m-%d}—{iar['disclose_date'].max():%Y-%m-%d}")

    acc_key = m["year"].astype(str) + "-12-31"
    m["disclose_date"] = [disc_map.get((s_, d_)) for s_, d_ in zip(m["symbol"], acc_key)]
    m["disclose_date"] = pd.to_datetime(m["disclose_date"])
    m["disclosure_status"] = "提前公布"
    m.loc[m["disclose_date"].notna() & (m["disclose_date"] == m["dt_ts"]), "disclosure_status"] = "当日公布"
    m.loc[m["disclose_date"].notna() & (m["disclose_date"] > m["dt_ts"]), "disclosure_status"] = "晚报"
    m.loc[m["disclose_date"].isna(), "disclosure_status"] = "无披露日"

    # ---------- 7b. 双侧未匹配记录（财报/建模面板 ↔ IAR 披露表） ----------
    panel_keys = set(zip(m["symbol"], acc_key))
    iar_in = iar[iar["year"].between(YEAR_MIN, YEAR_MAX)]
    iar_keys = set(zip(iar_in["symbol"], iar_in["accper"]))
    left = m.loc[m["disclose_date"].isna(), ["listed_co_id", "symbol", "year", "short_name",
                                             "timing_status", "board"]].copy()
    left["side"] = "财报/建模面板有、披露表无匹配"
    left["accper"] = left["year"].astype(str) + "-12-31"
    left["Annodt"] = ""
    left = left.rename(columns={"listed_co_id": "listed_co_id"})[
        ["side", "listed_co_id", "symbol", "accper", "year", "short_name", "timing_status", "board", "Annodt"]]
    right_rows = iar_in[[(s, a) not in panel_keys for s, a in zip(iar_in["symbol"], iar_in["accper"])]].copy()
    right_rows["side"] = "披露表有、财报/建模面板无匹配"
    right_rows["listed_co_id"] = ""
    right_rows["short_name"] = ""
    right_rows["timing_status"] = ""
    right_rows["board"] = ""
    right_rows["year"] = right_rows["year"]
    right_rows["Annodt"] = right_rows["disclose_date"].dt.strftime("%Y-%m-%d")
    right_rows = right_rows[["side", "listed_co_id", "symbol", "accper", "year", "short_name",
                             "timing_status", "board", "Annodt"]]
    unmatched = pd.concat([left, right_rows], ignore_index=True)
    unmatched_path = OUT / "机器学习-lpc-披露日未匹配记录.csv"
    unmatched.to_csv(unmatched_path, index=False)
    print(f"  披露日未匹配: 财报有/披露无 {len(left)} 行；披露有/财报无（2012—2025）{len(right_rows)} 行"
          f" → {unmatched_path.name}")

    # ---------- 8. 样本范围过滤（按年板块 + 按年金融业） ----------
    n0 = len(m)
    m = m[m["board"] != "DROP"].copy()                       # 剔北交所/新三板/B股（按当年代码）
    n1 = len(m)
    m = m[~m["is_financial"]].copy()                          # 剔金融业（按当年行业）
    n2 = len(m)
    m["is_main_board"] = m["board"].isin(["SH_main", "SZ_main"])   # 当年为沪深主板
    m["in_main_sample"] = m["is_main_board"] & ~m["is_excluded_pre2014"]
    m["dt"] = m["dt_ts"].dt.strftime("%Y-%m-%d")
    m["end_date"] = m["year"].astype(str) + "-12-31"
    print(f"  过滤: 匹配面板 {n0} → 剔板块(DROP) {n1} → 剔金融业(按年) {n2}")
    n_nl = int((m["timing_status"] == "评分日尚未上市").sum())
    n_dl = int((m["timing_status"] == "评分日前已退市").sum())
    print(f"  时点标记（保留在表内，由步骤2 置标签 NaN 剔除）: 评分日尚未上市 {n_nl} 行；评分日前已退市 {n_dl} 行")
    print("  披露时点分布:", m["disclosure_status"].value_counts().to_dict())
    print(f"  退出名单标记（422 家中实际落在表内）: {int(m['is_excluded_pre2014'].sum())} 行 / "
          f"{m.loc[m['is_excluded_pre2014'], 'listed_co_id'].nunique()} 家")
    print(f"  主样本（沪深主板非金融、非退出名单）: {int(m['in_main_sample'].sum())} 行 / "
          f"{m.loc[m['in_main_sample'], 'listed_co_id'].nunique()} 主体；"
          f"扩展（双创非金融）: {int((~m['is_excluded_pre2014'] & m['board'].isin(['ChiNext', 'STAR'])).sum())} 行 / "
          f"{m.loc[~m['is_excluded_pre2014'] & m['board'].isin(['ChiNext', 'STAR']), 'listed_co_id'].nunique()} 主体")
    if n_nl:
        print("    尚未上市（按代码）:", m.loc[m["timing_status"] == "评分日尚未上市", "symbol"].value_counts().to_dict())
    if n_dl:
        print("    已退市（按代码）:", m.loc[m["timing_status"] == "评分日前已退市", "symbol"].value_counts().to_dict())

    # ---------- 9. 输出 ----------
    cols = [
        "listed_co_id", "symbol", "short_name", "year", "end_date", "dt",
        "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
        "ocf_ta", "ocf_td", "d_roa", "d_lev", "d_ocf_ta",
        "first_st_date", "first_st_reason", "board", "IndustryCode", "IndustryName",
        "listing_date", "delist_date", "timing_status",
        "disclose_date", "disclosure_status", "is_main_board",
        "is_excluded_pre2014", "in_main_sample",
    ]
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

    detail = pd.DataFrame(detail_rows, columns=["异常类型", "listed_co_id", "symbol", "year", "明细"])
    detail_path = OUT / "机器学习-lpc-多代码与名录异常明细.csv"
    detail.to_csv(detail_path, index=False)
    print(f"\n多代码与名录异常明细: {detail_path}（{len(detail)} 行）")
    print(detail["异常类型"].value_counts().to_string())


if __name__ == "__main__":
    main()
