# -*- coding: utf-8 -*-
"""独立重建并核验 v1.3 主样本（陈铭超，2026-12-17）。

目的
----
不从队友的结果表反推计数，而是从固定原始输入重新连接，独立复现 v1.3 的
「公司—年度」样本框架与 12 项财务特征，并与林沛成 2026-12-16 的
`机器学习-lpc-建模表_带标签.csv` 逐行核对。

口径依据
--------
- docs/研究口径约定_v1.2.md：样本范围、披露时点、第二窗与特征设定。
- docs/研究口径约定_v1.3.md：540 例终身首次事件；退出名单按全历史首次在 2014 年前且落入当前主板候选生成（2026-12-17 更正后 422 家 / 5,510 行）。
- 课程《04-2》六项质量标准；《04-3》唯一键、连接、双侧差集与样本变化；
  《04-4》先写公式与有效条件再计算；《04-5》企业+报告年唯一、年度滞后、
  严格区分缺期与缺值、以实际公布时间做信息可得性判断。

本脚本只读原始输入；所有结果写入 --out-dir，不修改原始文件或队友分支。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

YEAR_MIN, YEAR_MAX = 2012, 2025
FEATURES = [
    "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
    "ocf_ta", "ocf_td", "d_roa", "d_lev", "d_ocf_ta",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sym6(v) -> str:
    """把证券代码统一为六位文本。"""
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    if re.fullmatch(r"\d{1,6}", s):
        s = s.zfill(6)
    return s


def board_of(sym: str) -> str:
    if sym.startswith(("600", "601", "603", "605")):
        return "SH_main"
    if sym.startswith(("000", "001", "002", "003")):
        return "SZ_main"
    if sym.startswith(("300", "301", "302")):
        return "ChiNext"
    if sym.startswith(("688", "689")):
        return "STAR"
    return "DROP"


def read_excel_table(path: Path, dtype=None) -> pd.DataFrame:
    kw = {"header": 0, "skiprows": [1, 2]}
    if dtype:
        kw["dtype"] = dtype
    df = pd.read_excel(path, **kw)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_inputs(fin_dir: Path, raw_dir: Path) -> dict[str, pd.DataFrame]:
    read = {}
    for key, name in [
        ("bs", "fs_combas_annual.parquet"),
        ("inc", "fs_comins_annual.parquet"),
        ("cf", "fs_comscfd_annual.parquet"),
    ]:
        d = pd.read_parquet(fin_dir / name)
        d["stkcd"] = d["stkcd"].map(sym6)
        assert not d.duplicated(["stkcd", "accper"]).any(), f"{name} 主键重复"
        d["year"] = pd.to_datetime(d["accper"]).dt.year.astype(int)
        assert d["year"].between(YEAR_MIN, YEAR_MAX).all()
        read[key] = d
    read["nl"] = read_excel_table(raw_dir / "STK_LISTEDCOINFOANL.xlsx")
    read["cg"] = read_excel_table(raw_dir / "CG_Co.xlsx", {"Stkcd": str})
    read["tr"] = read_excel_table(raw_dir / "TRDNEW_Co.xlsx", {"Stkcd": str})
    read["iar"] = read_excel_table(raw_dir / "IAR_Rept.xlsx", {"Stkcd": str})
    read["events"] = pd.read_csv(fin_dir / "st_first_events.csv", encoding="utf-8-sig")
    read["excluded"] = pd.read_csv(
        fin_dir / "excluded_pre2014_st_mainboard.csv", encoding="utf-8-sig"
    )
    return read


def build_grid(nl: pd.DataFrame, cg: pd.DataFrame, tr: pd.DataFrame):
    """构造 2012—2025 公司—年度网格，并按年末有效代码确定证券代码。"""
    nl = nl.copy()
    nl["symbol"] = nl["Symbol"].map(sym6)
    nl["year"] = pd.to_datetime(nl["EndDate"]).dt.year.astype(int)
    nl["is_financial"] = nl["IndustryCode"].astype(str).str.startswith("J")
    assert not nl.duplicated(["ListedCoID", "year"]).any(), "名录公司—年度重复"

    cg = cg.copy()
    cg["symbol"] = cg["Stkcd"].map(sym6)
    cg["listing_date"] = pd.to_datetime(cg["ListedDate"], errors="coerce")
    dup_cg = cg["symbol"].duplicated().sum()
    cg = cg.drop_duplicates("symbol")
    list_map = cg.set_index("symbol")["listing_date"].to_dict()

    tr = tr.copy()
    tr["symbol"] = tr["Stkcd"].map(sym6)
    tr["delist_date"] = pd.to_datetime(tr["DelistedDate"], errors="coerce")
    dup_tr = tr["symbol"].duplicated().sum()
    tr = tr.drop_duplicates("symbol")
    delist_map = tr.set_index("symbol")["delist_date"].to_dict()

    co_codes = {
        int(co): sorted(set(d["symbol"]))
        for co, d in nl.groupby("ListedCoID")
    }

    def active_at(codes, dt):
        out = []
        for c in codes:
            ld = list_map.get(c, pd.NaT)
            dd = delist_map.get(c, pd.NaT)
            if pd.notna(ld) and ld <= dt and (pd.isna(dd) or dd > dt):
                out.append(c)
        return out

    rows = []
    for co, d in nl.groupby("ListedCoID"):
        idx = (
            d.set_index("year")[["symbol", "IndustryCode", "IndustryName"]]
            .reindex(range(YEAR_MIN, YEAR_MAX + 1))
        )
        idx["roster_imputed"] = idx["symbol"].isna()
        idx[["symbol", "IndustryCode", "IndustryName"]] = (
            idx[["symbol", "IndustryCode", "IndustryName"]].ffill().bfill()
        )
        idx["listed_co_id"] = int(co)
        idx["year"] = idx.index
        rows.append(idx.reset_index(drop=True))
    grid = pd.concat(rows, ignore_index=True).rename(columns={"symbol": "nl_symbol"})

    valid_rows = []
    for co, y, sym_nl in zip(grid["listed_co_id"], grid["year"], grid["nl_symbol"]):
        yend = pd.Timestamp(year=int(y), month=12, day=31)
        codes = co_codes.get(int(co), [])
        act = active_at(codes, yend)
        sym_use = sym_nl
        rule = "名录年度代码"
        if act and sym_nl not in act:
            sym_use = sorted(act)[0]
            rule = "按年末在上市代码修正"
        elif not act:
            rule = "年末无在上市代码（沿用名录代码）"
        valid_rows.append((sym_use, ",".join(act), rule))

    grid["valid_symbol"] = [x[0] for x in valid_rows]
    grid["active_codes_yearend"] = [x[1] for x in valid_rows]
    grid["code_rule"] = [x[2] for x in valid_rows]
    assert not grid.duplicated(["valid_symbol", "year"]).any(), "有效代码—年度重复"
    meta = {
        "roster_rows": int(len(nl)),
        "roster_symbols": int(nl["symbol"].nunique()),
        "roster_subjects": int(nl["ListedCoID"].nunique()),
        "roster_years": [int(nl["year"].min()), int(nl["year"].max())],
        "roster_missing_year_rows_filled": int(grid["roster_imputed"].sum()),
        "roster_missing_year_by_year_filled": {
            str(k): int(v) for k, v in grid.loc[grid["roster_imputed"], "year"].value_counts().sort_index().items()
        },
        "multi_code_subjects": int(sum(len(v) > 1 for v in co_codes.values())),
        "cg_symbol_duplicates_dropped": int(dup_cg),
        "tr_symbol_duplicates_dropped": int(dup_tr),
        "code_rule_counts": grid["code_rule"].value_counts().to_dict(),
    }
    return grid, co_codes, list_map, delist_map, meta


def build_panel(read: dict[str, pd.DataFrame], grid: pd.DataFrame):
    bs, inc, cf = read["bs"], read["inc"], read["cf"]
    fin = bs[
        [
            "stkcd", "accper", "year", "short_name", "total_assets",
            "total_liabilities", "total_current_assets", "total_current_liabilities",
            "total_equity",
        ]
    ].merge(
        inc[["stkcd", "accper", "revenue", "operating_profit", "net_profit"]],
        on=["stkcd", "accper"], how="left", validate="1:1", indicator="_m_inc",
    ).merge(
        cf[["stkcd", "accper", "cfo_net"]],
        on=["stkcd", "accper"], how="left", validate="1:1", indicator="_m_cf",
    )
    n_fin = len(fin)
    n_inc_unmatched = int((fin["_m_inc"] != "both").sum())
    n_cf_unmatched = int((fin["_m_cf"] != "both").sum())
    fin = fin.drop(columns=["_m_inc", "_m_cf"])

    m = fin.merge(
        grid[
            [
                "listed_co_id", "year", "valid_symbol", "nl_symbol",
                "IndustryCode", "IndustryName", "active_codes_yearend", "code_rule",
            ]
        ],
        left_on=["stkcd", "year"], right_on=["valid_symbol", "year"],
        how="inner", validate="many_to_one",
    )
    unmapped = fin.merge(
        grid[["valid_symbol", "year"]].rename(columns={"valid_symbol": "stkcd"}),
        on=["stkcd", "year"], how="left", indicator=True,
    )
    n_unmapped = int((unmapped["_merge"] == "left_only").sum())
    assert not m.duplicated(["listed_co_id", "year"]).any(), "主体—年度重复"
    m = m.copy()
    m["symbol"] = m["stkcd"]
    m["board"] = m["symbol"].map(board_of)
    m["is_financial"] = m["IndustryCode"].astype(str).str.startswith("J")
    counts = {
        "bs_rows": int(len(bs)),
        "fin_rows": int(n_fin),
        "inc_unmatched": n_inc_unmatched,
        "cf_unmatched": n_cf_unmatched,
        "panel_rows": int(len(m)),
        "panel_subjects": int(m["listed_co_id"].nunique()),
        "panel_years": [int(m["year"].min()), int(m["year"].max())],
        "unmatched_fin_rows": n_unmapped,
    }
    return m, counts


def compute_features(m: pd.DataFrame) -> pd.DataFrame:
    m = m.sort_values(["listed_co_id", "year"]).copy()
    ta = m["total_assets"].where(m["total_assets"] > 0)
    m["roa"] = m["net_profit"] / ta
    m["opm"] = m["operating_profit"] / m["revenue"].where(m["revenue"] > 0)
    m["lev"] = m["total_liabilities"] / ta
    m["wc_ta"] = (
        m["total_current_assets"] - m["total_current_liabilities"]
    ) / ta
    m["ocf_ta"] = m["cfo_net"] / ta
    m["ocf_td"] = m["cfo_net"] / m["total_liabilities"].where(m["total_liabilities"] > 0)
    m["size"] = np.log(ta / 1_000_000)

    prev = m[
        ["listed_co_id", "year", "total_assets", "revenue", "roa", "lev", "ocf_ta"]
    ].copy()
    prev["year"] = prev["year"] + 1
    prev = prev.rename(
        columns={
            "total_assets": "total_assets_prev",
            "revenue": "revenue_prev",
            "roa": "roa_prev",
            "lev": "lev_prev",
            "ocf_ta": "ocf_ta_prev",
        }
    )
    m = m.merge(prev, on=["listed_co_id", "year"], how="left", validate="1:1")
    avg_ta = (m["total_assets"] + m["total_assets_prev"]) / 2
    m["aturn"] = m["revenue"] / avg_ta.where(avg_ta > 0)
    m["rev_growth"] = m["revenue"] / m["revenue_prev"].where(m["revenue_prev"] > 0) - 1
    m["d_roa"] = m["roa"] - m["roa_prev"]
    m["d_lev"] = m["lev"] - m["lev_prev"]
    m["d_ocf_ta"] = m["ocf_ta"] - m["ocf_ta_prev"]
    return m


def attach_events_and_flags(
    m: pd.DataFrame, events: pd.DataFrame, excluded: pd.DataFrame
) -> pd.DataFrame:
    lab = events.copy()
    lab["listed_co_id"] = lab["listed_co_id"].astype(int)
    lab["first_st_date"] = pd.to_datetime(lab["first_st_date"], errors="coerce")
    first = lab.drop_duplicates("listed_co_id")[
        ["listed_co_id", "first_st_date", "reason_class"]
    ].rename(columns={"reason_class": "first_st_reason"})
    m = m.merge(first, on="listed_co_id", how="left", validate="many_to_one")
    ex_ids = set(excluded["listed_co_id"].astype(int))
    m["is_excluded_pre2014"] = m["listed_co_id"].isin(ex_ids)
    return m


def attach_timing_and_disclosure(
    m: pd.DataFrame,
    co_codes: dict[int, list[str]],
    list_map: dict,
    delist_map: dict,
    iar_raw: pd.DataFrame,
) -> pd.DataFrame:
    dt = pd.to_datetime((m["year"] + 1).astype(str) + "-04-30")
    m = m.copy()
    m["dt_ts"] = dt

    def timing_of(co: int, d: pd.Timestamp) -> str:
        pairs = []
        for c in co_codes.get(int(co), []):
            pairs.append((list_map.get(c, pd.NaT), delist_map.get(c, pd.NaT)))
        if any(
            pd.notna(ld) and ld <= d and (pd.isna(dd) or dd > d)
            for ld, dd in pairs
        ):
            return "正常"
        if all(pd.isna(ld) or ld > d for ld, dd in pairs):
            return "评分日尚未上市"
        return "评分日前已退市"

    m["timing_status"] = [
        timing_of(int(c), d) for c, d in zip(m["listed_co_id"], m["dt_ts"])
    ]

    iar = iar_raw[iar_raw["Reptyp"].astype(str).str.strip() == "4"].copy()
    iar["symbol"] = iar["Stkcd"].map(sym6)
    iar["accper"] = pd.to_datetime(iar["Accper"], errors="coerce").dt.strftime("%Y-%m-%d")
    iar["disclose_date"] = pd.to_datetime(iar["Annodt"], errors="coerce")
    iar = iar.dropna(subset=["symbol", "accper", "disclose_date"])
    dup_disc = int(iar.duplicated(["symbol", "accper"]).sum())
    disc_map = (
        iar.drop_duplicates(["symbol", "accper"])
        .set_index(["symbol", "accper"])["disclose_date"]
        .to_dict()
    )
    acc_key = m["year"].astype(str) + "-12-31"
    m["disclose_date"] = pd.to_datetime(
        [disc_map.get((s, a)) for s, a in zip(m["symbol"], acc_key)]
    )
    m["disclosure_status"] = "提前公布"
    m.loc[m["disclose_date"].notna() & (m["disclose_date"] == m["dt_ts"]), "disclosure_status"] = "当日公布"
    m.loc[m["disclose_date"].notna() & (m["disclose_date"] > m["dt_ts"]), "disclosure_status"] = "晚报"
    m.loc[m["disclose_date"].isna(), "disclosure_status"] = "无披露日"
    return m, {"iar_annual_rows": int(len(iar)), "iar_dup_symbol_accper": dup_disc}


def apply_scope(m: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n0 = len(m)
    m = m[m["board"] != "DROP"].copy()
    n1 = len(m)
    m = m[~m["is_financial"]].copy()
    n2 = len(m)
    m["is_main_board"] = m["board"].isin(["SH_main", "SZ_main"])
    m["in_main_sample"] = m["is_main_board"] & ~m["is_excluded_pre2014"]
    counts = {
        "after_code_match": int(n0),
        "after_drop_board": int(n1),
        "after_drop_financial": int(n2),
        "boards_after_scope": m["board"].value_counts().to_dict(),
        "main_board_pre_exclusion_rows": int(m["is_main_board"].sum()),
        "main_board_pre_exclusion_subjects": int(
            m.loc[m["is_main_board"], "listed_co_id"].nunique()
        ),
        "excluded_flag_rows": int(m["is_excluded_pre2014"].sum()),
        "excluded_flag_subjects": int(
            m.loc[m["is_excluded_pre2014"], "listed_co_id"].nunique()
        ),
        "main_sample_rows": int(m["in_main_sample"].sum()),
        "main_sample_subjects": int(
            m.loc[m["in_main_sample"], "listed_co_id"].nunique()
        ),
    }
    return m, counts


def compare_with_lpc(mine: pd.DataFrame, lpc_csv: Path) -> dict:
    cols = [
        "listed_co_id", "year", "symbol", "board", "IndustryCode", "IndustryName",
        "is_main_board", "is_excluded_pre2014", "in_main_sample",
        "timing_status", "disclosure_status", "first_st_date", "first_st_reason",
    ] + FEATURES
    lpc = pd.read_csv(lpc_csv, dtype={"symbol": str}, low_memory=False)
    key = ["listed_co_id", "year"]
    a = mine.sort_values(key).reset_index(drop=True)
    b = lpc.sort_values(key).reset_index(drop=True)
    res = {
        "mine_rows": int(len(a)),
        "lpc_rows": int(len(b)),
        "mine_subjects": int(a["listed_co_id"].nunique()),
        "lpc_subjects": int(b["listed_co_id"].nunique()),
    }
    if len(a) != len(b) or a[key].duplicated().any() or b[key].duplicated().any():
        res["key_sets_equal"] = False
        return res
    res["key_sets_equal"] = bool((a[key].values == b[key].values).all())
    diffs = {}
    mism_rows = np.zeros(len(a), dtype=bool)
    for c in cols:
        if c not in b.columns:
            diffs[c] = "missing_in_lpc"
            continue
        if c in FEATURES:
            x = pd.to_numeric(a[c], errors="coerce").to_numpy()
            y = pd.to_numeric(b[c], errors="coerce").to_numpy()
            both_nan = np.isnan(x) & np.isnan(y)
            eq = np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True) | both_nan
            diffs[c] = int((~eq).sum())
        elif pd.api.types.is_datetime64_any_dtype(a[c]):
            x = pd.to_datetime(a[c], errors="coerce")
            y = pd.to_datetime(b[c], errors="coerce")
            diffs[c] = int((~((x == y) | (x.isna() & y.isna()))).sum())
        else:
            x = a[c].fillna("").astype(str).str.strip()
            y = b[c].fillna("").astype(str).str.strip()
            diffs[c] = int((x != y).sum())
            if diffs[c]:
                mism_rows |= (x != y)
    res["column_mismatches"] = diffs
    res["mismatch_rows_any_column"] = int(mism_rows.sum())
    res["all_columns_match"] = all(v == 0 for v in diffs.values())
    res["expected_diff_note"] = (
        "与林沛成 12-16 表相比，若仅 is_excluded_pre2014 与 in_main_sample 各差 54 行，"
        "即为本次新增 9 家 2014 前已戴帽退出所致；其余字段应完全一致"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fin-dir", required=True, help="含三张 parquet、事件表、退出名单的目录")
    ap.add_argument("--raw-dir", required=True, help="含名录、CG_Co、TRDNEW_Co、IAR_Rept 的目录")
    ap.add_argument("--lpc-model", required=True, help="林沛成 12-16 v1.3 建模表 CSV（按 413 旧名单生成，用于核对除更正列外字段）")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    fin_dir, raw_dir, out_dir = Path(args.fin_dir), Path(args.raw_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        fin_dir / "fs_combas_annual.parquet",
        fin_dir / "fs_comins_annual.parquet",
        fin_dir / "fs_comscfd_annual.parquet",
        fin_dir / "st_first_events.csv",
        fin_dir / "excluded_pre2014_st_mainboard.csv",
        raw_dir / "STK_LISTEDCOINFOANL.xlsx",
        raw_dir / "CG_Co.xlsx",
        raw_dir / "TRDNEW_Co.xlsx",
        raw_dir / "IAR_Rept.xlsx",
        Path(args.lpc_model),
    ]
    hashes = {p.name: sha256(p) for p in inputs}

    read = load_inputs(fin_dir, raw_dir)
    grid, co_codes, list_map, delist_map, meta = build_grid(
        read["nl"], read["cg"], read["tr"]
    )
    panel, panel_counts = build_panel(read, grid)
    panel = compute_features(panel)
    panel = attach_events_and_flags(panel, read["events"], read["excluded"])
    panel, timing_counts = attach_timing_and_disclosure(
        panel, co_codes, list_map, delist_map, read["iar"]
    )
    panel, scope_counts = apply_scope(panel)
    panel = panel.sort_values(["listed_co_id", "year"]).reset_index(drop=True)
    comp = compare_with_lpc(panel, Path(args.lpc_model))

    out_cols = [
        "listed_co_id", "symbol", "short_name", "year", "dt_ts",
        "roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size",
        "ocf_ta", "ocf_td", "d_roa", "d_lev", "d_ocf_ta",
        "first_st_date", "first_st_reason", "board", "IndustryCode", "IndustryName",
        "timing_status", "disclose_date", "disclosure_status",
        "is_main_board", "is_excluded_pre2014", "in_main_sample",
    ]
    out = panel[out_cols].copy()
    out.to_parquet(out_dir / "rebuilt_v13_table.parquet", index=False)
    out.to_csv(out_dir / "rebuilt_v13_table.csv", index=False, encoding="utf-8-sig")

    # 分年、分板块核对表
    m = panel[panel["in_main_sample"]].copy()
    by_year = (
        m.groupby("year")
        .agg(rows=("year", "size"), subjects=("listed_co_id", "nunique"))
        .reset_index()
    )
    by_year.to_csv(out_dir / "rebuilt_main_by_year.csv", index=False, encoding="utf-8-sig")
    by_board = (
        panel[panel["is_main_board"]]
        .assign(sample=lambda x: np.where(x["is_excluded_pre2014"], "退出名单", "主样本"))
        .groupby(["sample", "board"])
        .agg(rows=("year", "size"), subjects=("listed_co_id", "nunique"))
        .reset_index()
    )
    by_board.to_csv(out_dir / "rebuilt_main_by_board.csv", index=False, encoding="utf-8-sig")

    nl_raw = read["nl"].copy()
    nl_raw["symbol"] = nl_raw["Symbol"].map(sym6)
    nl_raw["year"] = pd.to_datetime(nl_raw["EndDate"]).dt.year.astype(int)
    roster_exact = set(zip(nl_raw["ListedCoID"].astype(int), nl_raw["year"]))
    miss_roster = [
        (int(co), int(y)) not in roster_exact
        for co, y in zip(m["listed_co_id"], m["year"])
    ]
    miss_roster_series = pd.Series(miss_roster, index=m.index)
    miss_roster_by_year = {
        str(k): int(v)
        for k, v in m.loc[miss_roster_series, "year"].value_counts().sort_index().items()
    }
    summary = {
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "rules": "v1.3 + 2026-12-17 退出名单修正 (540 events; 422 exclusions incl. 9 newly found pre-2014 ST)",
        "inputs_sha256": hashes,
        "roster_meta": meta,
        "panel_counts": panel_counts,
        "timing_counts": timing_counts,
        "scope_counts": scope_counts,
        "timing_status_main": m["timing_status"].value_counts().to_dict(),
        "disclosure_main": m["disclosure_status"].value_counts().to_dict(),
        "main_rows_missing_roster_exact": int(sum(miss_roster)),
        "main_rows_missing_roster_by_year": miss_roster_by_year,
        "feature_missing_main": m[FEATURES].isna().sum().astype(int).to_dict(),
        "compare_with_lpc": comp,
    }
    (out_dir / "build_checks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
