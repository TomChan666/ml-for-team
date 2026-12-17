# -*- coding: utf-8 -*-
"""v1.3 主样本对账：32,071/2,880（实测） vs 31,901/2,851（v1.3 文档推算）。

输入
----
- `--old-table`：林沛成 v1.2 带标签建模表（commit 729287f 的
  `Code/机器学习-lpc-建模表_带标签.csv`）。
- `--new-table`：林沛成 v1.3 带标签建模表（commit 6ed852d）。
- `--excluded`：v1.3 退出名单 `data/processed/excluded_pre2014_st_mainboard.csv`。
- `--roster`：年度名录 `STK_LISTEDCOINFOANL.xlsx`（解释行业变化）。
- `--out-dir`：输出目录。

口径依据
--------
- 《04-3》inner 取共同样本前先用 anti 明确谁被排除；每次合并后复查键与双侧差集；
  样本变化要逐项解释，不能只看总数。
- 《04-5》企业 + 报告年唯一；缺期与缺值分开；行业/板块按评分时可得信息判断。
- 《04-2》原始保护、过程可复现、结果可核验；本脚本只读输入，结果另存。
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compress_years(years) -> str:
    ys = sorted(int(y) for y in years)
    if not ys:
        return ""
    parts, start, prev = [], ys[0], ys[0]
    for y in ys[1:]:
        if y == prev + 1:
            prev = y
        else:
            parts.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = y
    parts.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def load(path: Path, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"symbol": str}, low_memory=False, **kw)
    d["symbol"] = d["symbol"].astype(str).str.zfill(6)
    return d


def split_counts(df: pd.DataFrame, window: str) -> list[dict]:
    if window == "W1":
        lab, spl = "w1_label", "w1_split"
    elif window == "W2":
        lab, spl = "w2_label", "w2_split"
    elif window == "W2_cond":
        lab, spl = "w2_label_excl", "w2_split"
    else:
        raise ValueError(window)
    rows = []
    for s in ["全部", "train", "valid", "test"]:
        if s == "全部":
            sub = df[df[spl].isin(["train", "valid", "test"])]
        else:
            sub = df[df[spl] == s]
        valid = sub[sub[lab].notna()]
        rows.append(
            {
                "window": window,
                "split": "切分内合计" if s == "全部" else s,
                "n": int(len(valid)),
                "pos": int((valid[lab] == 1).sum()),
                "neg": int((valid[lab] == 0).sum()),
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-table", required=True)
    ap.add_argument("--new-table", required=True)
    ap.add_argument("--excluded", required=True)
    ap.add_argument("--roster", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    old = load(Path(args.old_table))
    new = load(Path(args.new_table))
    excl = pd.read_csv(args.excluded, encoding="utf-8-sig")
    exids = set(excl["listed_co_id"].astype(int))
    key = ["listed_co_id", "year"]

    # 两版表的集合边界
    old_main = old[old["is_main_board"] == True].copy()
    old_kept = old_main[~old_main["listed_co_id"].isin(exids)].copy()
    new_main = new[new["in_main_sample"] == True].copy()
    new_pre = new[new["is_main_board"] == True].copy()
    new_excl = new[new["is_excluded_pre2014"] == True].copy()
    old_excl = old_main[old_main["listed_co_id"].isin(exids)].copy()

    ok = set(map(tuple, old_kept[key].values))
    nk = set(map(tuple, new_main[key].values))
    po = set(map(tuple, old_main[key].values))
    pn = set(map(tuple, new_pre[key].values))

    added = new_main[new_main.set_index(key).index.isin(nk - ok)].copy()
    removed_kept = old_kept[old_kept.set_index(key).index.isin(ok - nk)].copy()
    added_pre = new_pre[new_pre.set_index(key).index.isin(pn - po)].copy()
    removed_pre = old_main[old_main.set_index(key).index.isin(po - pn)].copy()

    # 按年对账
    rows = []
    for y in range(2012, 2026):
        oy, oym, okk = (
            old_main[old_main.year == y],
            old_main[(old_main.year == y) & old_main.listed_co_id.isin(exids)],
            old_kept[old_kept.year == y],
        )
        ny, nym, nex = (
            new_pre[new_pre.year == y],
            new_main[new_main.year == y],
            new_excl[new_excl.year == y],
        )
        rows.append(
            {
                "year": y,
                "old_main_pre_exclusion_rows": int(len(oy)),
                "old_excluded_rows": int(len(oym)),
                "old_kept_rows": int(len(okk)),
                "new_main_pre_exclusion_rows": int(len(ny)),
                "new_excluded_rows": int(len(nex)),
                "new_main_rows": int(len(nym)),
                "diff_new_minus_old_kept": int(len(nym) - len(okk)),
                "added_rows_vs_old_kept": int((added.year == y).sum()),
                "removed_rows_vs_old_main": int((removed_pre.year == y).sum()),
            }
        )
    by_year = pd.DataFrame(rows)
    by_year.to_csv(out_dir / "reconciliation_by_year.csv", index=False, encoding="utf-8-sig")

    # 总体拆分表
    summary = [
        ("旧 v1.2 主板非金融（剔退出名单前）", len(old_main), old_main.listed_co_id.nunique()),
        ("旧 v1.2 退出名单内", len(old_excl), old_excl.listed_co_id.nunique()),
        ("旧 v1.2 主板非金融（剔退出后，即 v1.3 文档推算）", len(old_kept), old_kept.listed_co_id.nunique()),
        ("新 v1.3 主板非金融（剔退出名单前）", len(new_pre), new_pre.listed_co_id.nunique()),
        ("新 v1.3 退出名单内", len(new_excl), new_excl.listed_co_id.nunique()),
        ("新 v1.3 主样本（实测）", len(new_main), new_main.listed_co_id.nunique()),
        ("较旧保留样本新增行", len(added), added.listed_co_id.nunique()),
        ("较旧保留样本减少行", len(removed_kept), removed_kept.listed_co_id.nunique()),
    ]
    sdf = pd.DataFrame(summary, columns=["item", "rows", "subjects"])
    sdf.to_csv(out_dir / "reconciliation_summary.csv", index=False, encoding="utf-8-sig")

    # 新增 29 家主体明细
    nl = pd.read_excel(
        args.roster, header=0, skiprows=[1, 2], dtype={"Symbol": str, "ListedCoID": str}
    )
    nl.columns = [str(c).strip() for c in nl.columns]
    nl["symbol"] = nl["Symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    nl["year"] = pd.to_datetime(nl["EndDate"]).dt.year
    latest = (
        nl.sort_values("year").drop_duplicates("ListedCoID", keep="last")
        .set_index("ListedCoID")
    )

    added_firm_rows = []
    for co, g in added.groupby("listed_co_id"):
        all_row = new[new.listed_co_id == co]
        seq = ", ".join(
            f"{int(r.year)}:{r.IndustryCode}" for r in g.sort_values("year").itertuples()
        )
        lat = latest.loc[str(co)] if str(co) in latest.index else None
        added_firm_rows.append(
            {
                "listed_co_id": int(co),
                "symbol": g.symbol.iloc[0],
                "short_name": g.short_name.iloc[0],
                "board": g.board.iloc[0],
                "n_added_rows": int(len(g)),
                "added_years": compress_years(g.year),
                "industry_sequence_added": seq,
                "roster_latest_year": int(lat["year"]) if lat is not None else None,
                "roster_latest_industry": str(lat["IndustryCode"]) if lat is not None else "",
                "roster_latest_industry_name": str(lat["IndustryName"]) if lat is not None else "",
                "latest_is_financial_J": bool(str(lat["IndustryCode"]).startswith("J")) if lat is not None else None,
                "first_st_date": g.first_st_date.dropna().iloc[0] if g.first_st_date.notna().any() else "",
                "first_st_reason": g.first_st_reason.dropna().iloc[0] if g.first_st_reason.notna().any() else "",
                "w1_pos_rows": int((g.w1_label == 1).sum()),
                "w2_pos_rows": int((g.w2_label == 1).sum()),
                "w1_train_pos_rows": int(((g.w1_split == "train") & (g.w1_label == 1)).sum()),
                "w2_train_pos_rows": int(((g.w2_split == "train") & (g.w2_label == 1)).sum()),
                "in_old_table_any_year": bool((old.listed_co_id == co).any()),
            }
        )
    added_firms = pd.DataFrame(added_firm_rows)
    added_firms.to_csv(
        out_dir / "reconciliation_added_firms_29.csv", index=False, encoding="utf-8-sig"
    )

    # 旧表独有（新表按年行业为 J 后被剔）的 13 行；补名录当年行业以便核对
    removed_pre = removed_pre.copy()
    removed_pre["excluded_pre2014"] = removed_pre["listed_co_id"].isin(exids)
    roster_g = nl[["ListedCoID", "year", "IndustryCode", "IndustryName"]].copy()
    roster_g["ListedCoID"] = pd.to_numeric(roster_g["ListedCoID"], errors="coerce")
    removed_out = removed_pre.merge(
        roster_g, left_on=["listed_co_id", "year"], right_on=["ListedCoID", "year"],
        how="left", suffixes=("_old_v12", "_roster"),
    )
    removed_out = removed_out.rename(columns={
        "IndustryCode_old_v12": "old_v12_industry_code",
        "IndustryName_old_v12": "old_v12_industry_name",
        "IndustryCode_roster": "roster_industry_code",
        "IndustryName_roster": "roster_industry_name",
    })
    removed_out["roster_industry_is_J"] = removed_out["roster_industry_code"].astype(str).str.startswith("J")
    removed_out[
        ["listed_co_id", "symbol", "short_name", "year", "board",
         "old_v12_industry_code", "old_v12_industry_name",
         "roster_industry_code", "roster_industry_name", "roster_industry_is_J",
         "is_main_board", "excluded_pre2014"]
    ].sort_values(["listed_co_id", "year"]).to_csv(
        out_dir / "reconciliation_removed_rows_13.csv", index=False, encoding="utf-8-sig"
    )

    # 新增正值（仅 3 家、6 行）
    pos_rows = added[(added.w1_label == 1) | (added.w2_label == 1)].copy()
    pos_rows[
        ["listed_co_id", "symbol", "short_name", "year", "IndustryCode",
         "first_st_date", "w1_label", "w1_split", "w2_label", "w2_split"]
    ].sort_values(["listed_co_id", "year"]).to_csv(
        out_dir / "reconciliation_added_positive_rows.csv", index=False, encoding="utf-8-sig"
    )

    # 窗口与切分
    rows = []
    for w in ["W1", "W2", "W2_cond"]:
        old_c = pd.DataFrame(split_counts(old_kept, w)).set_index("split")
        new_c = pd.DataFrame(split_counts(new_main, w)).set_index("split")
        for s in ["全部", "train", "valid", "test"]:
            label = "切分内合计" if s == "全部" else s
            rows.append(
                {
                    "window": w, "split": label,
                    "old_n": int(old_c.loc[label, "n"]), "old_pos": int(old_c.loc[label, "pos"]),
                    "new_n": int(new_c.loc[label, "n"]), "new_pos": int(new_c.loc[label, "pos"]),
                    "diff_n": int(new_c.loc[label, "n"] - old_c.loc[label, "n"]),
                    "diff_pos": int(new_c.loc[label, "pos"] - old_c.loc[label, "pos"]),
                }
            )
    splits = pd.DataFrame(rows)
    splits.to_csv(out_dir / "reconciliation_splits.csv", index=False, encoding="utf-8-sig")

    # 全部主样本中标签可用的行（不限于切分年；报告第一二章使用的口径）
    avail_rows = []
    for w, lab in [("W1", "w1_label"), ("W2", "w2_label"), ("W2_cond", "w2_label_excl")]:
        ov = old_kept[old_kept[lab].notna()]
        nv = new_main[new_main[lab].notna()]
        avail_rows.append({
            "window": w, "old_label_available_n": int(len(ov)),
            "old_pos": int((ov[lab] == 1).sum()),
            "new_label_available_n": int(len(nv)),
            "new_pos": int((nv[lab] == 1).sum()),
            "diff_n": int(len(nv) - len(ov)),
            "diff_pos": int((nv[lab] == 1).sum() - (ov[lab] == 1).sum()),
        })
    pd.DataFrame(avail_rows).to_csv(
        out_dir / "reconciliation_label_availability.csv", index=False, encoding="utf-8-sig"
    )

    # W2 条件口径：共有样本中由 0 变 NaN 的 2 行（D1 前退市，v1.3 补剔除）
    oi = old_kept.set_index(key)
    ni = new_main.set_index(key)
    keep_cols = ["w2_label_excl", "w2_split", "symbol", "short_name", "delist_date"]
    keep_cols = [c for c in keep_cols if c in oi.columns or c in ni.columns]
    join_cols_old = [c for c in ["w2_label_excl", "w2_split"] if c in oi.columns]
    join_cols_new = [c for c in ["w2_label_excl", "w2_split", "symbol", "short_name", "delist_date"] if c in ni.columns]
    jj = oi[join_cols_old].join(ni[join_cols_new], how="inner", lsuffix="_old", rsuffix="_new")
    cond_chg = jj[jj["w2_label_excl_old"].notna() & jj["w2_label_excl_new"].isna()].reset_index()
    cond_chg["reason"] = "D1 前退市（首年末前证券退出），v1.3 条件口径 w2_label_excl 剔除记未知"
    cond_chg.to_csv(out_dir / "reconciliation_conditional_adjustments.csv", index=False, encoding="utf-8-sig")

    # 检查断言
    checks = {}
    checks["old_main_rows"] = int(len(old_main))
    checks["old_kept_rows"] = int(len(old_kept))
    checks["new_pre_rows"] = int(len(new_pre))
    checks["new_main_rows"] = int(len(new_main))
    checks["added_rows"] = int(len(added))
    checks["added_firms"] = int(added.listed_co_id.nunique())
    checks["removed_kept_rows"] = int(len(removed_kept))
    checks["removed_pre_rows"] = int(len(removed_pre))
    checks["removed_pre_firms"] = int(removed_pre.listed_co_id.nunique())
    checks["all_removed_pre_are_excluded"] = bool(removed_pre["excluded_pre2014"].all())
    checks["added_firms_absent_old_table"] = bool(~added_firms["in_old_table_any_year"].any())
    checks["added_firms_all_later_financial"] = bool(added_firms["latest_is_financial_J"].all())
    checks["all_added_rows_in_main_sample"] = bool(added["in_main_sample"].all())
    checks["identity_31901_plus_170"] = bool(len(old_kept) + len(added) == len(new_main))
    checks["identity_37527_minus_5456"] = bool(len(new_pre) - len(new_excl) == len(new_main))
    checks["old_excluded_minus_new_excluded"] = int(len(old_excl) - len(new_excl))
    checks["new_only_pos_w1_rows"] = int((added.w1_label == 1).sum())
    checks["new_only_pos_w2_rows"] = int((added.w2_label == 1).sum())
    checks["new_only_pos_firms"] = int(pos_rows.listed_co_id.nunique())
    checks["added_firms_with_any_540_event"] = int((added_firms["first_st_date"].astype(str).str.len() > 0).sum())
    checks["added_firms_with_positive_labels"] = int((added_firms["w1_pos_rows"] + added_firms["w2_pos_rows"] > 0).sum())
    checks["conditional_adjustment_rows"] = int(len(cond_chg))
    checks["inputs_sha256"] = {
        Path(args.old_table).name: sha256(Path(args.old_table)),
        Path(args.new_table).name: sha256(Path(args.new_table)),
        Path(args.excluded).name: sha256(Path(args.excluded)),
    }
    checks["generated_at"] = datetime.datetime.now().astimezone().isoformat()
    (out_dir / "reconciliation_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print("\n新增 29 家：")
    print(added_firms[["listed_co_id", "symbol", "short_name", "n_added_rows",
                       "added_years", "industry_sequence_added",
                       "roster_latest_industry", "w1_pos_rows", "w2_pos_rows"]].to_string(index=False))
    print("\n切分对账：")
    print(splits.to_string(index=False))


if __name__ == "__main__":
    main()
