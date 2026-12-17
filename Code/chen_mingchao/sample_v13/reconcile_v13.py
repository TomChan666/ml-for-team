# -*- coding: utf-8 -*-
"""v1.3 主样本对账（2026-12-17 退出名单 422 更正版）。

结论（422 更正后）：
- v1.2 主板非金融 37,370 行/3,264 家 → 剔 413 家/5,469 行 → 旧保留 31,901 行/2,851 家；
- 新 v1.3 主板候选 37,527 行/3,293 家 → 剔 422 家/5,510 行 → 主样本 32,017 行/2,871 家。
- 相对旧保留样本净增 116 行/20 家：按年行业放回 29 家 170 行，其中 9 家全历史首次戴帽
  在 2014 年前（陈炫烨 2026-12-17 指出），补入退出名单共 54 行，170−54=116、29−9=20。
- 退出名单 5,469→5,510（+41）：新增 9 家 +54 行，减旧表独有 2 家 13 行（按年行业为 J69 已不在面板）。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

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


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"symbol": str}, low_memory=False)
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
            label = "切分内合计"
        else:
            sub = df[df[spl] == s]
            label = s
        valid = sub[sub[lab].notna()]
        rows.append({
            "window": window, "split": label,
            "n": int(len(valid)), "pos": int((valid[lab] == 1).sum()),
            "neg": int((valid[lab] == 0).sum()),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-table", required=True)
    ap.add_argument("--new-table", required=True)
    ap.add_argument("--excluded", required=True)
    ap.add_argument("--roster", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    old = load(Path(args.old_table))
    new = load(Path(args.new_table))
    excl = pd.read_csv(args.excluded, encoding="utf-8-sig")
    exids = set(excl["listed_co_id"].astype(int))
    key = ["listed_co_id", "year"]

    old_main = old[old["is_main_board"] == True].copy()
    old_kept = old_main[~old_main["listed_co_id"].isin(exids)].copy()
    old_excl = old_main[old_main["listed_co_id"].isin(exids)].copy()
    new_pre = new[new["is_main_board"] == True].copy()
    new_excl = new_pre[new_pre["listed_co_id"].isin(exids)].copy()
    new_main = new_pre[~new_pre["listed_co_id"].isin(exids)].copy()
    old_excl_ids = set(old_excl["listed_co_id"].astype(int))
    new_excl_ids = set(new_excl["listed_co_id"].astype(int))
    newly_excl_ids = sorted(new_excl_ids - old_excl_ids)

    ok = set(map(tuple, old_kept[key].values))
    nk = set(map(tuple, new_main[key].values))
    om = set(map(tuple, old_main[key].values))
    np_ = set(map(tuple, new_pre[key].values))
    added_main = new_main[new_main.set_index(key).index.isin(nk - ok)].copy()
    removed_kept = old_kept[old_kept.set_index(key).index.isin(ok - nk)].copy()
    added_pre = new_pre[new_pre.set_index(key).index.isin(np_ - om)].copy()
    removed_pre = old_main[old_main.set_index(key).index.isin(om - np_)].copy()

    rows = []
    for y in range(2012, 2026):
        oy = old_main[old_main.year == y]
        oyk = old_kept[old_kept.year == y]
        oyx = old_excl[old_excl.year == y]
        ny = new_pre[new_pre.year == y]
        nym = new_main[new_main.year == y]
        nyx = new_excl[new_excl.year == y]
        rows.append({
            "year": y,
            "old_main_pre_exclusion_rows": int(len(oy)),
            "old_excluded_rows": int(len(oyx)),
            "old_kept_rows": int(len(oyk)),
            "new_main_pre_exclusion_rows": int(len(ny)),
            "new_excluded_rows": int(len(nyx)),
            "new_main_rows": int(len(nym)),
            "diff_new_minus_old_kept": int(len(nym) - len(oyk)),
            "added_rows_vs_old_kept": int((added_main.year == y).sum()),
            "added_pre_rows_vs_old_main": int((added_pre.year == y).sum()),
            "removed_rows_vs_old_main": int((removed_pre.year == y).sum()),
        })
    by_year = pd.DataFrame(rows)
    by_year.to_csv(out / "reconciliation_by_year.csv", index=False, encoding="utf-8-sig")

    summary = [
        ("旧 v1.2 主板非金融（剔退出名单前）", len(old_main), old_main.listed_co_id.nunique()),
        ("旧 v1.2 退出名单内（413 旧名单）", len(old_excl), old_excl.listed_co_id.nunique()),
        ("旧 v1.2 剔退出后（旧 v1.3 文档推算）", len(old_kept), old_kept.listed_co_id.nunique()),
        ("新 v1.3 主板候选（剔退出名单前）", len(new_pre), new_pre.listed_co_id.nunique()),
        ("新 v1.3 更正的退出名单（422 家）", len(new_excl), new_excl.listed_co_id.nunique()),
        ("新 v1.3 主样本（修正后）", len(new_main), new_main.listed_co_id.nunique()),
        ("较旧 v1.3 推算样本净增行", len(added_main), added_main.listed_co_id.nunique()),
        ("相对旧剔前新增候选行（29 家）", len(added_pre), added_pre.listed_co_id.nunique()),
        ("旧表独有行（剔除退出名单前，2 家）", len(removed_pre), removed_pre.listed_co_id.nunique()),
    ]
    pd.DataFrame(summary, columns=["item", "rows", "subjects"]).to_csv(
        out / "reconciliation_summary.csv", index=False, encoding="utf-8-sig"
    )

    nl = pd.read_excel(args.roster, header=0, skiprows=[1, 2],
                       dtype={"Symbol": str, "ListedCoID": str})
    nl.columns = [str(c).strip() for c in nl.columns]
    nl["symbol"] = nl["Symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    nl["year"] = pd.to_datetime(nl["EndDate"]).dt.year
    latest = nl.sort_values("year").drop_duplicates("ListedCoID", keep="last").set_index("ListedCoID")
    ex_cols = {int(r.listed_co_id): r for r in excl.itertuples()}

    firm_rows = []
    for co, g in added_pre.groupby("listed_co_id"):
        co = int(co)
        rem = new_main[new_main.listed_co_id == co]
        exr = new_excl[new_excl.listed_co_id == co]
        lat = latest.loc[str(co)] if str(co) in latest.index else None
        rec = {
            "listed_co_id": co,
            "symbol": g.symbol.iloc[0],
            "short_name": g.short_name.iloc[0],
            "board": g.board.iloc[0],
            "n_new_rows_vs_old_v12": int(len(g)),
            "new_years": compress_years(g.year),
            "industry_sequence": ", ".join(
                f"{int(r.year)}:{r.IndustryCode}" for r in g.sort_values("year").itertuples()
            ),
            "roster_latest_year": int(lat["year"]) if lat is not None else None,
            "roster_latest_industry": str(lat["IndustryCode"]) if lat is not None else "",
            "roster_latest_industry_name": str(lat["IndustryName"]) if lat is not None else "",
            "latest_is_financial_J": bool(str(lat["IndustryCode"]).startswith("J")) if lat is not None else None,
            "excluded_after_correction": bool(co in exids),
            "excluded_rows": int(len(exr)),
            "remaining_main_rows": int(len(rem)),
            "pre2014_first_st_date": "",
            "pre2014_first_change_date": "",
            "pre2014_first_reason": "",
            "pre2014_reason_class": "",
            "n_put_on_full": "",
            "in_old_728_candidate": "",
            "in_old_v13_table_any_year": bool((old.listed_co_id == co).any()),
            "w1_pos_rows_remaining": int((rem.w1_label == 1).sum()),
            "w2_pos_rows_remaining": int((rem.w2_label == 1).sum()),
            "w1_train_pos_rows": int(((rem.w1_split == "train") & (rem.w1_label == 1)).sum()),
            "w2_train_pos_rows": int(((rem.w2_split == "train") & (rem.w2_label == 1)).sum()),
        }
        if co in ex_cols:
            r = ex_cols[co]
            rec.update({
                "pre2014_first_st_date": r.first_st_date,
                "pre2014_first_change_date": r.first_st_change_date,
                "pre2014_first_reason": r.first_st_reason,
                "pre2014_reason_class": r.reason_class,
                "n_put_on_full": r.n_put_on,
                "in_old_728_candidate": r.in_old_728_candidate,
            })
        firm_rows.append(rec)
    firms29 = pd.DataFrame(firm_rows)
    firms29.to_csv(out / "reconciliation_added_firms_29.csv", index=False, encoding="utf-8-sig")
    firms29[~firms29.excluded_after_correction].to_csv(
        out / "reconciliation_kept_new_firms_20.csv", index=False, encoding="utf-8-sig")
    firms29[firms29.excluded_after_correction].to_csv(
        out / "reconciliation_excluded_new_firms_9.csv", index=False, encoding="utf-8-sig")

    removed_pre = removed_pre.copy()
    removed_pre["excluded_pre2014"] = removed_pre["listed_co_id"].isin(exids)
    roster_g = nl[["ListedCoID", "year", "IndustryCode", "IndustryName"]].copy()
    roster_g["ListedCoID"] = pd.to_numeric(roster_g["ListedCoID"], errors="coerce")
    removed_out = removed_pre.merge(
        roster_g, left_on=["listed_co_id", "year"], right_on=["ListedCoID", "year"],
        how="left", suffixes=("_old_v12", "_roster"),
    ).rename(columns={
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
        out / "reconciliation_removed_rows_13.csv", index=False, encoding="utf-8-sig")

    pos_rows = added_main[(added_main.w1_label == 1) | (added_main.w2_label == 1)].copy()
    pos_rows[
        ["listed_co_id", "symbol", "short_name", "year", "IndustryCode",
         "first_st_date", "w1_label", "w1_split", "w2_label", "w2_split"]
    ].sort_values(["listed_co_id", "year"]).to_csv(
        out / "reconciliation_added_positive_rows.csv", index=False, encoding="utf-8-sig")

    rows = []
    for w in ["W1", "W2", "W2_cond"]:
        old_c = pd.DataFrame(split_counts(old_kept, w)).set_index("split")
        new_c = pd.DataFrame(split_counts(new_main, w)).set_index("split")
        for s in ["全部", "train", "valid", "test"]:
            label = "切分内合计" if s == "全部" else s
            rows.append({
                "window": w, "split": label,
                "old_n": int(old_c.loc[label, "n"]), "old_pos": int(old_c.loc[label, "pos"]),
                "new_n": int(new_c.loc[label, "n"]), "new_pos": int(new_c.loc[label, "pos"]),
                "diff_n": int(new_c.loc[label, "n"] - old_c.loc[label, "n"]),
                "diff_pos": int(new_c.loc[label, "pos"] - old_c.loc[label, "pos"]),
            })
    splits = pd.DataFrame(rows)
    splits.to_csv(out / "reconciliation_splits.csv", index=False, encoding="utf-8-sig")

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
        out / "reconciliation_label_availability.csv", index=False, encoding="utf-8-sig"
    )

    oi = old_kept.set_index(key)
    ni = new_main.set_index(key)
    jj = oi[["w2_label_excl", "w2_split"]].join(
        ni[["w2_label_excl", "w2_split", "symbol", "short_name", "delist_date"]],
        how="inner", lsuffix="_old", rsuffix="_new",
    )
    cond_chg = jj[jj["w2_label_excl_old"].notna() & jj["w2_label_excl_new"].isna()].reset_index()
    cond_chg["reason"] = "D1 前退市（首年末前证券退出），v1.3 条件口径 w2_label_excl 剔除记未知"
    cond_chg.to_csv(out / "reconciliation_conditional_adjustments.csv", index=False, encoding="utf-8-sig")

    kept20_ids = set(firms29.loc[~firms29.excluded_after_correction, "listed_co_id"])
    checks = {
        "old_main_rows": int(len(old_main)), "old_main_firms": int(old_main.listed_co_id.nunique()),
        "old_excluded_rows": int(len(old_excl)), "old_excluded_firms": int(old_excl.listed_co_id.nunique()),
        "old_kept_rows": int(len(old_kept)), "old_kept_firms": int(old_kept.listed_co_id.nunique()),
        "new_pre_rows": int(len(new_pre)), "new_pre_firms": int(new_pre.listed_co_id.nunique()),
        "new_excluded_rows": int(len(new_excl)), "new_excluded_firms": int(new_excl.listed_co_id.nunique()),
        "new_main_rows": int(len(new_main)), "new_main_firms": int(new_main.listed_co_id.nunique()),
        "added_vs_old_main_rows": int(len(added_pre)),
        "added_vs_old_main_firms": int(added_pre.listed_co_id.nunique()),
        "added_in_main_rows": int(len(added_main)),
        "added_in_main_firms": int(added_main.listed_co_id.nunique()),
        "newly_excluded_firms": int(len(newly_excl_ids)),
        "newly_excluded_rows": int(len(new_excl[new_excl.listed_co_id.isin(newly_excl_ids)])),
        "removed_pre_rows": int(len(removed_pre)),
        "removed_pre_firms": int(removed_pre.listed_co_id.nunique()),
        "removed_kept_rows": int(len(removed_kept)),
        "new_only_pos_w1_rows": int((added_main.w1_label == 1).sum()),
        "new_only_pos_w2_rows": int((added_main.w2_label == 1).sum()),
        "new_only_pos_firms": int(pos_rows.listed_co_id.nunique()),
        "conditional_adjustment_rows": int(len(cond_chg)),
        "added_firms_with_any_540_event": int(
            new_main[new_main.listed_co_id.isin(kept20_ids) & new_main.first_st_date.notna()]
            .listed_co_id.nunique()
        ),
        "identity_old_kept_plus_added_main": bool(len(old_kept) + len(added_main) == len(new_main)),
        "identity_new_pre_minus_excl": bool(len(new_pre) - len(new_excl) == len(new_main)),
        "identity_old_excluded_plus_54_minus_13": bool(len(old_excl) + 54 - 13 == len(new_excl)),
        "all_removed_pre_are_excluded": bool(removed_pre["excluded_pre2014"].all()),
        "inputs_sha256": {
            Path(args.old_table).name: sha256(Path(args.old_table)),
            Path(args.new_table).name: sha256(Path(args.new_table)),
            Path(args.excluded).name: sha256(Path(args.excluded)),
        },
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
    }
    (out / "reconciliation_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print("\n新退出 9 家：")
    print(firms29[firms29.excluded_after_correction][
        ["listed_co_id", "symbol", "short_name", "pre2014_first_st_date", "pre2014_first_reason",
         "excluded_rows", "remaining_main_rows"]
    ].to_string(index=False))
    print("\n切分对账：")
    print(splits.to_string(index=False))


if __name__ == "__main__":
    main()
