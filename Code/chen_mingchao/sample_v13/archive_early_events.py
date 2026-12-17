# -*- coding: utf-8 -*-
"""v1.3 任务四：188 家早期戴帽候选与 99 家原因码差异主体的逐家证据留档。

口径
----
- v1.3 定稿事件表：540 例终身首次 ST（2014—2025 生效年度，1998 起全历史）。
- 旧 728 候选表（commit eea5cac）：新表 540 与之差集 188 家，全部为 2014 年前
  首次戴帽主体，不进入 540 主表、不进入主模型。
- 188 家中，旧表首次事件原因码与全历史最早戴帽记录 ReasonID 不同的有 99 家，
  涉及“按事发时适用规则重新分组”待办；本脚本只整理逐家原始证据，不代替法规判断。
- 《04-2》原始保护与留档；《04-3》双侧核对与逐条可追；《04-5》历史时点信息。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ST_PATTERN = re.compile(r"^S?\*?ST")
FINANCIAL = {"S1501", "S1502", "S1503"}
OTHER = {"S1504", "S1506", "S1507", "S1508", "S1512", "S1514"}
NORMATIVE = {"S1511"}
KNOWN_CODES = FINANCIAL | OTHER | NORMATIVE


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_st(v) -> str:
    if not isinstance(v, str):
        return ""
    return v.upper().replace(" ", "").replace("\u3000", "")


def is_st(v) -> bool:
    return bool(ST_PATTERN.match(clean_st(v)))


def norm_codes(s) -> str:
    s = "" if pd.isna(s) else str(s).strip()
    codes = sorted({c.strip() for c in s.split(",") if c.strip()})
    return ",".join(codes)


def classify(reason_id) -> str:
    s = "" if pd.isna(reason_id) else str(reason_id).strip()
    if s in ("", "nan", "None"):
        return "待核实"
    codes = {c.strip() for c in s.split(",") if c.strip()}
    if codes - KNOWN_CODES:
        return "待核实"
    has_fin, has_oth, has_norm = bool(codes & FINANCIAL), bool(codes & OTHER), bool(codes & NORMATIVE)
    if sum([has_fin, has_oth, has_norm]) >= 2:
        return "混合"
    if has_fin:
        return "财务类"
    if has_oth:
        return "其他"
    return "规范类"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-events", required=True)
    ap.add_argument("--old-728", required=True)
    ap.add_argument("--main-540", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_excel(args.full_events, header=0, skiprows=[1, 2], dtype=str)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw["_excel_row"] = np.arange(len(raw)) + 4  # 第 1 行为表头，第 2、3 行为说明行
    ev = raw[raw["ChangedItem"].astype(str).str.strip() == "证券简称"].copy()
    ev["_before"] = ev["ValueBefore"].map(is_st)
    ev["_after"] = ev["ValueAfter"].map(is_st)
    put = ev[(~ev["_before"]) & ev["_after"]].copy()
    put["institution_id"] = (
        put["InstitutionID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    )
    put["symbol"] = put["Symbol"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    put["_d"] = pd.to_datetime(put["DeclareDate"], errors="coerce")
    put["_c"] = pd.to_datetime(put["ChangeDate"], errors="coerce")
    put = put.sort_values(["_d", "_c", "institution_id", "symbol", "ReasonID"], kind="mergesort")
    first = (
        put.groupby("institution_id", as_index=False, sort=False).first()
        .rename(
            columns={
                "DeclareDate": "earliest_st_date",
                "ChangeDate": "earliest_st_change_date",
                "ValueAfter": "earliest_short_name_st",
                "ValueBefore": "earliest_value_before",
                "ReasonID": "earliest_reason",
                "VALUE": "earliest_reason_text",
                "Comments": "earliest_comments",
                "Symbol": "earliest_symbol_raw",
                "SecurityID": "earliest_security_id",
                "_excel_row": "earliest_excel_row",
            }
        )
    )
    first["earliest_reason_class_v13"] = first["earliest_reason"].map(classify)
    first["earliest_reason_raw"] = first["earliest_reason"]
    first["earliest_value_after"] = first["earliest_short_name_st"]
    first = first.rename(columns={"symbol": "earliest_symbol"})
    n_put = put.groupby("institution_id").size().rename("n_put_on_full").reset_index()
    first = first.merge(n_put, on="institution_id", how="left")

    old = pd.read_csv(args.old_728, encoding="utf-8-sig")
    new = pd.read_csv(args.main_540, encoding="utf-8-sig")
    old["listed_co_id"] = old["listed_co_id"].astype(str)
    new["institution_id"] = new["institution_id"].astype(str)
    old["symbol"] = old["symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    old_only = old[~old["listed_co_id"].isin(set(new["institution_id"]))].copy()
    assert len(old_only) == 188, f"188 对账失败: {len(old_only)}"

    m = old_only.merge(
        first, left_on="listed_co_id", right_on="institution_id", how="left", validate="1:1"
    )
    assert m["institution_id"].notna().all(), "全历史表中存在未匹配的 188 主体"

    m["old_first_st_date"] = pd.to_datetime(m["first_st_date"], errors="coerce")
    m["old_first_st_change_date"] = pd.to_datetime(m["first_st_change_date"], errors="coerce")
    m["earliest_st_date"] = pd.to_datetime(m["earliest_st_date"], errors="coerce")
    m["earliest_st_change_date"] = pd.to_datetime(m["earliest_st_change_date"], errors="coerce")
    m["earlier_than_old"] = m["earliest_st_date"] < m["old_first_st_date"]
    m["old_reason"] = m["first_st_reason"].map(norm_codes)
    m["full_earliest_reason"] = m["earliest_reason"].map(norm_codes)
    m["reason_code_diff"] = m["old_reason"] != m["full_earliest_reason"]
    m["reason_compare"] = (
        "旧表 " + m["old_reason"] + "（" + m["reason_class"].astype(str) + "） → 全历史最早 "
        + m["full_earliest_reason"] + "（" + m["earliest_reason_class_v13"].astype(str) + "）"
    )

    # 更早戴帽记录明细（不含“主库段/旧表段”判断，只列该主体全部戴帽记录）
    key_ids = set(m["listed_co_id"].astype(str))
    put_detail = put[put["institution_id"].isin(key_ids)].copy()
    put_detail["is_earliest"] = put_detail["_excel_row"].isin(set(m["earliest_excel_row"]))
    put_detail["is_at_or_before_old_first"] = put_detail.apply(
        lambda r: pd.notna(r["_d"]) and pd.notna(
            m.loc[m["listed_co_id"] == r["institution_id"], "old_first_st_date"].iloc[0]
        ) and r["_d"] <= m.loc[m["listed_co_id"] == r["institution_id"], "old_first_st_date"].iloc[0],
        axis=1,
    )
    detail_cols = [
        "institution_id", "symbol", "DeclareDate", "ChangeDate", "ValueBefore", "ValueAfter",
        "VALUE", "ReasonID", "Comments", "SecurityID", "_excel_row",
        "is_earliest", "is_at_or_before_old_first",
    ]
    put_detail[detail_cols].rename(columns={"_excel_row": "excel_row"}).sort_values(
        ["institution_id", "DeclareDate", "ChangeDate"]
    ).to_csv(out_dir / "early_events_188_all_puton_records.csv", index=False, encoding="utf-8-sig")

    # 188 家逐家表
    out_cols = {
        "listed_co_id": "listed_co_id",
        "symbol": "symbol",
        "short_name_st": "old_short_name_st",
        "board": "old_board",
        "old_first_st_date": "old_first_st_date",
        "old_first_st_change_date": "old_first_st_change_date",
        "old_reason": "old_first_reason",
        "reason_class": "old_reason_class",
        "old_first_st_date": "old_first_st_date",
        "earliest_st_date": "earliest_st_date",
        "earliest_st_change_date": "earliest_st_change_date",
        "earliest_reason_raw": "earliest_reason_raw",
        "full_earliest_reason": "earliest_reason",
        "earliest_reason_class_v13": "earliest_reason_class_v13",
        "earliest_reason_text": "earliest_reason_text",
        "earliest_comments": "earliest_comments",
        "earliest_short_name_st": "earliest_short_name_st",
        "earliest_value_before": "earliest_value_before",
        "earliest_value_after": "earliest_value_after",
        "earliest_excel_row": "earliest_raw_excel_row",
        "n_put_on_full": "n_put_on_full_history",
        "earlier_than_old": "earlier_than_old",
        "reason_code_diff": "reason_code_diff",
        "reason_compare": "reason_compare",
    }
    out = m[list(out_cols.keys())].rename(columns=out_cols).copy()
    for c in ["old_first_st_date", "old_first_st_change_date", "earliest_st_date", "earliest_st_change_date"]:
        out[c] = out[c].dt.strftime("%Y-%m-%d")
    out["in_old_728"] = True
    out["in_main_540"] = False
    out["evidence_level"] = "CSMAR 全历史事件表原始记录可逐行回查（excel_row）；公告原文未逐家调阅"
    out["historical_rule_review"] = np.where(
        out["reason_code_diff"],
        "原因码不同：按事发时适用规则重新分组的复核待完成",
        "原因码相同；适用规则仍以事发时规则为准",
    )
    out["reason_class_status"] = "earliest_reason_class_v13 仅为按现行 v1.3 码表暂定；1998—2013 年适用规则待复核"
    out["_co_int"] = pd.to_numeric(out["listed_co_id"], errors="coerce")
    out = out.sort_values(["_co_int"]).drop(columns=["_co_int"]).reset_index(drop=True)
    out.to_csv(out_dir / "early_events_188.csv", index=False, encoding="utf-8-sig")

    diff99 = out[out["reason_code_diff"]].copy().reset_index(drop=True)
    diff99.to_csv(out_dir / "early_events_reason_diff_99.csv", index=False, encoding="utf-8-sig")

    # 原因码对照统计
    pair = (
        out.groupby(["old_first_reason", "earliest_reason", "reason_code_diff"])
        .size()
        .reset_index(name="n")
        .sort_values(["reason_code_diff", "n"], ascending=[False, False])
    )
    pair.to_csv(out_dir / "early_events_reason_pairs.csv", index=False, encoding="utf-8-sig")

    checks = {
        "old_728_rows": int(len(old)),
        "main_540_rows": int(len(new)),
        "old_minus_main_rows": int(len(old_only)),
        "matched_in_full_history": int(m["institution_id"].notna().sum()),
        "earlier_than_old_all": bool(out["earlier_than_old"].all()),
        "reason_diff_count": int(out["reason_code_diff"].sum()),
        "reason_same_count": int((~out["reason_code_diff"]).sum()),
        "earliest_year_distribution": out["earliest_st_date"].str[:4].value_counts().sort_index().to_dict(),
        "old_reason_counts": out["old_first_reason"].value_counts().to_dict(),
        "earliest_reason_counts": out["earliest_reason"].value_counts().to_dict(),
        "puton_detail_rows_188": int(len(put_detail)),
        "inputs_sha256": {
            Path(args.full_events).name: sha256(Path(args.full_events)),
            Path(args.old_728).name: sha256(Path(args.old_728)),
            Path(args.main_540).name: sha256(Path(args.main_540)),
        },
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
    }
    (out_dir / "early_events_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print("\n变化最多的旧→最早原因码组合：")
    print(pair[pair.reason_code_diff].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
