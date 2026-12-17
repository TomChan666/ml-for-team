# -*- coding: utf-8 -*-
"""把 v1.3 主样本的核定结果整理为可提交的小表（分年、分板块、筛选流水、切分）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuilt", required=True)
    ap.add_argument("--lpc-labeled", required=True)
    ap.add_argument("--build-checks", required=True)
    ap.add_argument("--reconcile-splits", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rb = pd.read_parquet(args.rebuilt)
    lab = pd.read_csv(args.lpc_labeled, dtype={"symbol": str}, low_memory=False)
    key = ["listed_co_id", "year"]
    merged = rb.merge(
        lab[key + ["w1_label", "w1_split", "w2_label", "w2_split", "w2_label_excl"]],
        on=key, how="outer", validate="1:1", suffixes=("", "_lpc"), indicator=True,
    )
    assert (merged["_merge"] == "both").all(), "重建表与林沛成建模表键不一致"
    merged = merged.drop(columns=["_merge"])
    merged["in_main_sample"] = merged["in_main_sample"].astype(bool)

    m = merged[merged["in_main_sample"]].copy()

    # 分年表
    rows = []
    for y in range(2012, 2026):
        all_y = merged[merged.year == y]
        main_y = m[m.year == y]
        w1 = main_y[main_y["w1_split"].isin(["train", "valid", "test"]) & main_y["w1_label"].notna()]
        w2 = main_y[main_y["w2_split"].isin(["train", "valid", "test"]) & main_y["w2_label"].notna()]
        w2c = main_y[main_y["w2_split"].isin(["train", "valid", "test"]) & main_y["w2_label_excl"].notna()]
        rows.append({
            "year": y,
            "score_year": y + 1,
            "panel_rows_after_scope_filters": int(len(all_y)),
            "main_board_pre_exclusion_rows": int((all_y["is_main_board"] == True).sum()),
            "excluded_rows": int((all_y["is_excluded_pre2014"] == True).sum()),
            "main_sample_rows": int(len(main_y)),
            "main_sample_subjects": int(main_y["listed_co_id"].nunique()),
            "disclosure_early": int((main_y["disclosure_status"] == "提前公布").sum()),
            "disclosure_same_day": int((main_y["disclosure_status"] == "当日公布").sum()),
            "disclosure_late": int((main_y["disclosure_status"] == "晚报").sum()),
            "w1_valid_n": int(len(w1)), "w1_pos": int((w1["w1_label"] == 1).sum()),
            "w2_valid_n": int(len(w2)), "w2_pos": int((w2["w2_label"] == 1).sum()),
            "w2_cond_valid_n": int(len(w2c)), "w2_cond_pos": int((w2c["w2_label_excl"] == 1).sum()),
        })
    by_year = pd.DataFrame(rows)
    by_year.to_csv(out / "sample_by_year.csv", index=False, encoding="utf-8-sig")

    # 分板块表（剔除金融后的四板块面板）
    by_board = (
        merged.groupby("board")
        .agg(panel_rows=("year", "size"),
             panel_subjects=("listed_co_id", "nunique"),
             main_board_pre_exclusion_rows=("is_main_board", "sum"),
             excluded_rows=("is_excluded_pre2014", "sum"),
             main_sample_rows=("in_main_sample", "sum"))
        .reset_index()
    )
    main_subj = m.groupby("board")["listed_co_id"].nunique().rename("main_sample_subjects").reset_index()
    by_board = by_board.merge(main_subj, on="board", how="left")
    by_board["main_sample_subjects"] = by_board["main_sample_subjects"].fillna(0).astype(int)
    by_board["main_board_pre_exclusion_rows"] = by_board["main_board_pre_exclusion_rows"].astype(int)
    by_board["excluded_rows"] = by_board["excluded_rows"].astype(int)
    by_board["main_sample_rows"] = by_board["main_sample_rows"].astype(int)
    by_board.to_csv(out / "sample_by_board.csv", index=False, encoding="utf-8-sig")

    # 筛选流水
    bc = json.loads(Path(args.build_checks).read_text(encoding="utf-8"))
    pc, sc = bc["panel_counts"], bc["scope_counts"]
    m_main = merged[merged["in_main_sample"]]
    flow = [
        ("原始合并资产负债表记录（2012—2025 年报）", pc["bs_rows"], None,
         "资产负债表年报底稿，证券代码+会计期间唯一"),
        ("三张财务报表连接后记录", pc["fin_rows"], None,
         f"利润表未匹配 {pc['inc_unmatched']} 行、现金流量表未匹配 {pc['cf_unmatched']} 行"),
        ("按「公司—年度有效代码」匹配年度名录后", pc["panel_rows"], pc["panel_subjects"],
         f"财报未匹配名录/网格 {pc['unmatched_fin_rows']} 行；公司—年度唯一"),
        ("剔除非 A 股/非研究板块后", sc["after_drop_board"], None,
         "按当年代码前三位归类；北交所/新三板/B 股等 DROP 剔除"),
        ("剔除金融业（按当年行业门类 J）后", sc["after_drop_financial"], None,
         "行业按公司—年度判定，不用最新行业倒推历史"),
        ("沪深主板非金融（含原中小板，剔退出名单前）", sc["main_board_pre_exclusion_rows"],
         sc["main_board_pre_exclusion_subjects"], "主板代码：沪 600/601/603/605，深 000/001/002/003"),
        ("减：2014 年前已戴帽退出名单（422 家）", -sc["excluded_flag_rows"],
         -sc["excluded_flag_subjects"], "v1.3 退出名单（2026-12-17 更正：补 9 家），整家剔除"),
        ("v1.3 主样本（422 更正后核定）", sc["main_sample_rows"], sc["main_sample_subjects"],
         "林沛成 12-16 表按 413 生成；需按 422 重跑步骤2-10"),
        ("  其中：提前公布", int((m_main["disclosure_status"] == "提前公布").sum()), None,
         "实际公布日 < 4 月 30 日"),
        ("  其中：当日公布", int((m_main["disclosure_status"] == "当日公布").sum()), None,
         "4 月 30 日日终口径保留"),
        ("  其中：晚报", int((m_main["disclosure_status"] == "晚报").sum()), None,
         "步骤 2 置标签缺失，不进入有效评价样本"),
        ("  其中：评分日前已退市", int((m_main["timing_status"] == "评分日前已退市").sum()), None,
         "与披露时点非互斥；601313 已含在提前公布中，步骤 2 置标签缺失"),
    ]
    flow_df = pd.DataFrame(flow, columns=["step", "rows", "subjects", "note"])
    flow_df.to_csv(out / "sample_flow.csv", index=False, encoding="utf-8-sig")

    # 切分对账直接复制
    splits = pd.read_csv(args.reconcile_splits)
    splits.to_csv(out / "reconciliation_splits.csv", index=False, encoding="utf-8-sig")
    print("rows main sample", len(m_main), "subjects", m_main.listed_co_id.nunique())
    print(by_year.to_string(index=False))
    print(by_board.to_string(index=False))
    print(flow_df.to_string(index=False))
    print(splits.to_string(index=False))


if __name__ == "__main__":
    main()
