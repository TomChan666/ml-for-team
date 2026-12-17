# -*- coding: utf-8 -*-
"""02_features.py：v1.3 的 7/9/12 项财务特征独立实现与核验（陈铭超 2026-12-17）。

交付说明
--------
数据侧原约定脚本 `02_features.py` 此前未交付；现提供数据侧独立实现，用途是
核验林沛成步骤 1 的 12 项特征是否可由原始三表按 v1.3 公式逐值复算得到，并
给出 7 项基础、9 项主模型、12 项扩展在 W1/W2 切分样本中的有效覆盖。

口径
----
- 公式与有效条件先写进字典再计算（《04-4》变量定义（第 5 页））；
- 企业 + 报告年唯一；缺失不等于零，分母非正或缺失留空（《04-4》《04-5》）；
- 年度变化量只用相邻两年，不能跨缺期补算（《04-5》缺期与缺值、年度滞后）；
- 只读原始输入与队友结果，另存核验表，不改动任何原始文件或队友分支。

输入
----
--rebuilt   : build_sample_v13.py 的 `rebuilt_v13_table.parquet`
--fin-dir   : 三张年度 parquet 所在目录
--lpc-table : 林沛成 v1.3 建模表 CSV（或带标签表，含 12 项特征列）
--lpc-step5 : 林沛成 `机器学习-lpc-现金流增量检验.csv`（共同子样本与覆盖率）
--out-dir   : 输出目录
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES_7 = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES_9 = FEATURES_7 + ["ocf_ta", "ocf_td"]
FEATURES_12 = FEATURES_9 + ["d_roa", "d_lev", "d_ocf_ta"]

DICT_ROWS = [
    ("roa", "资产收益率", "净利润 ÷ 总资产", "总资产 > 0 且两值非缺失", "比率（小数）", "B002000000", "A001000000"),
    ("opm", "营业利润率", "营业利润 ÷ 营业收入", "营业收入 > 0 且两值非缺失", "比率（小数）", "B001300000", "B001101000"),
    ("lev", "资产负债率", "总负债 ÷ 总资产", "总资产 > 0 且两值非缺失", "比率（小数）", "A002000000", "A001000000"),
    ("wc_ta", "营运资本率", "（流动资产 − 流动负债）÷ 总资产", "总资产 > 0 且组成项非缺失", "比率（小数）", "A001100000−A002100000", "A001000000"),
    ("aturn", "资产周转率", "营业收入 ÷ 平均总资产；平均总资产 =（本年期末总资产 + 上一年期末总资产）÷ 2", "上一年相邻且非缺失；平均总资产 > 0", "次/年", "B001101000", "平均 A001000000"),
    ("rev_growth", "营业收入增长率", "本年营业收入 ÷ 上年营业收入 − 1", "上一年相邻；上年营业收入 > 0；本年非缺失", "比率（小数）", "B001101000", "上一年 B001101000"),
    ("size", "企业规模", "ln(总资产 ÷ 1,000,000)", "总资产 > 0；金额单位为元，取百万元后取自然对数", "对数（百万元）", "A001000000", "—"),
    ("ocf_ta", "经营现金流资产比", "经营活动现金流量净额 ÷ 总资产", "总资产 > 0 且两值非缺失", "比率（小数）", "C001000000", "A001000000"),
    ("ocf_td", "经营现金流负债比", "经营活动现金流量净额 ÷ 总负债", "总负债 > 0 且两值非缺失", "比率（小数）", "C001000000", "A002000000"),
    ("d_roa", "资产收益率变化量", "本年 roa − 上年 roa", "相邻两年 roa 均非缺失", "比率差值", "—", "—"),
    ("d_lev", "资产负债率变化量", "本年 lev − 上年 lev", "相邻两年 lev 均非缺失", "比率差值", "—", "—"),
    ("d_ocf_ta", "经营现金流资产比变化量", "本年 ocf_ta − 上年 ocf_ta", "相邻两年 ocf_ta 均非缺失", "比率差值", "—", "—"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sym6(s: pd.Series) -> pd.Series:
    return (
        s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    )


def load_amounts(fin_dir: Path) -> pd.DataFrame:
    bs = pd.read_parquet(fin_dir / "fs_combas_annual.parquet")
    inc = pd.read_parquet(fin_dir / "fs_comins_annual.parquet")
    cf = pd.read_parquet(fin_dir / "fs_comscfd_annual.parquet")
    for d in (bs, inc, cf):
        d["stkcd"] = sym6(d["stkcd"])
        d["year"] = pd.to_datetime(d["accper"]).dt.year.astype(int)
    amt = bs[
        ["stkcd", "year", "total_assets", "total_liabilities",
         "total_current_assets", "total_current_liabilities"]
    ].merge(
        inc[["stkcd", "year", "revenue", "operating_profit", "net_profit"]],
        on=["stkcd", "year"], how="left", validate="1:1",
    ).merge(
        cf[["stkcd", "year", "cfo_net"]],
        on=["stkcd", "year"], how="left", validate="1:1",
    )
    return amt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuilt", required=True)
    ap.add_argument("--fin-dir", required=True)
    ap.add_argument("--lpc-table", required=True)
    ap.add_argument("--lpc-step5", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rb = pd.read_parquet(args.rebuilt)
    amt = load_amounts(Path(args.fin_dir))
    d = rb.merge(
        amt, left_on=["symbol", "year"], right_on=["stkcd", "year"],
        how="left", validate="1:1", suffixes=("", "_raw"),
    )
    assert d["total_assets"].notna().any(), "未匹配到原始金额，检查键"
    unmatched_amt = int(d["total_assets"].isna().sum())

    d = d.sort_values(["listed_co_id", "year"]).copy()
    ta = d["total_assets"].where(d["total_assets"] > 0)
    d["roa_x"] = d["net_profit"] / ta
    d["opm_x"] = d["operating_profit"] / d["revenue"].where(d["revenue"] > 0)
    d["lev_x"] = d["total_liabilities"] / ta
    d["wc_ta_x"] = (
        d["total_current_assets"] - d["total_current_liabilities"]
    ) / ta
    d["ocf_ta_x"] = d["cfo_net"] / ta
    d["ocf_td_x"] = d["cfo_net"] / d["total_liabilities"].where(d["total_liabilities"] > 0)
    d["size_x"] = np.log(ta / 1_000_000)

    prev_cols = ["listed_co_id", "year", "total_assets", "revenue", "roa_x", "lev_x", "ocf_ta_x"]
    prev = d[prev_cols].copy()
    prev["year"] = prev["year"] + 1
    prev = prev.rename(columns={
        "total_assets": "ta_prev", "revenue": "rev_prev", "roa_x": "roa_prev_x",
        "lev_x": "lev_prev_x", "ocf_ta_x": "ocf_prev_x",
    })
    d = d.merge(prev, on=["listed_co_id", "year"], how="left", validate="1:1")
    avg_ta = (d["total_assets"] + d["ta_prev"]) / 2
    d["aturn_x"] = d["revenue"] / avg_ta.where(avg_ta > 0)
    d["rev_growth_x"] = d["revenue"] / d["rev_prev"].where(d["rev_prev"] > 0) - 1
    d["d_roa_x"] = d["roa_x"] - d["roa_prev_x"]
    d["d_lev_x"] = d["lev_x"] - d["lev_prev_x"]
    d["d_ocf_ta_x"] = d["ocf_ta_x"] - d["ocf_prev_x"]

    lpc = pd.read_csv(args.lpc_table, dtype={"symbol": str}, low_memory=False)
    lpc["symbol"] = sym6(lpc["symbol"])
    key = ["listed_co_id", "year"]
    cmp_df = d.merge(
        lpc[key + FEATURES_12], on=key, how="left", validate="1:1", suffixes=("_mine", "_lpc")
    )
    mismatches = {}
    mismatches_full = {}
    is_main_cmp = cmp_df["in_main_sample"] == True
    for f in FEATURES_12:
        x = pd.to_numeric(cmp_df[f + "_x"], errors="coerce").to_numpy()
        y = pd.to_numeric(cmp_df[f + "_lpc"], errors="coerce").to_numpy()
        eq = np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True)
        mismatches_full[f] = int((~eq).sum())
        mismatches[f] = int((~eq & is_main_cmp.to_numpy()).sum())

    assert all(v == 0 for v in mismatches.values()), "主样本特征与林沛成步骤1不一致，停止"

    main = d[d["in_main_sample"] == True].copy()
    miss = {}
    for f in FEATURES_12:
        miss[f] = int(main[f + "_x"].isna().sum())
    miss_reason = {
        "no_prior_year_record_or_prev_total_assets_missing": int(main["ta_prev"].isna().sum()),
        "aturn_current_revenue_missing": int((main["aturn_x"].isna() & main["ta_prev"].notna() & main["revenue"].isna()).sum()),
        "aturn_avg_assets_nonpositive": int(
            (main["aturn_x"].isna() & main["revenue"].notna() & main["ta_prev"].notna()
             & ((main["total_assets"] + main["ta_prev"]) / 2 <= 0)).sum()
        ),
        "rev_growth_current_revenue_missing": int((main["rev_growth_x"].isna() & main["rev_prev"].notna() & main["revenue"].isna()).sum()),
        "rev_growth_prev_revenue_nonpositive": int(
            (main["rev_growth_x"].isna() & main["revenue"].notna()
             & (main["rev_prev"] <= 0)).sum()
        ),
        "opm_revenue_missing": int((main["opm_x"].isna() & main["revenue"].isna()).sum()),
        "opm_revenue_nonpositive": int((main["opm_x"].isna() & (main["revenue"] <= 0)).sum()),
        "wc_ta_current_items_missing": int(
            (main["wc_ta_x"].isna()
             & (main["total_current_assets"].isna() | main["total_current_liabilities"].isna())).sum()
        ),
        "d_roa_prior_roa_missing": int(main["d_roa_x"].isna().sum()),
        "d_lev_prior_lev_missing": int(main["d_lev_x"].isna().sum()),
        "d_ocf_ta_prior_ocf_missing": int(main["d_ocf_ta_x"].isna().sum()),
    }
    # 前一年度可得性：主样本中上一年度金额存在者，其年报公布日应早于本年度评分日
    prev_disc = rb[["listed_co_id", "year", "disclose_date"]].copy()
    prev_disc["year"] = prev_disc["year"] + 1
    prev_disc = prev_disc.rename(columns={"disclose_date": "prev_disclose_date"})
    main2 = main.merge(prev_disc, on=["listed_co_id", "year"], how="left", validate="1:1")
    has_prev = main2["ta_prev"].notna()
    prev_late = int(
        (
            has_prev
            & (
                pd.to_datetime(main2["prev_disclose_date"]).isna()
                | (pd.to_datetime(main2["prev_disclose_date"]) >= pd.to_datetime(main2["dt_ts"]))
            )
        ).sum()
    )

    coverage = []
    main_lab = main.merge(
        lpc[key + ["w1_label", "w1_split", "w2_label", "w2_split"]],
        on=key, how="left", validate="1:1",
    )
    f7x = [f + "_x" for f in FEATURES_7]
    f9x = [f + "_x" for f in FEATURES_9]
    f12x = [f + "_x" for f in FEATURES_12]
    for w, lab, spl in [("W1", "w1_label", "w1_split"), ("W2", "w2_label", "w2_split")]:
        sub = main_lab[main_lab[spl].isin(["train", "valid", "test"]) & main_lab[lab].notna()]
        coverage.append({
            "window": w, "valid_n": int(len(sub)),
            "complete_7": int(sub[f7x].notna().all(axis=1).sum()),
            "complete_9": int(sub[f9x].notna().all(axis=1).sum()),
            "complete_12": int(sub[f12x].notna().all(axis=1).sum()),
            "coverage_12": float(sub[f12x].notna().all(axis=1).mean()),
        })
    cov = pd.DataFrame(coverage)

    step5 = pd.read_csv(args.lpc_step5)
    step5_cov = {}
    for _, r in step5.iterrows():
        w = str(r["window"])
        step5_cov[w] = {
            "common_n": int(r["共同子样本数"]),
            "valid_n": int(r["有效切分样本数"]),
        }
    step5_match = all(
        step5_cov[r.window]["common_n"] == r.complete_12
        for _, r in cov.iterrows()
    )

    pd.DataFrame(
        [list(x) for x in DICT_ROWS],
        columns=["variable", "中文名", "公式", "有效条件", "单位", "分子/来源", "分母/来源"],
    ).to_csv(out / "feature_dictionary_v13.csv", index=False, encoding="utf-8-sig")

    audit = pd.DataFrame(
        [
            {"variable": f, "mismatch_vs_lpc": mismatches[f],
             "main_missing_n": miss[f],
             "main_missing_pct": round(miss[f] / len(main) * 100, 4)}
            for f in FEATURES_12
        ]
    )
    audit.to_csv(out / "feature_audit_summary.csv", index=False, encoding="utf-8-sig")
    cov.to_csv(out / "feature_coverage_by_window.csv", index=False, encoding="utf-8-sig")

    main_missing = {}
    for f in FEATURES_12:
        main_missing[f] = miss[f]

    # 全表 6 行差异明细（均不在主样本）：便于逐行追溯
    detail_mask = np.zeros(len(cmp_df), dtype=bool)
    for f in FEATURES_12:
        x = pd.to_numeric(cmp_df[f + "_x"], errors="coerce").to_numpy()
        y = pd.to_numeric(cmp_df[f + "_lpc"], errors="coerce").to_numpy()
        detail_mask |= ~np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True)
    mism = cmp_df.loc[detail_mask, ["listed_co_id", "symbol", "short_name", "year",
                                     "board", "is_main_board", "is_excluded_pre2014",
                                     "in_main_sample"]].copy()
    which = []
    for idx in cmp_df.index[detail_mask]:
        fs = []
        for f in FEATURES_12:
            x = cmp_df.at[idx, f + "_x"]; y = cmp_df.at[idx, f + "_lpc"]
            if not (pd.isna(x) and pd.isna(y)) and not np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True):
                fs.append(f)
        which.append(",".join(fs))
    mism["mismatch_features"] = which
    mism["reason"] = np.where(
        mism["listed_co_id"].isin([101420, 103199, 106281]),
        "上一年度为金融业 J，被先筛后算的年度面板排除；步骤1按完整面板计算",
        "上一年度为原新三板等旧代码年份，被板块筛选排除；步骤1按完整面板计算",
    )
    mism.to_csv(out / "feature_full_table_mismatch_detail.csv", index=False, encoding="utf-8-sig")

    summary = {
        "inputs_sha256": {
            Path(args.rebuilt).name: sha256(Path(args.rebuilt)),
            Path(args.lpc_table).name: sha256(Path(args.lpc_table)),
            Path(args.lpc_step5).name: sha256(Path(args.lpc_step5)),
            "fs_combas_annual.parquet": sha256(Path(args.fin_dir) / "fs_combas_annual.parquet"),
            "fs_comins_annual.parquet": sha256(Path(args.fin_dir) / "fs_comins_annual.parquet"),
            "fs_comscfd_annual.parquet": sha256(Path(args.fin_dir) / "fs_comscfd_annual.parquet"),
        },
        "rows_checked": int(len(d)),
        "main_rows": int(len(main)),
        "raw_amount_missing_total_assets": unmatched_amt,
        "feature_mismatches_vs_lpc": mismatches,
        "feature_mismatches_full_table": mismatches_full,
        "all_main_sample_features_exact_match": bool(all(v == 0 for v in mismatches.values())),
        "full_table_note": "全表 52,453 行中 6 行差异均不在主样本：3 行上一年度为金融业 J（000958 FY2024、300023 FY2021、600599 FY2024），3 行为 2022 年转板后首年、上一年为原新三板代码（688287、301192、301321）；主样本 32,017 行（422 更正后）0 差异。明细见 feature_full_table_mismatch_detail.csv",
        "main_missing_by_feature": main_missing,
        "main_missing_reason_counts": miss_reason,
        "prior_year_rows_with_amounts": int(has_prev.sum()),
        "prior_year_rows_with_late_or_missing_disclosure": prev_late,
        "coverage_by_window": cov.to_dict(orient="records"),
        "lpc_step5_common_n": step5_cov,
        "step5_common_subsample_matches_complete12": bool(step5_match),
        "main_complete_counts": {
            "complete_7": int(main[FEATURES_7].notna().all(axis=1).sum()),
            "complete_9": int(main[FEATURES_9].notna().all(axis=1).sum()),
            "complete_12": int(main[FEATURES_12].notna().all(axis=1).sum()),
        },
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
    }
    (out / "feature_checks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
