"""【AI 辅助生成】只读复验 v1.2 固定版本的三项任务和重复运行结果。"""

import json
import sys
import pandas as pd
from gate import check, unique, digest, ROOT, HERE, TEAM, RULES, KEY, ID, add_approvals


def verify(name):
    path = ROOT / name
    info = json.loads((path / "manifest.json").read_text("utf8"))
    check(info["rules"] == RULES and info["team"] == TEAM, "版本")
    for k, h in info["scripts"].items():
        check(digest((HERE / k).read_bytes()) == h, k)
    for k, h in info["files"].items():
        check(digest((path / k).read_bytes()) == h["sha256"], k)
    d = pd.read_parquet(path / "sample_master.parquet")
    unique(d, KEY)
    unique(d, ID)
    check(d.symbol.str.fullmatch(r"[0-9]{6}").all(), "代码补零")
    check(
        d.listing_state.eq("正常上市").all()
        and d.industry.str.fullmatch(r"[A-IK-S].*").all(),
        "历史范围",
    )
    check(
        d.security_stock_type.eq("A").all()
        and d.security_listed_on.le(d.score_date).all(),
        "股别",
    )
    check((d.security_exit.isna() | d.security_exit.gt(d.score_date)).all(), "证券退出")
    check(not d.known_no_consolidation.any(), "未编合并表")
    check(d.candidate_day_end.eq(d.published_on.le(d.score_date)).all(), "日终")
    check(d.candidate_strict.eq(d.published_on.lt(d.score_date)).all(), "严格")
    check(
        d.loc[d.resolved_date_gap, "listed_on"]
        .lt(d.loc[d.resolved_date_gap, "security_listed_on"])
        .all(),
        "上市日顺序",
    )
    check(d.loc[d.resolved_date_gap & ~d.no_aux, "aux_confirms"].all(), "交易表佐证")
    check(
        [
            len(d),
            d.company_id.nunique(),
            d.candidate_day_end.sum(),
            d.candidate_strict.sum(),
            d.candidate_equal_date.sum(),
            d.candidate_two_source_gap.sum(),
        ]
        == [29198, 3248, 29101, 27335, 27906, 28185],
        "当前快照样本",
    )
    check(
        d.loc[d.candidate_day_end, "approved_for_model_w1_day_end"].isna().all(),
        "待核不得赋值",
    )
    # 合成边界。只替换内存中的就绪证据，不改实际数据或标签。
    sample = d[d.candidate_day_end & ~d.first_edition_checked].head(3).copy()
    sample["w1_at_risk"] = pd.array([True, False, True], dtype="boolean")
    sample["w1_outcome_known"] = pd.array([True, True, pd.NA], dtype="boolean")
    res = add_approvals(sample)
    flag = res.approved_for_model_w1_day_end
    check(flag.iloc[0] and not flag.iloc[1] and pd.isna(flag.iloc[2]), "分窗准入")
    check(res.approved_for_model_w2_day_end.isna().all(), "窗口互不代填")
    all_rows = pd.read_parquet(path / "audit_all.parquet")
    check(len(all_rows) == 57831 and all_rows.scope_pending.sum() == 38, "净待核")
    check(
        all_rows[all_rows.scope_pending & all_rows.day_end_eligible].shape[0] == 34,
        "待核与日期",
    )
    j = pd.read_parquet(path / "prediction_audit.parquet")
    unique(j, ["listed_co_id", "year", "window"])
    check(
        [
            len(j),
            j.recheck.sum(),
            (~j.candidate_day_end).sum(),
            j.condition_exit.sum(),
            (j.condition_exit & ~j.candidate_day_end).sum(),
            (j.recheck & j.split.eq("test")).sum(),
            len(j[j.recheck].drop_duplicates(["listed_co_id", "year"])),
        ]
        == [38784, 103, 91, 15, 3, 14, 72],
        "团队差异",
    )
    print(name, len(info["files"]), "项读回及固定版本回归检查通过")
    return info


if __name__ == "__main__":
    first = verify(sys.argv[1])
    if len(sys.argv) > 2:
        second = verify(sys.argv[2])
        for k in ["inputs", "files", "scripts"]:
            check(first[k] == second[k], k + "复跑有差异")
        print("两批次所有输入、程序、结果哈希一致")
