"""【AI 辅助生成】按历史年末资料生成样本范围，保留全部排除明细。"""

import pandas as pd
from gate import Run, KEY, ID, annual, check, unique, test_gate

SH = ("600", "601", "603", "605")
SZ = ("000", "001", "002", "003")


def link(run, rows, right, keys, tag, how, ledger):
    unique(right, keys)
    for key in keys:
        check(rows[key].dtype == right[key].dtype, tag + " 键类型 " + key)
    before = rows.reset_index(drop=True)
    result = before.merge(
        right, on=keys, how="left", validate=how, indicator=True, sort=False
    )
    pd.testing.assert_frame_equal(before, result[before.columns], check_exact=True)
    missing = result._merge.eq("left_only")
    anti = right.merge(
        before[keys].drop_duplicates(),
        on=keys,
        how="left",
        indicator=True,
        validate="1:1",
    )
    anti = anti[anti._merge == "left_only"].drop(columns="_merge")
    left = result.loc[missing, list(dict.fromkeys(KEY + keys))]
    run.save(tag + "_left", left, True)
    run.save(tag + "_right", anti, True)
    ledger.append(
        dict(
            source=tag,
            relation=how,
            left=len(rows),
            right=len(right),
            matched_rows=int((~missing).sum()),
            left_only=len(left),
            right_only_keys=len(anti),
            after=len(result),
            asset_total=before.total_assets.sum(),
            unchanged=True,
        )
    )
    return result.drop(columns="_merge")


def history(run, a):
    ledger = []
    unique(a, KEY)
    # 将先前的三表连接从清洗后的各源独立重建，逐列验证。
    rebuilt = run.load("clean_bs")
    for tag in ["inc", "cf", "roster"]:
        other = run.load("clean_" + tag)
        if tag == "roster":
            unique(other, ID)
        rebuilt = link(run, rebuilt, other, KEY + ["report_date"], tag, "1:1", ledger)
    pd.testing.assert_frame_equal(
        rebuilt, a[rebuilt.columns].reset_index(drop=True), check_exact=True
    )
    # 不将旧底表生成的未核前报值传给新特征程序。
    cols = [k for k in a if k.startswith("prev_") or k == "lag_matched"]
    d = a.drop(columns=cols).copy()
    firms = run.load("clean_firms")
    market = run.load("clean_market")
    d = link(run, d, firms, ["symbol", "listed_on"], "firms", "m:1", ledger)
    d = link(run, d, market, ["symbol"], "market", "m:1", ledger)
    run.save("joins", pd.DataFrame(ledger))
    d["exit_known_on"] = d.exit_on.fillna(d.market_exit_on)
    d["board_proxy"] = "其他"
    d.loc[d.symbol.str.startswith(SH), "board_proxy"] = "沪主板"
    d.loc[d.symbol.str.startswith(SZ), "board_proxy"] = "深主板含原中小板"
    d["no_aux"] = d.market_row.isna()
    d["listed_after_report"] = d.listed_on.gt(d.report_date)
    d["exit_conflict"] = (
        d.exit_on.notna() & d.market_exit_on.notna() & d.exit_on.ne(d.market_exit_on)
    )
    d["dup_id"] = d.company_id.notna() & d.duplicated(ID, keep=False)
    d["w1_calendar"] = d.score_date.add(pd.DateOffset(years=1)).le(
        pd.Timestamp("2025-12-30")
    )
    d["w2_calendar"] = d.score_date.add(pd.DateOffset(years=2)).le(
        pd.Timestamp("2025-12-30")
    )
    d["later_exit"] = d.exit_known_on.gt(d.score_date)
    d["exit_in_year1"] = d.later_exit & d.exit_known_on.le(
        d.score_date.add(pd.DateOffset(years=1))
    )
    rules = [
        ("评分年范围外", ~d.score_year.between(2015, 2025)),
        ("三表不全", ~d.three_tables),
        (
            "缺当年名录或主体",
            d.roster_row.isna() | d.company_id.isna() | d.listed_on.isna(),
        ),
        ("非主板代码", d.board_proxy.eq("其他")),
        (
            "行业待核",
            d.industry.notna() & ~d.industry.str.match(r"^[A-S]").fillna(False)
            | (d.industry.isna() & d.roster_matched),
        ),
        ("金融业", d.industry.str.startswith("J").fillna(False)),
        ("年末已警示", d.listing_state.isin(["ST", "*ST"])),
        (
            "年末状态待核",
            d.roster_matched & ~d.listing_state.isin(["正常上市", "ST", "*ST"]),
        ),
        (
            "上市区间不符",
            d.listed_on.gt(d.score_date) | d.exit_known_on.le(d.score_date),
        ),
        ("公司表上市期未匹配", d.firms_row.isna() & d.roster_matched),
        ("非A股或类别待核", d.firms_row.notna() & ~d.stock_type.isin(["A"])),
        (
            "辅助表板块冲突",
            ~d.no_aux
            & ~(
                (d.market_code.isin(["1.0"]) & d.symbol.str.startswith(SH))
                | (d.market_code.isin(["4.0"]) & d.symbol.str.startswith(SZ))
            ),
        ),
        ("辅助表上市日冲突", ~d.no_aux & d.market_listed_on.ne(d.listed_on)),
        ("退市日冲突", d.exit_conflict),
        ("主体重复待核", d.dup_id),
        ("原件明确未编合并表", d.known_no_consolidation),
    ]
    d["scope_reason"] = "通过"
    flows = []
    totals = []

    def count(mask):
        return mask.astype(int).groupby(d.score_year).sum()

    for j, (name, flag) in enumerate(rules, 1):
        check(not flag.isna().any(), name)
        before = d.scope_reason.eq("通过")
        reject = before & flag.astype(bool)
        d["fail_" + str(j).zfill(2)] = flag.astype(bool)
        d.loc[reject, "scope_reason"] = name
        after = d.scope_reason.eq("通过")
        log = pd.DataFrame(
            dict(
                before=count(before),
                removed=count(reject),
                after=count(after),
                flagged=count(flag),
            )
        )
        check(log.before.eq(log.removed + log.after).all(), name)
        flows.append(log.assign(step=j, reason=name).reset_index())
        totals.append(dict(step=j, reason=name, **log.sum().to_dict()))
    run.save("flow_by_year", pd.concat(flows, ignore_index=True))
    run.save("flow_total", pd.DataFrame(totals))
    d["scope_ok"] = d.scope_reason.eq("通过")
    check(d.scope_ok.eq(~d.filter(regex="^fail_").any(axis=1)).all(), "首项原因")
    d["scope_pending"] = d.scope_reason.isin(
        [
            "缺当年名录或主体",
            "行业待核",
            "年末状态待核",
            "公司表上市期未匹配",
            "非A股或类别待核",
            "辅助表板块冲突",
            "辅助表上市日冲突",
            "退市日冲突",
            "主体重复待核",
        ]
    )
    for name in ["strict", "day_end"]:
        d["candidate_" + name] = d.scope_ok & d[name + "_eligible"]
    # 重放旧口径。已知未编合并表另隔离，并记录差集。
    old = run.load("review_panel")
    compare = d.loc[
        d.scope_ok | d.scope_reason.eq("原件明确未编合并表"),
        KEY + ["company_id", "bs_row"],
    ]
    diff = compare.merge(
        old[compare.columns],
        on=list(compare.columns),
        how="outer",
        indicator=True,
        validate="1:1",
    )
    check(diff._merge.eq("both").all(), "旧候选与新规则存在非预期差集")
    x = d[d.scope_ok]
    unique(x, KEY)
    unique(x, ID)
    check(
        x.listed_on.le(x.score_date).all()
        and not (x.exit_known_on <= x.score_date).any(),
        "上市区间",
    )
    check(
        not x.industry.str.startswith("J").any() and x.stock_type.eq("A").all(),
        "行业与股别",
    )
    run.save("annual_scope", d, True)
    cols = ["scope_ok", "candidate_strict", "candidate_day_end", "scope_pending"]
    byyear = d.groupby("score_year")[cols].sum().reset_index()
    run.save("scope_year", byyear)
    print(
        "历史范围",
        len(x),
        x.company_id.nunique(),
        "日终",
        x.candidate_day_end.sum(),
        "严格",
        x.candidate_strict.sum(),
    )
    return d


if __name__ == "__main__":
    test_gate()
    run = Run()
    history(run, annual(run))
    run.finish()
