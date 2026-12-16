"""【AI 辅助生成】陈铭超，核对公司标识、代码和上市区间，重建 v1.2 候选。"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from gate import (
    Run,
    KEY,
    ID,
    BASE,
    TEAM,
    digest,
    gitbytes,
    test_gate,
    unique,
    check,
    annual,
    add_approvals,
)
from history import history


def definitions(run, folder):
    # 三份字段说明来自与处理数据完全相同的原始导出。
    entries = [
        (
            "上市公司基本信息年度表102206291",
            "STK_LISTEDCOINFOANL",
            "roster",
            ["LISTINGDATE [首次上市日期]", "上市公司首次上市日期"],
        ),
        (
            "公司基本情况文件200904747",
            "CG_Co",
            "firms",
            ["ListedDate [上市日期]", "Stktype [股票类型]", "A=A股"],
        ),
        (
            "公司文件194733589",
            "TRDNEW_Co",
            "market",
            ["此股票证券代码的上市日期", "Markettype [市场类型]"],
        ),
    ]
    for prefix, name, tag, terms in entries:
        matches = list(folder.glob(prefix + "*.zip"))
        check(len(matches) == 1, prefix + " 需要唯一的原始压缩包")
        with ZipFile(matches[0]) as z:
            b = z.read(name + "[DES][xlsx].txt")
            x = z.read(name + ".xlsx")
        check(
            digest(x) == digest((BASE / "data/raw" / (tag + ".xlsx")).read_bytes()),
            name + "原表",
        )
        check(all(t in b.decode("utf-8-sig") for t in terms), name + "字段含义")
        run.info["inputs"][prefix] = digest(x)
        run.info["inputs"][name + "_DES"] = digest(b)


def resolve(run, original):
    ro = run.load("clean_roster")
    f = run.load("clean_firms")
    unique(f, ["symbol", "listed_on"])
    check(ro.groupby("symbol").company_id.nunique().eq(1).all(), "一证券多主体须重核")
    events = run.load("input_events")
    extra = run.load("input_history")
    check(events.InstitutionID.isin(ro.company_id).all(), "事件主体未命中")
    links = []
    for tag, t in [("主事件", events), ("补充史", extra)]:
        unlinked = ~t.InstitutionID.isin(ro.company_id)
        links.append(
            dict(
                source=tag,
                rows=len(t),
                issuers=t.InstitutionID.nunique(),
                rows_unknown=unlinked.sum(),
                issuers_unknown=t.loc[unlinked, "InstitutionID"].nunique(),
            )
        )
        if unlinked.any():
            run.save(
                "unlinked_history",
                t.loc[unlinked, ["source_row", "InstitutionID", "Symbol"]],
            )
    run.save("event_id_checks", pd.DataFrame(links))
    d = original.copy()
    multiple = ro.groupby("company_id").symbol.nunique()
    aliases = ro[ro.company_id.isin(multiple[multiple.gt(1)].index)]
    spans = (
        aliases.groupby(["company_id", "symbol"]).year.agg(["min", "max"]).reset_index()
    )
    run.save("code_history", spans)
    multi = f.symbol.duplicated(keep=False)
    run.save("listing_history", f[multi])
    d["code_change"] = d.company_id.isin(aliases.company_id)
    d["multiple_spells"] = d.symbol.isin(f.loc[multi, "symbol"])
    # 仅对单一上市区间的证券做代码级复核。多期代码仍必须通过精确上市期键。
    secondary = f[~multi][
        ["symbol", "firms_row", "stock_type", "listed_on", "exit_on"]
    ].rename(columns=lambda c: "code_" + c if c != "symbol" else c)
    joined = d.merge(secondary, on="symbol", how="left", validate="m:1")
    pd.testing.assert_frame_equal(joined[d.columns], d, check_exact=True)
    d = joined
    for c in ["firms_row", "stock_type", "listed_on", "exit_on"]:
        d["security_" + c] = d[c].where(d.firms_row.notna(), d["code_" + c])
    d["security_exit"] = d.security_exit_on.fillna(d.market_exit_on)
    d["exit_disagrees"] = (
        d.security_exit_on.notna()
        & d.market_exit_on.notna()
        & d.security_exit_on.ne(d.market_exit_on)
    )
    d["aux_confirms"] = (
        ~d.no_aux & ~d.fail_12 & d.market_listed_on.eq(d.security_listed_on)
    )
    d["valid_interval"] = d.security_listed_on.le(d.score_date) & ~d.security_exit.le(
        d.score_date
    )
    d["id_pass"] = (
        d.roster_matched
        & d.company_id.notna()
        & ~d.dup_id
        & d.listed_on.le(d.security_listed_on)
        & d.security_firms_row.notna()
        & d.security_stock_type.isin(["A"])
        & d.valid_interval
        & ~d.exit_disagrees
        & (d.no_aux | d.aux_confirms)
    )
    d["id_basis"] = "未通过或不适用"
    d.loc[d.id_pass & d.firms_row.notna(), "id_basis"] = "公司与证券上市日相同"
    d.loc[d.id_pass & d.firms_row.isna() & d.no_aux, "id_basis"] = (
        "证券单一上市区间，交易表缺行"
    )
    d.loc[d.id_pass & d.firms_row.isna() & d.aux_confirms, "id_basis"] = (
        "证券上市日两表一致"
    )
    d["resolved_date_gap"] = d.scope_reason.eq("公司表上市期未匹配") & d.id_pass
    check(d.loc[d.scope_ok, "id_pass"].all(), "旧候选有未过区间检查者")
    d["stage2_reason"] = d.scope_reason
    d["stage2_ok"] = d.scope_ok
    d["stage2_pending"] = d.scope_pending
    d["scope_reason"] = d.stage2_reason.mask(d.resolved_date_gap, "通过")
    # 待查不等于可以补回。先划出同时已有明确排除依据的行。
    d.loc[d.stage2_pending & d.fail_04, "scope_reason"] = "非主板代码"
    d.loc[
        d.stage2_pending
        & ~d.fail_04
        & ~d.valid_interval
        & d.security_listed_on.notna(),
        "scope_reason",
    ] = "证券上市区间不符"
    d["scope_pending"] = d.stage2_pending & d.scope_reason.eq(d.stage2_reason)
    d["scope_ok"] = d.scope_reason.eq("通过").astype("boolean").mask(d.scope_pending)
    d["identity_verified"] = d.id_pass.astype("boolean").mask(
        d.scope_pending & ~d.id_pass
    )
    d["later_exit"] = d.security_exit.gt(d.score_date)
    d["exit_in_year1"] = d.later_exit & d.security_exit.le(
        d.score_date.add(pd.DateOffset(years=1))
    )
    d["listed_after_report"] = d.security_listed_on.gt(d.report_date)
    # 证券退出不一定等于主体退出，须保留换码的提示。
    d["exit_needs_transfer_check"] = d.later_exit & d.code_change
    ok = d.scope_ok.fillna(False)
    for name in ["day_end", "strict"]:
        d["candidate_" + name] = ok & d[name + "_eligible"]
    check(
        (~ok | d.id_pass).all() and not d.loc[ok, "known_no_consolidation"].any(),
        "合并或身份异常",
    )
    check(not d.loc[ok, "fail_04"].any() and not d.loc[ok, "fail_06"].any(), "板块行业")
    unique(d[ok], KEY)
    unique(d[ok], ID)
    check(
        (ok.sum() + d.scope_pending.sum() + (~d.scope_ok).sum()) == len(d), "三态分解"
    )
    d["name_watch"] = (
        d.stock_name.str.replace(" ", "", regex=False)
        .str.upper()
        .str.match(r"^(?:S)?\*?ST")
        .fillna(False)
    )
    d["candidate_two_source_gap"] = d.candidate_day_end & (
        ~d.resolved_date_gap | d.aux_confirms
    )
    d["candidate_equal_date"] = d.candidate_day_end & ~d.resolved_date_gap
    d = add_approvals(d)
    for col in d.filter(regex="^approved_for_model_"):
        check(not d[col].any(), "尚未接入正式在险和结局证据")
    return d


def save_sample(run, d):
    keep = [
        "symbol",
        "company_id",
        "year",
        "report_date",
        "score_year",
        "score_date",
        "stock_name",
        "board_proxy",
        "industry",
        "listing_state",
        "listed_on",
        "security_listed_on",
        "security_exit",
        "market_listed_on",
        "market_exit_on",
        "no_aux",
        "aux_confirms",
        "multiple_spells",
        "code_change",
        "security_stock_type",
        "listed_after_report",
        "later_exit",
        "exit_in_year1",
        "exit_needs_transfer_check",
        "published_on",
        "timing",
        "strict_eligible",
        "day_end_eligible",
        "scope_ok",
        "scope_pending",
        "scope_reason",
        "stage2_reason",
        "name_watch",
        "candidate_equal_date",
        "candidate_two_source_gap",
        "identity_verified",
        "id_basis",
        "resolved_date_gap",
        "candidate_strict",
        "candidate_day_end",
        "w1_calendar",
        "w2_calendar",
        "first_edition_checked",
        "first_consolidated",
        "known_no_consolidation",
        "amount_consistent",
        "doc_id",
        "differences",
        "bs_row",
        "inc_row",
        "cf_row",
        "dates_row",
        "roster_row",
        "security_firms_row",
        "market_row",
    ]
    a = d[d.scope_ok.fillna(False)].copy()
    for name in ["bs", "inc", "cf"]:
        keep += [name + "_corrected", name + "_revision"]
    keep += d.filter(
        regex="^(approved_for_model_|w[12]_(?:cond_)?(?:at_risk|outcome_known))"
    ).columns.tolist()
    vals = [
        "total_assets",
        "total_liabilities",
        "total_current_assets",
        "total_current_liabilities",
        "revenue",
        "net_profit",
        "operating_profit",
        "cfo_net",
    ]
    run.save("sample_master", a[keep + vals], True)
    run.save("sample_index", a[keep])
    run.save("name_watch", a[a.name_watch][keep])
    run.save(
        "date_policy_comparison",
        a.groupby(["resolved_date_gap", "id_basis"])
        .agg(
            rows=("symbol", "size"),
            issuers=("company_id", "nunique"),
            day_end=("candidate_day_end", "sum"),
            strict=("candidate_strict", "sum"),
            same_date_only=("candidate_equal_date", "sum"),
            gap_corroborated=("candidate_two_source_gap", "sum"),
        )
        .reset_index(),
    )
    evidence = d[
        [
            "score_year",
            "symbol",
            "company_id",
            "firms_row",
            "security_firms_row",
            "roster_row",
            "market_row",
            "scope_reason",
            "stage2_reason",
            "scope_pending",
        ]
    ].copy()
    evidence["result"] = "排除"
    evidence.loc[d.scope_pending, "result"] = "待核"
    evidence.loc[d.scope_ok.fillna(False), "result"] = "身份通过"
    run.save(
        "scope_summary",
        evidence.groupby(["result", "scope_reason"]).size().reset_index(name="n"),
    )
    run.save("audit_all", d, True)
    run.save("identity_pending", d[d.scope_pending][keep])
    run.save("date_gap_cases", d[d.stage2_reason.eq("公司表上市期未匹配")][keep])
    run.save(
        "identity_watch",
        a[a.multiple_spells | a.code_change | a.exit_in_year1 | a.listed_after_report][
            keep
        ],
    )
    totals = (
        d.groupby(
            ["score_year", "stage2_reason", "scope_reason", "timing"], dropna=False
        )
        .size()
        .reset_index(name="rows")
    )
    check(totals.rows.sum() == len(d), "样本流水")
    run.save("sample_flow", totals)
    t = (
        a.groupby("score_year")
        .agg(
            rows=("symbol", "size"),
            companies=("company_id", "nunique"),
            day_end=("candidate_day_end", "sum"),
            strict=("candidate_strict", "sum"),
            later_exit=("later_exit", "sum"),
            recovered=("resolved_date_gap", "sum"),
        )
        .reset_index()
    )
    t["same_day"] = t.day_end - t.strict
    t["late"] = t.rows - t.day_end
    check(a.published_on.notna().all() and t.rows.eq(t.companies).all(), "日期与主体")
    run.save("sample_by_year", t)
    print(
        "身份通过",
        len(a),
        a.company_id.nunique(),
        "日终",
        a.candidate_day_end.sum(),
        "严格",
        a.candidate_strict.sum(),
        "待查",
        d.scope_pending.sum(),
    )
    print("上市日差异", a.loc[a.resolved_date_gap, "id_basis"].value_counts().to_dict())
    print("待核", d[d.scope_pending].scope_reason.value_counts().to_dict())


def reconcile_team(run, d):
    def team(name):
        return run.csv(
            TEAM[:7] + name, gitbytes(TEAM, "Code/机器学习-lpc-" + name + ".csv")
        )

    t = team("建模表_带标签")
    t["step2_row"] = t.index + 2
    s = team("建模表")
    key = ["listed_co_id", "year", "dt"]
    unique(t, key)
    unique(s, key)
    check(t.symbol.str.fullmatch(r"\d{1,6}").all(), "证券代码异常")
    t["source_symbol"] = t.symbol
    t["symbol"] = t.symbol.str.zfill(6)
    t["zero_fixed"] = t.source_symbol.ne(t.symbol)
    t["step2_exit"] = pd.to_datetime(t.delist_date)
    c = t.merge(
        s[key + ["symbol"]],
        on=key + ["symbol"],
        how="outer",
        validate="1:1",
        indicator=True,
    )
    check(c._merge.eq("both").all(), "补零未能还原步骤1")
    run.save("code_repairs", t.loc[t.zero_fixed, key + ["source_symbol", "symbol"]])
    run.save(
        "normalized_team_keys",
        t[key + ["symbol", "source_symbol", "zero_fixed", "step2_row"]],
        True,
    )
    needed = [
        "listing_state",
        "security_exit_on",
        "market_exit_on",
        "exit_needs_transfer_check",
        "name_watch",
        "symbol",
        "company_id",
        "year",
        "score_date",
        "scope_reason",
        "stage2_reason",
        "industry",
        "security_exit",
        "exit_in_year1",
        "candidate_day_end",
        "candidate_strict",
        "id_basis",
        "published_on",
        "resolved_date_gap",
        "code_change",
        "roster_row",
        "security_firms_row",
    ]
    v = d[needed].copy()
    v["symbol"] = v.symbol.astype(t.symbol.dtype)
    v["year"] = v.year.astype(t.year.dtype)
    u = t.merge(v, on=KEY, how="outer", indicator=True, validate="1:1")
    run.save(
        "team_key_diff",
        u[u._merge != "both"][
            KEY + ["_merge", "listed_co_id", "company_id", "scope_reason"]
        ],
        True,
    )
    check(not u._merge.eq("left_only").any(), "模型表有未知财报")
    u = u[u._merge == "both"].drop(columns="_merge").reset_index(drop=True)
    check(pd.to_datetime(u.dt).eq(u.score_date).all(), "评分日")
    check(
        pd.to_datetime(u.disclose_date)
        .fillna(pd.Timestamp.min)
        .eq(u.published_on.fillna(pd.Timestamp.min))
        .all(),
        "公布日",
    )
    u["id_conflict"] = u.company_id.notna() & u.company_id.ne(u.listed_co_id).fillna(
        False
    )
    u["historical_financial"] = u.industry.str.startswith("J").fillna(False)
    u["industry_diff"] = u.industry.notna() & u.industry.ne(u.IndustryCode).fillna(
        False
    )
    u["historical_missing"] = u.company_id.isna()
    compact = key + [
        "step2_row",
        "listing_state",
        "step2_exit",
        "security_exit_on",
        "market_exit_on",
        "exit_needs_transfer_check",
        "name_watch",
        "symbol",
        "zero_fixed",
        "company_id",
        "id_conflict",
        "historical_missing",
        "historical_financial",
        "industry",
        "IndustryCode",
        "industry_diff",
        "security_exit",
        "exit_in_year1",
        "scope_reason",
        "stage2_reason",
        "candidate_day_end",
        "candidate_strict",
        "id_basis",
        "resolved_date_gap",
        "code_change",
        "w2_label_excl",
        "roster_row",
        "security_firms_row",
    ]
    run.save("team_check", u[compact], True)
    q = team("预测分数")
    unique(q, key + ["window"])
    j = q[key + ["window", "split"]].merge(
        u[compact], on=key, how="left", indicator=True, validate="m:1"
    )
    check(j._merge.eq("both").all() and len(j) == len(q), "预测回接")
    j["condition_exit"] = j.window.eq("W2") & j.w2_label_excl.notna() & j.exit_in_year1
    j["exit_on_team"] = j.condition_exit & j.step2_exit.le(
        pd.to_datetime(j.dt) + pd.DateOffset(years=1)
    )
    run.save("conditional_exit", j[j.condition_exit].drop(columns="_merge"))
    j["recheck"] = ~j.candidate_day_end | j.id_conflict | j.condition_exit
    run.save("prediction_audit", j.drop(columns="_merge"), True)
    run.save("team_exceptions", j.loc[j.recheck].drop(columns="_merge"))
    stats = (
        j.groupby(["window", "split", "scope_reason"]).size().reset_index(name="rows")
    )
    check(stats.rows.sum() == len(q), "预测汇总")
    run.save("team_diff", stats)
    run.save(
        "exception_totals",
        j[
            [
                "id_conflict",
                "historical_missing",
                "historical_financial",
                "industry_diff",
                "resolved_date_gap",
                "condition_exit",
                "recheck",
                "candidate_day_end",
                "candidate_strict",
            ]
        ]
        .sum()
        .rename_axis("flag")
        .reset_index(name="rows"),
    )
    print(
        "步骤2补零",
        t.zero_fixed.sum(),
        "预测",
        len(j),
        "待复核",
        j.recheck.sum(),
        j.scope_reason.value_counts().to_dict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", required=True, type=Path, help="三份原始身份资料压缩包所在目录"
    )
    args = parser.parse_args()
    test_gate()
    run = Run()
    definitions(run, args.source)
    d = resolve(run, history(run, annual(run)))
    save_sample(run, d)
    reconcile_team(run, d)
    run.finish()
