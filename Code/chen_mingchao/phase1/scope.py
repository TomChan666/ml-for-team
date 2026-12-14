"""【AI 辅助生成｜Codex · GPT-6】03 复核历史筛选和双侧差集。评分日资格仍须接事件史。"""

from common import pd, np, check, unique, mid, original, emit, save, get, count, KEY, ID

BOARD = ("600", "601", "603", "605", "000", "001", "002", "003")


def same(a, b, k):
    pd.testing.assert_frame_equal(
        a[k].sort_values(k).reset_index(drop=True),
        b[k].sort_values(k).reset_index(drop=True),
        check_exact=True,
    )


def linkage():
    # 从单表重连，不用既有匹配标记代替键检查。
    f = mid("financial")
    unique(f, KEY)
    ledger = original("joins").set_index("step")
    records = []
    d = mid("clean_bs")
    for n in ["inc", "cf", "dates", "roster", "lag", "company", "market"]:
        z = ledger.loc[n]
        k = z["keys"].split(",")
        if n == "lag":
            right = d[
                KEY
                + [
                    "total_assets",
                    "revenue",
                    "published_on",
                    "company_id",
                    "bs_corrected",
                    "inc_corrected",
                ]
            ].copy()
            right.year += 1
            right.rename(
                columns={c: "prev_" + c for c in right.columns if c not in KEY}, inplace=True
            )
        else:
            right = mid("clean_" + ("firms" if n == "company" else n))
        unique(right, k)
        if n == "company":
            same(d, f, d.columns.tolist())
            d = f.copy()
        wide = n in ("company", "market")
        a = (
            d.loc[
                d.year.between(2014, 2024)
                & d.inc_matched
                & d.cf_matched
                & d.roster_matched
                & d.listed_on.notna()
                & d.company_id.notna()
            ]
            if wide
            else d
        )
        unique(a, KEY)
        check(not a[k].isna().any().any(), n + " 空键")
        b = a[k].drop_duplicates()
        right_only = right[k].merge(b, how="left", on=k, indicator=True, validate="1:1")
        right_only = right_only.loc[right_only._merge == "left_only", k]
        m = n + "_matched"
        joined = d.merge(right, how="left", on=k, indicator=m, validate=z.relation)
        joined[m] = joined[m] == "both"
        pd.testing.assert_frame_equal(d, joined[d.columns], check_exact=True)
        left_only = a.loc[~joined.loc[a.index, m]]
        for tag, r in [("left", left_only), ("right", right_only)]:
            ref = mid(n + "_" + tag)
            same(r, ref, ref.columns.tolist())
        j = joined.loc[a.index]
        check(a.total_assets.sum() == j.total_assets.sum(), n + " 资产合计改变")
        sizes = dict(
            left_n=len(a),
            right_n=len(right),
            after_n=len(j),
            matched=int(j[m].sum()),
            left_unmatched=len(left_only),
            right_unmatched=len(right_only),
        )
        check(all(int(z[key]) == val for key, val in sizes.items()), n + " 差集")
        records.append(
            dict(
                step=n,
                keys=z["keys"],
                relation=z.relation,
                **sizes,
                match_rate=sizes["matched"] / len(a),
                values_unchanged=True
            )
        )
        d = joined
    emit(pd.DataFrame(records), "03_links")
    return d


def screen():
    d = linkage()
    ref = original("flow")
    d["exit_known_on"] = d.exit_on.fillna(d.market_exit_on)
    d["exit_conflict"] = (
        d.exit_on.notna() & d.market_exit_on.notna() & d.exit_on.ne(d.market_exit_on)
    )
    roster = d.roster_matched & d.listed_on.notna() & d.company_id.notna()
    masks = [
        d.year.between(2014, 2024),
        d.inc_matched & d.cf_matched,
        roster,
        (d.company_matched & d.stock_type.eq("A") & d.symbol.str.startswith(BOARD))
        .astype("boolean")
        .where(roster),
        (d.market_code.isin(["1.0", "4.0"]) & d.market_listed_on.eq(d.listed_on))
        .astype("boolean")
        .where(roster & d.market_matched),
        (~d.exit_conflict)
        .astype("boolean")
        .where(d.exit_on.notna() & d.market_exit_on.notna()),
        (
            d.listed_on.le(d.score_date)
            & (d.exit_known_on.isna() | d.exit_known_on.gt(d.score_date))
        )
        .astype("boolean")
        .where(roster),
        (d.industry.str.match("^[A-S]") & ~d.industry.str.startswith("J"))
        .astype("boolean")
        .where(roster),
        d.listing_state.eq("正常上市").astype("boolean").where(roster),
    ]
    annual = []
    live = pd.Series(True, index=d.index)
    d["first_drop"] = 0
    failures = []
    for i, mask in enumerate(masks):
        z = ref.iloc[i]
        tag = "fail_" + str(i + 1)
        d[tag] = ~mask.astype("boolean")
        fail = d[tag].fillna(False)
        failures.append(tag)
        drop = live & fail
        passed = live & ~fail
        d.loc[drop, "first_drop"] = i + 1
        same(d[drop], mid("out_" + str(i)), KEY)
        v = d[passed]
        vals = [
            live.sum(),
            drop.sum(),
            len(v),
            v.symbol.nunique(),
            v.company_id.nunique(),
            v.year.min(),
            v.year.max(),
        ]
        check(vals == list(map(int, z.iloc[1:])), z.condition)
        a = count(
            pd.DataFrame(
                dict(
                    year=d.year,
                    before=live,
                    excluded=drop,
                    remaining=passed,
                    not_applicable=live & mask.isna(),
                )
            ),
            ["year"],
            ["before", "excluded", "remaining", "not_applicable"],
        )
        a["step"] = i + 1
        a["condition"] = z.condition
        check((a.before == a.excluded + a.remaining).all(), "年度不闭合")
        if i:
            check(a.before.equals(annual[-1].remaining), "前后步不连续")
        annual.append(a)
        live = passed
    d["n_fail"] = d[failures].sum(axis=1).astype(int)
    check((d.n_fail.eq(0) == live).all(), "累计剔除")
    emit(
        pd.concat(annual)[
            ["year", "step", "condition", "before", "excluded", "remaining", "not_applicable"]
        ],
        "03_flow",
    )
    multiple = d.assign(rows=1, multiple=d.n_fail.gt(1), removed=~live)
    emit(count(multiple, ["year"], ["rows", "removed", "multiple"] + failures), "03_overlap")
    r = mid("clean_roster")
    d["multi_symbol"] = d.company_id.isin(
        r.groupby("company_id").symbol.nunique().loc[lambda s: s > 1].index
    )
    d["multi_issuer"] = d.symbol.isin(
        r.groupby("symbol").company_id.nunique().loc[lambda s: s > 1].index
    )
    d["multi_period"] = d.symbol.isin(
        mid("clean_firms").loc[lambda x: x.symbol.duplicated(False), "symbol"]
    )
    d["issuer_collision"] = d.company_id.notna() & d.duplicated(ID, False)
    save(
        d[
            KEY
            + [
                "company_id",
                "score_date",
                "bs_row",
                "roster_row",
                "firms_row",
                "market_row",
                "industry",
                "listing_state",
                "listed_on",
                "exit_on",
                "market_exit_on",
                "exit_conflict",
                "first_drop",
                "n_fail",
                "multi_symbol",
                "multi_issuer",
                "multi_period",
                "issuer_collision",
            ]
            + failures
        ],
        "03_reasons",
    )
    panel = mid("review_panel")
    same(d[live], panel, [c for c in panel if c in d])
    for k in ("symbol", "company_id"):
        unique(panel, [k, "score_date"])
    a = d[live].merge(get("02_panel"), on=KEY, validate="1:1", how="left")
    check(a.status.notna().all(), "凭证表缺行")
    a["later_exit"] = a.exit_known_on.gt(a.score_date)
    a["listed_after_report"] = a.listed_on.gt(a.report_date)
    a["rows"] = 1
    a["market_missing"] = ~a.market_matched
    for nm, s in zip(
        ["strict", "on_date", "late", "unknown_date"], ["早于", "当日", "晚于", "未匹配"]
    ):
        a[nm] = a.timing.eq(s) if nm != "unknown_date" else a.published_on.isna()
    check(
        (a[["strict", "on_date", "late", "unknown_date"]].sum(axis=1) == 1).all(), "时点未闭合"
    )
    fields = [
        "rows",
        "strict",
        "on_date",
        "late",
        "unknown_date",
        "market_missing",
        "listed_after_report",
        "later_exit",
        "multi_symbol",
        "multi_issuer",
        "multi_period",
        "issuer_collision",
        "eligible_pdf",
        "db_clear_before",
    ]
    emit(count(a, ["year"], fields), "03_panel")
    save(
        a[
            KEY
            + ["company_id", "score_date", "exit_known_on", "status", "doc_id", "case_id"]
            + fields
        ],
        "03_scope",
    )
    print(
        "历史名录多代码主体",
        r.groupby("company_id").symbol.nunique().gt(1).sum(),
        "年内同主体多行",
        d.issuer_collision.sum(),
        "多重原因",
        multiple.multiple.sum(),
    )
    print(a[fields].sum().to_dict())


if __name__ == "__main__":
    screen()
