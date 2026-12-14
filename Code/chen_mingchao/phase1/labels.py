"""【AI 辅助生成｜Codex · GPT-6】04 主体首次候选、逐年风险集试算、两种第二窗。"""

from common import (
    pd,
    np,
    mid,
    original,
    check,
    emit,
    save,
    get,
    unique,
    count,
    KEY,
    ID,
    EVENT,
    gitcsv,
)
from boundaries import classify, tests, UNKNOWN, OUT
from notices import inspect, CHANGES, DECISIONS, DATES

CID = "company_id"


def first(d):
    v = d.loc[d.entry].sort_values([CID, "announced_on", "effective_on", "symbol"])
    unique(v, [CID, "announced_on"])
    return v.drop_duplicates(CID).copy()


def build():
    main = mid("clean_events")
    hist = mid("clean_history")
    r = mid("clean_roster")
    end = main.announced_on.max()
    check(end == pd.Timestamp("2025-12-30"), "随访上限变化")
    check(
        main.company_id.nunique() == 810 and main.company_id.isin(r.company_id).all(),
        "主体缺失",
    )
    e = first(main)
    h = first(hist)
    check(main.entry.sum() == 854 and len(e) == 728 and len(h) == 1127, "库内首次")
    team = gitcsv(EVENT, "data/processed/st_first_events.csv").rename(
        columns={"listed_co_id": CID}
    )
    unique(team, [CID])
    z = e.merge(
        team, on=CID, suffixes=("", "_team"), validate="1:1", how="outer", indicator=True
    )
    check(z._merge.eq("both").all(), "事件主体差集")
    for k, j in [
        ("symbol", "symbol_team"),
        ("after", "short_name_st"),
        ("reason_id", "first_st_reason"),
        ("announced_on", "first_st_date"),
        ("effective_on", "first_st_change_date"),
    ]:
        b = pd.to_datetime(z[j]) if k.endswith("_on") else z[j]
        check(z[k].eq(b).all(), "首条记录不同 " + k)
    check(
        z.company_id.map(main.loc[main.entry].groupby(CID).size())
        .eq(z.n_put_on.astype(int))
        .all(),
        "次数不一致",
    )
    # 窗口仅使用上限内的记录。较晚的补充记录仅供审计。
    z = z.drop(columns="_merge").merge(
        h, on=CID, how="outer", validate="1:1", suffixes=("", "_history"), indicator=True
    )
    check(not z._merge.eq("left_only").any(), "补库缺主体")
    z["earlier"] = z.announced_on_history.lt(z.announced_on)
    z["long_only"] = z.announced_on.isna()
    z["beyond"] = z.announced_on_history.gt(end)
    check(not z.announced_on_history.gt(z.announced_on).any(), "主库早于补充库")
    z["earliest"] = z.announced_on_history.mask(z.beyond)
    z["earliest_effective_on"] = z.effective_on_history.mask(z.beyond)
    z["earliest_reason_id"] = z.reason_id_history.where(z.earliest.notna())
    same = z.announced_on.eq(z.earliest) & z.reason_id.eq(z.earliest_reason_id)
    z["earliest_reason_class"] = z.reason_class.where(same, "待核实").where(z.earliest.notna())
    check(z.earliest_reason_id.notna().eq(z.earliest.notna()).all(), "补史原因与日期")
    check((z.earlier & z.reason_id.ne(z.earliest_reason_id)).sum() == 99, "更早原因码差异")
    check(
        z.loc[z.earliest.notna() & ~same, "earliest_reason_class"].eq("待核实").all(),
        "更早记录不得沿用主库分类",
    )
    z["ambiguous_history"] = z.company_id.isin(
        hist.loc[hist.ambiguous & hist.announced_on.le(end), CID]
    )
    z["date_reversed"] = z.company_id.isin(
        hist.loc[hist.entry & hist.reversed_dates & hist.announced_on.le(end), CID]
    )
    check((z.earlier.sum(), z.long_only.sum(), z.beyond.sum()) == (188, 399, 88), "历史分解")
    for k in ("reversed_dates", "entry", "withdrawal", "ambiguous", "ending", "group_rule"):
        z[k] = z[k].astype("boolean")
    save(z.drop(columns="_merge"), "04_candidates")
    save(hist[hist.ambiguous | hist.reversed_dates], "04_audit_exceptions")
    emit(
        z.loc[z.announced_on.notna()]
        .groupby(["reason_class", "earlier"], dropna=False)
        .size()
        .rename("issuers")
        .reset_index(),
        "04_groups",
    )
    return z, end, hist


def attach(z, end, hist, notices):
    p = mid("review_panel")
    for k in (KEY, ID):
        unique(p, k)
    keys = ["symbol", "year", "company_id"]
    a = p.merge(
        get("03_scope")[keys + ["eligible_pdf", "db_clear_before", "case_id"]],
        on=keys,
        how="left",
        validate="1:1",
    )
    check(a.eligible_pdf.notna().all(), "前步缺键")
    # 只按主体连接。保留主库证券代码供差异诊断。
    v = z[
        [
            CID,
            "symbol",
            "announced_on",
            "effective_on",
            "reason_class",
            "reason_id",
            "earliest",
            "earliest_effective_on",
            "earliest_reason_id",
            "earliest_reason_class",
            "earlier",
            "long_only",
            "beyond",
            "date_reversed",
        ]
    ].rename(columns={"symbol": "first_symbol"})
    v[CID] = v[CID].astype(p[CID].dtype)
    a = a.merge(v, on=CID, how="left", validate="m:1", indicator="linked")
    check(len(a) == len(p) and a.total_assets.sum() == p.total_assets.sum(), "行数或合计变化")
    pd.testing.assert_frame_equal(a[p.columns], p, check_exact=True)
    a["ambiguous_history"] = a.company_id.isin(
        hist.loc[hist.ambiguous & hist.announced_on.le(end), CID]
    )
    check(hist.ambiguous.sum() == 8, "含糊历史记录变更")
    for field in ["announced_on", "effective_on", "reason_id", "reason_class"]:
        a["main_" + field] = a[field]
    check(
        (a.earliest.lt(a.main_announced_on) & a.main_reason_id.ne(a.earliest_reason_id)).sum()
        == 754,
        "主体层面原因冲突",
    )
    a["code_diff"] = a.first_symbol.notna() & a.first_symbol.ne(a.symbol)
    check(
        a.announced_on.fillna(end).eq(a.base_announced_on.fillna(end)).all()
        and a.announced_on.isna().eq(a.base_announced_on.isna()).all(),
        "按主体复核后日期发生变化",
    )
    a["earlier_record"] = a.earliest.notna() & (
        a.announced_on.isna() | a.earliest.lt(a.announced_on)
    )
    check(a.earlier_record.eq(a.history_alert).all(), "补史标记差异")
    a["prior"] = a.earliest.le(a.score_date)
    a["date_issue"] = (
        a.date_alert
        | a.date_reversed.eq(True).fillna(False)
        | a.company_id.isin(
            notices.loc[notices.case_id.isin(["C02", "C18"]) & notices.role.eq("notice"), CID]
        )
    )
    # 终止上市的具体证券不同，不能把另一个代码的摘牌日强加给当前证券。
    a["ambiguous_exit"] = (
        a.exit_known_on.notna()
        & a.delist_effective_on.notna()
        & a.exit_known_on.ne(a.delist_effective_on)
    )
    a["disputed"] = a.ambiguous_history | a.date_issue | a.ambiguous_exit
    a["before_risk"] = ~(a.prior | a.disputed | a.earlier_record)
    a["w1_hit"] = a.earliest.gt(a.score_date) & a.earliest.le(a.w1_end)
    a["w2_hit"] = a.earliest.gt(a.w1_end) & a.earliest.le(a.w2_end)
    check(not (a.w1_hit & a.w2_hit).any(), "窗口重叠")
    for i in (1, 2):
        last = a[f"w{i}_end"]
        check(last.eq(a.score_date + pd.DateOffset(years=i)).all(), "窗口终点")
        check(last.le(end).eq(a[f"w{i}_time_covered"]).all(), "上限判断")
    pp = a.company_id.drop_duplicates()
    ledger = []
    for name, m in [
        ("主库最早", z.announced_on.notna()),
        ("补充最早", z.earliest.notna()),
        ("早于主库", z.earlier),
        ("补充独有且不超上限", z.long_only & ~z.beyond),
        ("超上限仅列存", z.beyond),
        ("歧义历史", hist.ambiguous),
    ]:
        ids = (hist if name == "歧义历史" else z).loc[m, CID].drop_duplicates()
        left = a.company_id.isin(ids)
        ledger.append(
            dict(
                source=name,
                rows=len(a),
                issuers=len(pp),
                right_issuers=len(ids),
                matched_rows=int(left.sum()),
                unmatched_rows=int((~left).sum()),
                matched_issuers=int(ids.isin(pp).sum()),
                right_only=int((~ids.isin(pp)).sum()),
                rate=left.mean(),
            )
        )
        emit(a.loc[~left, keys], "04_left_" + name, False)
        emit(ids.loc[~ids.isin(pp)].to_frame(), "04_right_" + name, False)
    emit(pd.DataFrame(ledger), "04_links")
    # 只将已定位到实施原件且评分前已警示的个案作为确定排除，不据空记录推断无警示。
    admitted = notices.role.isin(["notice", "earlier"]) & ~notices.case_id.isin(
        [*DATES, "C02", "C18"]
    )
    early = notices[admitted].groupby(CID).public_date.min()
    a["proven_prior"] = pd.to_datetime(a.company_id.map(early)).le(a.score_date)
    delisted = notices.loc[notices.case_id.isin(DATES)].set_index([CID, "symbol"]).effect
    documented = pd.to_datetime(
        delisted.reindex(pd.MultiIndex.from_frame(a[[CID, "symbol"]])).reset_index(drop=True)
    )
    a["exit_documented"] = documented.notna() & documented.eq(a.exit_known_on)
    check((~a.proven_prior | a.prior).all(), "既往核实与主库候选不符")
    a["history_verified"] = False
    a["first_verified"] = pd.NaT
    a["follow_verified"] = pd.NaT
    a["exit_clear"] = pd.NaT
    a["approved_for_model"] = False
    a["reason"] = np.select(
        [
            x.fillna(False).to_numpy(bool)
            for x in [
                a.proven_prior,
                a.date_issue,
                a.ambiguous_history,
                a.ambiguous_exit,
                a.prior,
                a.earlier_record,
                a.exit_documented,
                a.w1_hit | a.w2_hit,
            ]
        ],
        [
            "评分日及以前已有原件",
            "日期冲突",
            "历史文本歧义",
            "退出日冲突",
            "评分日及以前已有候选",
            "补充库有更早记录",
            "已核退出，既往待核",
            "窗内候选，首次性待核",
        ],
        default="个体历史及随访待核",
    )
    results = [
        (
            (OUT,) * 3
            if row.proven_prior
            else classify(
                row.score_date,
                row.first_verified,
                history=row.history_verified,
                through=row.follow_verified,
                exit_clear=row.exit_clear,
                dispute=row.disputed,
            )
        )
        for row in a[
            [
                "score_date",
                "first_verified",
                "history_verified",
                "follow_verified",
                "exit_clear",
                "disputed",
                "proven_prior",
            ]
        ].itertuples()
    ]
    for i, name in enumerate(["y1", "y2_plan", "y2_team"]):
        labels = pd.Series([t[i] for t in results], dtype="string")
        a[name] = pd.to_numeric(
            labels.mask(labels.isin([OUT, UNKNOWN])), errors="raise"
        ).astype("Int8")
        a[name + "_state"] = labels
    check(a[["y1", "y2_plan", "y2_team"]].isna().all().all(), "不得擅定标签")
    save(
        a[
            keys
            + [
                "score_date",
                "w1_end",
                "w2_end",
                "case_id",
                "eligible_pdf",
                "db_clear_before",
                "strict_time",
                "day_end_time",
                "earliest",
                "earliest_effective_on",
                "earliest_reason_id",
                "earliest_reason_class",
                "main_announced_on",
                "main_effective_on",
                "main_reason_id",
                "main_reason_class",
                "prior",
                "earlier_record",
                "date_issue",
                "ambiguous_history",
                "ambiguous_exit",
                "disputed",
                "before_risk",
                "w1_hit",
                "w2_hit",
                "exit_documented",
                "proven_prior",
                "history_verified",
                "first_verified",
                "follow_verified",
                "exit_clear",
                "reason",
                "y1",
                "y2_plan",
                "y2_team",
                "y1_state",
                "y2_plan_state",
                "y2_team_state",
                "approved_for_model",
            ]
        ],
        "04_windows",
    )
    print(
        "争议",
        a[["code_diff", "date_issue", "ambiguous_history", "ambiguous_exit", "proven_prior"]]
        .sum()
        .to_dict(),
    )
    return a


def trial_counts(a):
    frames = []
    for tag, timing in [
        ("严格早于", a.strict_time),
        ("截至当日", a.day_end_time),
        ("核过合并原报且早于", a.eligible_pdf),
    ]:
        for i in (1, 2):
            in_time = timing & a[f"w{i}_time_covered"]
            pool = in_time & a.before_risk
            warning1 = pool & a.w1_hit
            alternative = pool & ~warning1 if i == 2 else pool
            hit = pool & a[f"w{i}_hit"]
            no_hit = alternative & ~hit
            exit_check = no_hit & a.exit_known_on.le(a[f"w{i}_end"])
            t = pd.DataFrame(
                dict(
                    year=a.year,
                    rows=1,
                    timed=timing,
                    short_follow=timing & ~in_time,
                    held=in_time & ~a.before_risk,
                    plan_pool=pool,
                    first_year=warning1,
                    team_pool=alternative,
                    candidates=hit,
                    unresolved_no_hit=no_hit,
                    exit_check=exit_check,
                    verified_clear_exit=pool & a.exit_clear.notna(),
                    verified_labels=pool
                    & a["y" + str(i) + ("_plan" if i == 2 else "")].notna(),
                )
            )
            frame = count(t, ["year"], t.columns[1:].tolist())
            frame.insert(1, "score_year", frame.year + 1)
            frame.insert(0, "window", i)
            frame.insert(0, "scope", tag)
            check(
                (frame.timed == frame.short_follow + frame.held + frame.plan_pool).all(),
                "分解不闭合",
            )
            check(
                (frame.team_pool == frame.unresolved_no_hit + frame.candidates).all(),
                "候选分解",
            )
            check(
                (
                    frame.plan_pool - frame.team_pool == (frame.first_year if i == 2 else 0)
                ).all(),
                "分母",
            )
            previous = in_time & a[f"review_window{i}"].eq("窗内警示候选")
            if tag == "严格早于":
                check(previous.sum() == [274, 290][i - 1], "旧版候选基数")
                print("候选变动", i, int((previous & ~hit).sum()), int((hit & ~previous).sum()))
            print(
                tag,
                i,
                frame[["plan_pool", "first_year", "team_pool", "candidates", "exit_check"]]
                .sum()
                .to_list(),
            )
            frames.append(frame)
    emit(pd.concat(frames), "04_counts")
    flags = a.assign(
        score_year=a.year + 1, rows=1, unknown=~a.proven_prior, held=~a.before_risk
    )
    emit(
        count(
            flags,
            ["year", "score_year"],
            [
                "rows",
                "prior",
                "earlier_record",
                "ambiguous_history",
                "date_issue",
                "ambiguous_exit",
                "held",
                "proven_prior",
                "unknown",
                "exit_documented",
            ],
        ),
        "04_flags",
    )


def cases(a, notices):
    trial = original("trial").astype({"year": int})
    news = notices[notices.role == "notice"].set_index("case_id")
    k = ["case_id", CID] + KEY
    sample = trial[k + ["ai_comment", "annual_link"]].merge(a, on=k, how="left", validate="1:1")
    check(len(sample) == 20 and sample.reason.notna().all(), "案例匹配")
    check(
        sample.loc[sample.case_id.isin(DECISIONS), "exit_known_on"]
        .eq(pd.to_datetime(sample.loc[sample.case_id.isin(DECISIONS), "case_id"].map(DATES)))
        .all(),
        "摘牌日核查",
    )
    check(
        sample.loc[
            sample.case_id.isin(["C06", "C07", "C08", "C09", "C10"]), "proven_prior"
        ].all(),
        "再警示",
    )
    sample["note"] = [CHANGES.get(row.case_id, row.ai_comment) for row in sample.itertuples()]
    sample["notice"] = sample.case_id.map(news.public_date)
    sample["effect"] = sample.case_id.map(news.effect)
    sample["link"] = sample.case_id.map(news.source)
    sample["action"] = np.select(
        [
            sample.case_id.isin(DECISIONS),
            sample.proven_prior.to_numpy(bool),
            sample.case_id.eq("C16"),
        ],
        ["正式退出", "再警示", "补充史候选"],
        default="警示公告",
    )
    sample["raw_position"] = np.select(
        [
            mask.fillna(False).to_numpy(bool)
            for mask in [sample.prior, sample.w1_hit, sample.w2_hit]
        ],
        ["评分前或当日", "未来一年", "满一年"],
        default="两窗无候选",
    )
    fields = [
        "case_id",
        "score_date",
        "action",
        "raw_position",
        "notice",
        "effect",
        "reason",
        "y1_state",
        "y2_plan_state",
        "y2_team_state",
        "note",
        "link",
        "annual_link",
    ]
    emit(sample[fields], "04_cases")
    save(
        sample[
            fields
            + [
                CID,
                "earliest",
                "earliest_effective_on",
                "earliest_reason_id",
                "earliest_reason_class",
                "main_announced_on",
                "main_effective_on",
                "main_reason_id",
                "main_reason_class",
            ]
        ],
        "04_details",
    )


if __name__ == "__main__":
    tests()
    z, end, hist = build()
    notices = inspect()
    a = attach(z, end, hist, notices)
    trial_counts(a)
    cases(a, notices)
