"""【AI 辅助生成｜Codex · GPT-6｜待本人复核】第一周边界案例。"""

import math
import pandas as pd

from base import OUT, KEY, require, report, save, table, check_sources
from public_index import check_index
from documents import text_pages
from features import VAR

GROUPS = ["首次警示候选", "摘帽后再警示", "直接退市待核", "晚披露"]
# 第 1 页特别提示、实施起始日或摘牌日。顺序对应公开清单中的案例编号。
EFFECTIVE = """2024-05-17 2026-04-22 2025-04-23 2025-04-24 2025-04-24
2025-04-25 2025-04-29 2025-04-30 2025-04-29 2025-04-29
2024-09-18 2024-08-30 2024-08-28 2020-07-20 2023-03-17
- 2022-09-28 2023-05-05 2022-07-01 2023-06-30""".split()
OLD = "2022-05-06 2020-05-06 2021-04-08 2020-04-30 2020-04-29".split()
REMOVED = "2023-06-21 2021-06-22 2022-05-23 2023-04-13 2021-07-15".split()
REVIEW = [
    "收到处罚决定与正式警示公告分开。5月16日公布实施其他风险警示，次日生效。",
    "两版数据库均早记一年。2026年4月18日仅为提示，21日正式公告，22日实施。该公告已在第二窗之外。",
    "原文涉及利润及扣除后收入条件。需再查是否有更早明确披露。",
    "正式警示公告已定位。两年均无子公司、未编合并表，是否纳入待核。",
    "扣非净利润和扣除后收入触发规则。不能直接把原因码解释为连续两年亏损。",
    "其他风险警示已于2023年撤销，2025年再实施。此前已退出首次风险集。",
    "撤销日为2021年6月22日，23日为恢复交易日。再警示不算首次。",
    "2021年先警示、2022年撤销、2025年再警示。此前经历不能重置。",
    "雪莱特曾受警示，2023年撤销。更名为星光股份后再受警示，需跨简称追溯。",
    "列示2020年警示至2021年摘帽。主库更早见2017年，补充历史还见2011年。",
    "连续低价摘牌。年报在4月30日当天披露，严格时点暂不试算。核此前是否有警示。",
    "低价摘牌，核对公告日、摘牌日与完整警示史后再决定退出标签。",
    "8月22日公告、28日摘牌，低价退市。此前无警示仍待全史核验。",
    "经历退市整理期后因低价摘牌，年报迟于4月30日。不能用该报做当期预测。",
    "换股吸收合并导致退出，不能归为财务困境。查明历史警示和退出处理。",
    "年报5月28日才披露，补充历史另见2012年警示候选，不能据主库空白判负。",
    "年报6月16日才披露。随后公告其他风险警示，存在资金占用，另查金额版本。",
    "年报迟报。警示公告首页明确2023年5月5日，正文另见2022年5月5日，保留冲突。",
    "年报与两类风险警示在6月30日披露，均晚于截面。不得回填4月。",
    "年报迟于截面，6月29日公告两类警示，次日实施。5月停牌不能替代警示日。",
]


def serial(case):
    return int(case[1:]) - 1


def audit_events(docs):
    events = table("clean_events")
    result = []
    for r in docs.itertuples():
        if r.role in ("annual", "previous"):
            continue
        i = serial(r.case_id)
        first = text_pages(r, 1)[0]
        v = dict(
            case_id=r.case_id,
            symbol=r.symbol,
            role=r.role,
            doc_id=r.doc_id,
            title=r.title,
            source=r.source,
            page=1,
            public_date=r.date,
        )
        if r.role == "possible":
            require("可能" in first and "提示" in first, "提示不符")
            result.append(dict(**v, check="可能提示，不能认作正式警示"))
            continue
        day = EFFECTIVE[i]
        if r.role == "earlier":
            day = OLD[i - 5]
        if r.role == "removal":
            day = REMOVED[i - 5]
        when = pd.Timestamp(day)
        marker = f"{when.year}年{when.month}月{when.day}日"
        require(marker in first and when >= pd.Timestamp(r.date), r.doc_id)
        # 仅在证据表保留冲突对照，禁止反向覆盖主库原值。
        conflict = r.case_id == "C02"
        date = "2025-04-21" if conflict else r.date
        raw = events[
            events.symbol.eq(r.symbol)
            & events.announced_on.eq(pd.Timestamp(date))
        ]
        require(len(raw) == 1, r.doc_id)
        line = raw.iloc[0]
        flag = (
            "withdrawal"
            if r.role == "removal"
            else ("ending" if 10 <= i <= 14 else "entry")
        )
        require(line[flag], r.doc_id)
        require(conflict or line.effective_on == when, r.doc_id + " 实施日期")
        check = "公告及首页日期相符"
        if conflict:
            check = "库内年份与公告冲突，隔离"
        if r.case_id == "C18":
            check = "首页相符，正文另有年份冲突"
        result.append(
            dict(
                **v,
                effect=day,
                check=check,
                events_row=int(line.events_row),
                company_id=line.company_id,
                security_id=line.security_id,
                db_date=line.announced_on.date(),
                db_effect=line.effective_on.date(),
                before=line.before,
                after=line.after,
                reason_id=line.reason_id,
                reason=line.reason,
                comments=line.comments,
            )
        )
    ev = pd.DataFrame(result).sort_values(["case_id", "public_date"])
    ev["events_row"] = ev.events_row.astype("Int64")
    require(len(ev) == 30 and ev.events_row.nunique() == 29, "事件行检查失败")
    report(ev, "notice_checks")
    return ev


def window(row, when):
    if pd.isna(when):
        return "未见，不能判负"
    if when <= row.score_date:
        return "截面前或当日"
    if when <= row.w1_end:
        return "未来一年"
    if when <= row.w2_end:
        return "满一年"
    return "两窗后"


def isolate(d, events):
    # 只有警示候选相对评分日位置发生变化的公司年进入该差异清单。
    issuer = events.query("case_id=='C02' and role=='notice'").iloc[0]
    s = d[d.company_id.eq(issuer.company_id)].copy()
    s["public_date"] = pd.Timestamp(issuer.public_date)
    s["old_position"] = [
        window(r, r.base_announced_on) for r in s.itertuples()
    ]
    s["new_position"] = [window(r, r.public_date) for r in s.itertuples()]
    bad = s[s.old_position != s.new_position]
    report(
        bad[
            [
                "symbol",
                "score_date",
                "w1_end",
                "w2_end",
                "base_announced_on",
                "public_date",
                "old_position",
                "new_position",
            ]
        ],
        "date_conflict",
    )
    require(len(bad) == 3, "明德隔离影响范围变化")
    d["event_conflict"] = d.index.isin(bad.index)
    # 紫鑫正文的年号歧义仅作待核，不擅自用正文中孤立日期改动公告日。
    d["text_warning"] = d.symbol.eq("002118") & d.base_announced_on.le(
        d.w2_end
    )
    d["review_window1"] = d.w1_check
    d["review_window2"] = d.w2_check
    for n in (1, 2):
        d.loc[d.event_conflict | d.text_warning, "review_window" + str(n)] = (
            "日期有疑，隔离"
        )
        d[f"y{n}"] = pd.Series(pd.NA, index=d.index, dtype="Int8")
    require(not d.approved_for_model.any(), "不得导出为正式预测数据")
    save(d, "review_panel")
    year = []
    for date, g in d.groupby("score_date"):
        ok = ~(
            g.event_conflict
            | g.text_warning
            | g.history_alert
            | g.date_alert
            | g.prior_alert
        )
        year.append(
            dict(
                date=date.date(),
                rows=len(g),
                strict=int(g.strict_time.sum()),
                isolated=int((g.event_conflict | g.text_warning).sum()),
                candidate1=int((ok & g.entry_in_w1).sum()),
                candidate2=int((ok & g.entry_in_w2).sum()),
                covered1=bool(g.w1_time_covered.all()),
                covered2=bool(g.w2_time_covered.all()),
                time1=(
                    int((ok & g.entry_in_w1 & g.strict_time).sum())
                    if g.w1_time_covered.all()
                    else None
                ),
                time2=(
                    int((ok & g.entry_in_w2 & g.strict_time).sum())
                    if g.w2_time_covered.all()
                    else None
                ),
                complete9=int(g[list(VAR)].notna().all(axis=1).sum()),
                approved=int(g.approved_for_model.sum()),
            )
        )
    report(pd.DataFrame(year), "annual_candidates")
    return d


def original_ratios(r, amounts):
    # 直接用当期公开原件，增长率用当期比较数，周转率仅使用明确标注的期初。
    here = amounts[amounts.role == "annual"].set_index("variable")
    require(len(here) == 8 and here.index.is_unique, "当期金额缺漏")
    a = here.pdf_amount.astype(float)
    open_tag = here.loc["total_assets", "second_heading"]
    opened = float(here.loc["total_assets", "comparative"])
    sales = float(here.loc["revenue", "comparative"])
    out = dict(
        symbol=r.symbol,
        score_date=r.score_date.date(),
        opening_tag=open_tag,
        asset_comparison=opened,
        sales_comparison=sales,
    )
    if not r.strict_time:
        return dict(**out, status="当日或迟报，不试算")
    if r.symbol == "001270":
        return dict(**out, status="无合并表，不纳入原文比率")
    start = open_tag.endswith("年1月1日")
    asset = a.total_assets
    require(
        min(sales, asset, opened, a.revenue, a.total_liabilities) > 0,
        "检查分母",
    )
    return dict(
        **out,
        status="按原件试算" if start else "无明确期初，周转率留空",
        roa=a.net_profit / asset,
        op_margin=a.operating_profit / a.revenue,
        leverage=a.total_liabilities / asset,
        working_capital=(a.total_current_assets - a.total_current_liabilities)
        / asset,
        turnover=2 * a.revenue / (asset + opened) if start else None,
        growth=a.revenue / sales - 1,
        log_assets=math.log(asset),
        cfo_assets=a.cfo_net / asset,
        cfo_debt=a.cfo_net / a.total_liabilities,
    )


def run():
    check_sources()
    docs = check_index()
    ev = audit_events(docs)
    d = isolate(table("ratios"), ev)
    ids = table("issuer_check").set_index(["company_id", "score_date"])
    require(ids.index.is_unique and len(ids) == len(d), "主体直连表")
    m = pd.read_csv(OUT / "amount_checks.csv", dtype=str)
    selected = docs[docs.role.eq("annual")].copy()
    selected["year"] = selected.year.astype(int)
    require(not selected.duplicated(KEY).any(), "样本键")
    inputs = d.set_index(KEY, drop=False)
    require(inputs.index.is_unique, "候选面板键")
    sample = []
    numbers = []
    for q in selected.itertuples():
        i = serial(q.case_id)
        r = inputs.loc[(q.symbol, q.year)]
        issuer = ids.loc[(r.company_id, r.score_date)]
        require(
            issuer.symbol == q.symbol
            and r.published_on == pd.Timestamp(q.date),
            "公布日与代码",
        )
        subset = ev[ev.case_id == q.case_id]
        row = subset[subset.role == "notice"]
        note = row.iloc[0] if len(row) else None
        if note is not None:
            require(note.company_id == r.company_id, "主体不同")
        if 5 <= i <= 9:
            require(
                subset.role.tolist() == ["earlier", "removal", "notice"]
                and r.prior_alert
                and pd.Timestamp(subset.iloc[1].effect)
                < r.score_date
                < pd.Timestamp(note.public_date),
                "再警示时序",
            )
        if 10 <= i <= 14:
            require(
                pd.isna(issuer.base_id_day)
                and pd.isna(issuer.past_id_day)
                and r.exit_known_on == pd.Timestamp(note.effect),
                "退市候选",
            )
        if i >= 15:
            require(r.timing == "晚于", "迟报")
        if i < 5:
            require(
                pd.Timestamp(note.db_date) == issuer.base_id_day
                and not r.prior_alert
                and not r.history_alert,
                "首次候选",
            )
        amounts = m[m.case_id == q.case_id]
        numbers.append(dict(case_id=q.case_id, **original_ratios(r, amounts)))
        public_day = (
            pd.Timestamp(note.public_date) if note is not None else pd.NaT
        )
        place = window(r, public_day)
        if i == 1:
            place = "库内满一年，正式公告在两窗后"
        if 5 <= i <= 9:
            place = "此前已警示，排除再次事件"
        if 10 <= i <= 14:
            place = "终止上市，非警示日"
        if i >= 15:
            place = "迟报，截面不可用"
        if i == 13:
            place = "退市且迟报，截面不可用"
        checks = (
            "原文日期冲突"
            if r.event_conflict or r.text_warning
            else (
                "三次变更原件齐全"
                if 5 <= i <= 9
                else (
                    "有退出原件，历史待核"
                    if 10 <= i <= 14
                    else (
                        "迟报日期相符"
                        if i >= 15
                        else "实施原件已核，首次性待核"
                    )
                )
            )
        )
        sample.append(
            dict(
                case_id=q.case_id,
                group=GROUPS[i // 5],
                symbol=q.symbol,
                stock_name=r.stock_name,
                company_id=r.company_id,
                year=q.year,
                score_date=r.score_date.date(),
                published_on=q.date,
                timing=r.timing,
                db_notice=note.db_date if note is not None else None,
                public_notice=note.public_date if note is not None else None,
                effect=note.effect if note is not None else None,
                position=place,
                evidence=checks,
                ai_comment=REVIEW[i],
                matched=int((amounts.result == "金额相符").sum()),
                different=int((amounts.result == "差异待核").sum()),
                non_consolidated=int(
                    (amounts.result == "同额但未编合并表").sum()
                ),
                annual_link=q.source,
                notice_link=note.source if note is not None else None,
                first_id_date=issuer.base_id_day,
                earlier_id_date=issuer.past_id_day,
                window_1=r.review_window1,
                window_2=r.review_window2,
                w1_end=r.w1_end,
                w2_end=r.w2_end,
                w1_time_covered=r.w1_time_covered,
                w2_time_covered=r.w2_time_covered,
                event_row=note.events_row if note is not None else None,
                dates_row=int(r.dates_row),
                bs_row=int(r.bs_row),
                inc_row=int(r.inc_row),
                cf_row=int(r.cf_row),
                reason_code=note.reason_id if note is not None else None,
                reason=note.reason if note is not None else None,
                approved_for_model=False,
            )
        )
    sample = pd.DataFrame(sample)
    sample["event_row"] = sample.event_row.astype("Int64")
    for key in ["first_id_date", "earlier_id_date", "w1_end", "w2_end"]:
        sample[key] = sample[key].dt.date
    require(
        len(sample) == 20
        and sample.groupby("group").size().eq(5).all()
        and sample.symbol.is_unique,
        "抽核数量",
    )
    report(sample, "trial")
    out = pd.DataFrame(numbers)
    require(
        out.roa.count() == 12 and out.turnover.count() == 10, "原件比率有效数"
    )
    report(out, "statement_trial")
    keep = [
        "case_id",
        "symbol",
        "company_id",
        "score_date",
        "year",
        "published_on",
        "timing",
        "group",
        "position",
        "evidence",
        "window_1",
        "window_2",
        "w1_end",
        "w2_end",
        "w1_time_covered",
        "w2_time_covered",
        "reason_code",
        "reason",
        "approved_for_model",
    ]
    preview = sample[keep].copy()
    for k in VAR:
        preview[k] = out[k]
    for k in ["y1", "y2"]:
        preview[k] = pd.Series(pd.NA, index=preview.index, dtype="Int8")
    require(
        out.case_id.equals(preview.case_id)
        and out.symbol.equals(preview.symbol),
        "原件比率错行",
    )
    for field in ["score_date", "w1_end", "w2_end", "published_on"]:
        preview[field] = pd.to_datetime(preview[field], errors="raise").astype(
            "datetime64[us]"
        )
    save(preview, "trial_20")
    report(preview, "trial_20")
    print(sample.groupby(["group", "timing"]).size())
    print(out.status.value_counts())


if __name__ == "__main__":
    run()
