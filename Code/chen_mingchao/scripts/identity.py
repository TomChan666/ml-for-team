"""【AI 辅助生成｜Codex · GPT-6】事件主体号直连与证券边界。"""

import pandas as pd
from base import check_sources, report, require, save, table

PAIR = ["symbol", "company_id"]


def source_id(name, original, index):
    raw = table("input_" + name).set_index("source_row")
    clean = table("clean_" + name)
    require(raw.index.is_unique and clean[index].is_unique, name)
    require(len(clean) == len(raw), name)
    v = clean[index].map(raw[original])
    require(v.notna().all() and v.eq(clean.company_id).all(), original)
    return clean


def first(events, flag):
    # 取完整原始行，避免把不同记录的非空字段拼在一起。
    o = events.loc[events[flag]].sort_values(
        ["company_id", "announced_on", "effective_on", "symbol"]
    )
    return o.drop_duplicates("company_id")


def run():
    check_sources()
    e = source_id("events", "InstitutionID", "events_row")
    r = source_id("roster", "ListedCoID", "roster_row")
    h = source_id("history", "InstitutionID", "history_row")
    d = table("ratios")
    require(
        not d.duplicated(["company_id", "score_date"]).any(), "主体截面重复"
    )
    pairs = r[PAIR].drop_duplicates()
    require(pairs.symbol.is_unique, "主表一证券跨主体")
    m = pairs.set_index("symbol").company_id
    a = e[["events_row", *PAIR, "entry", "ending"]].copy()
    a["id_in_roster"] = a.company_id.isin(r.company_id)
    a["via_symbol"] = a.symbol.map(m)
    a["common_code"] = a.via_symbol.notna()
    require(a.id_in_roster.all(), "出现名录外主体")
    require(
        a.via_symbol[a.common_code].eq(a.company_id[a.common_code]).all(),
        "主体号冲突",
    )
    report(a[~a.common_code], "symbol_misses")
    both = e[PAIR].drop_duplicates()
    report(
        both[both.duplicated("company_id", keep=False)].sort_values(
            PAIR[::-1]
        ),
        "multi_securities",
    )
    groups = []
    for name, sub in [
        ("主库全部", a),
        ("主库警示", a[a.entry]),
        ("主库终止上市", a[a.ending]),
    ]:
        groups.append(
            dict(
                group=name,
                rows=len(sub),
                codes=sub.symbol.nunique(),
                issuers=sub.company_id.nunique(),
                matched_issuers=sub.loc[
                    sub.id_in_roster, "company_id"
                ].nunique(),
                missed_by_symbol=int((~sub.common_code).sum()),
            )
        )
    report(pd.DataFrame(groups), "identity_counts")
    print(groups)
    results = []
    z = d[
        [
            "company_id",
            "symbol",
            "score_date",
            "base_announced_on",
            "past_announced_on",
            "delist_announced_on",
        ]
    ].copy()
    for src, flag, name in [
        (e, "entry", "base"),
        (h, "entry", "past"),
        (e, "ending", "delist"),
    ]:
        events = first(src, flag).set_index("company_id")
        require(events.index.is_unique, "聚合后主体不唯一")
        # many-to-one，按主体直接取候选；两侧未匹配另存。
        row_key = "history_row" if name == "past" else "events_row"
        z[name + "_source_row"] = z.company_id.map(events[row_key])
        col = name + "_id_day"
        z[col] = z.company_id.map(events.announced_on)
        z[name + "_id_symbol"] = z.company_id.map(events.symbol)
        old = z[name + "_announced_on"]
        diff = ~(z[col].eq(old) | (z[col].isna() & old.isna()))
        left = ~z.company_id.isin(events.index)
        right = ~events.index.isin(z.company_id)
        save(
            z.loc[left, ["company_id", "symbol", "score_date"]],
            "id_" + name + "_left",
        )
        save(events.loc[right].reset_index(), "id_" + name + "_right")
        results.append(
            dict(
                step=name,
                rows=len(z),
                matched=int((~left).sum()),
                left_missing=int(left.sum()),
                right_issuers=len(events),
                right_missing=int(right.sum()),
                changes=int(diff.sum()),
            )
        )
        if flag == "entry":
            require(not diff.any(), "警示跨证券日期差异须逐案核实")
        else:
            report(z.loc[diff], "exit_if_id_only")
    require(len(z) == len(d) and z[PAIR].equals(d[PAIR]), "行序或证券变化")
    report(pd.DataFrame(results), "identity_comparison")
    # 只传递按主体匹配的警示，退出仍以当前证券为准。
    save(
        z.drop(
            columns=["delist_id_day", "delist_source_row", "delist_id_symbol"]
        ),
        "issuer_check",
    )
    print(results)


if __name__ == "__main__":
    run()
