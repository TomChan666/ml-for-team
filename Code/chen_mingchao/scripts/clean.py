"""【AI 辅助生成】04-3：显式解析日期，保留主键及来源行。"""

import pandas as pd

from base import KEY, check_sources, log_json, report, require, save, table

FIELDS = {
    "bs": [
        "total_assets",
        "total_liabilities",
        "total_current_assets",
        "total_current_liabilities",
    ],
    "inc": ["revenue", "net_profit", "operating_profit"],
    "cf": ["cfo_net"],
}
MAP = {
    "roster": {
        "Symbol": "symbol",
        "EndDate": "report_date",
        "ListedCoID": "company_id",
        "IndustryCode": "industry",
        "LISTINGDATE": "listed_on",
        "LISTINGSTATE": "listing_state",
        "ShortName": "stock_name",
    },
    "dates": {
        "Stkcd": "symbol",
        "Accper": "report_date",
        "Annodt": "published_on",
    },
    "firms": {
        "Stkcd": "symbol",
        "ListedDate": "listed_on",
        "Stktype": "stock_type",
        "DelistedDate": "exit_on",
        "Stknme": "firm_name",
    },
    "market": {
        "Stkcd": "symbol",
        "Markettype": "market_code",
        "Listdt": "market_listed_on",
        "DelistedDate": "market_exit_on",
    },
}
EVENT = {
    "Symbol": "symbol",
    "DeclareDate": "announced_on",
    "ChangeDate": "effective_on",
    "ChangedItem": "kind",
    "InstitutionID": "company_id",
    "SecurityID": "security_id",
    "ValueBefore": "before",
    "ValueAfter": "after",
    "VALUE": "reason",
    "ReasonID": "reason_id",
    "Comments": "comments",
}
MAP.update(events=EVENT, history=EVENT)
for name, fields in FIELDS.items():
    MAP[name] = {
        "stkcd": "symbol",
        "accper": "report_date",
        "if_correct": name + "_corrected",
        "declare_date": name + "_revision",
        **{f: f for f in fields},
    }


def check_key(frame, cols):
    require(not frame[cols].isna().any().any(), "缺键 " + str(cols))
    require(not frame.duplicated(cols).any(), "同键冲突 " + str(cols))
    require(frame.symbol.str.fullmatch(r"\d{6}").all(), "代码格式")


def names(frame):
    # 中文简称可能含空格、全角星号、未股改 S 前缀。仅生成候选。
    before, after = [
        s.str.normalize("NFKC").str.upper().str.replace(r"\s+", "", regex=True)
        for s in (frame.before, frame.after)
    ]
    pre = before.str.match(r"^S?\*?ST")
    post = after.str.match(r"^S?\*?ST")
    rename = frame.kind.eq("证券简称")
    removal = frame.reason_id.str.contains(r"(?:^|,)S1509(?:,|$)", na=False)
    frame["reversed_dates"] = frame.announced_on.gt(frame.effective_on)
    frame["entry"] = rename & ~pre & post & ~removal
    frame["withdrawal"] = rename & pre & ~post
    frame["ambiguous"] = rename & (~pre & post & removal)
    frame["ending"] = frame.kind.eq("上市状态") & frame.after.eq("终止上市")
    frame["group_rule"] = (
        rename & ~before.str.match(r"^\*?ST") & after.str.match(r"^\*?ST")
    )
    frame["comment_url"] = frame.comments.str.extract(
        r"(https?://[A-Za-z0-9./?%=&_:#-]+)", expand=False
    )
    return frame.sort_values(
        ["symbol", "announced_on", "effective_on", "kind"]
    )


def clean(name, mapping):
    original = table("input_" + name)
    frame = original
    keys = KEY
    if name == "dates":
        frame = frame.loc[frame.Reptyp.eq("4.0")].copy()
    if name in FIELDS:
        require(frame.typrep.eq("A").all(), name + " 报表口径")
    data = frame[["source_row", *mapping]].rename(columns=mapping).copy()
    for col in data.columns:
        if col.endswith("_on") or col == "report_date":
            data[col] = pd.to_datetime(
                data[col], format="%Y-%m-%d", errors="raise"
            )
        if col.endswith("_revision"):
            data[col] = data[col].replace("", pd.NA)
    if "report_date" in data:
        require(data.report_date.dt.strftime("%m-%d").eq("12-31").all(), name)
        data["year"] = data.report_date.dt.year
    if name == "firms":
        # 同码历史上市阶段分开，不能按证券代码任取一行。
        keys = ["symbol", "listed_on"]
        dup = data.loc[data.symbol.duplicated(False)].sort_values(keys)
        prior_exit = dup.groupby("symbol").exit_on.shift()
        repeat = dup.symbol.duplicated()
        require(
            (prior_exit[repeat] < dup.loc[repeat, "listed_on"]).all(),
            "上市时段重叠或未知",
        )
        report(dup, "listing_intervals")
    elif name == "market":
        keys = ["symbol"]
    elif name in ("events", "history"):
        data = names(data)
        keys = ["symbol", "effective_on", "kind"]
        require(not data.source_row.duplicated().any(), name)
    data = data.rename(columns={"source_row": name + "_row"})
    check_key(data, keys)
    require(not data.drop(columns=[name + "_row"]).duplicated().any(), name)
    save(data, "clean_" + name)
    return {
        "input": len(original),
        "kept": len(data),
        "removed": len(original) - len(data),
        "rule": "只取 Reptyp=4 年报" if name == "dates" else "保留所有原行",
        "keys": keys,
        "companies_by_code": data.symbol.nunique(),
        "nulls": data.isna().sum().to_dict(),
        "types": data.dtypes.astype(str).to_dict(),
    }


def run():
    check_sources()
    stats = {n: clean(n, m) for n, m in MAP.items()}
    log_json(stats, "cleaning")
    print({n: r["kept"] for n, r in stats.items()})
    rows = [
        {"source": n, "original": k, "standard": v}
        for n, m in MAP.items()
        for k, v in m.items()
    ]
    report(pd.DataFrame(rows), "column_map")
    for n in ["events", "history"]:
        df = table("clean_" + n)
        print(
            n,
            df[
                ["entry", "withdrawal", "ending", "ambiguous", "group_rule"]
            ].sum(),
        )
        save(
            df.loc[
                df.reversed_dates | df.ambiguous | df.entry.ne(df.group_rule)
            ],
            "exceptions_" + n,
        )


if __name__ == "__main__":
    run()
