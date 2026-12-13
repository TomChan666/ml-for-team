"""【AI 辅助生成｜Codex · GPT-6】年报合并表行项目定位。"""

from decimal import Decimal
import re

import pandas as pd

from base import KEY, check_sources, report, require, table
from documents import text_pages
from public_index import check_index

# 匹配表头、年度、单位、项目与首列金额，禁止用全文出现过该数值替代。
SHEETS = ["资产负债表", "利润表", "现金流量表"]
LINES = {
    "total_assets": (0, "资产总计"),
    "total_liabilities": (0, r"(?<!流动)负债合计"),
    "total_current_assets": (0, r"(?<!非)流动资产合计"),
    "total_current_liabilities": (0, r"(?<!非)流动负债合计"),
    "revenue": (1, "营业收入"),
    "operating_profit": (1, "营业利润"),
    "net_profit": (1, r"(?<!经营)净利润"),
    "cfo_net": (2, "经营活动产生的现金流量净额"),
}


def locate(pages, year, field, symbol):
    n, label = LINES[field]
    name = SHEETS[n]
    text = "".join(pages)
    # 铖昌两年年报表头无子公司，未编合并报表，纳入政策另核。
    prefix = "合并" if symbol != "001270" else r"[123]、"
    if symbol == "600297" and field == "revenue":
        label += r"七、61"  # 广汇汽车合并利润表独立的附注号
    if symbol == "002211" and field == "operating_profit":
        label += "（亏损以“－”号填"  # 宏达新材表项右括号落在下一页
    titles = list(re.finditer(prefix + name, text))
    for t in titles:
        start = t.end()
        header = text[start : start + 155]
        if not re.search(r"单位[:：](?:人民币)?元", header):
            continue
        if str(year) + "年" not in header:
            continue
        # 仅在同一合并表内查。遇下一报表、母公司或后续附注即停止。
        tail = text[start : start + 4600]
        boundary = re.search(
            r"(母公司|合并|[1234]、)(?:资产负债表|利润表|现金流量表|所有者权益变动表)",
            tail,
        )
        if boundary:
            tail = tail[: boundary.start()]
        mat = re.search(
            label + r"(?:[（(][^）)]{1,30}[）)])?[:：]?"
            r"([-−－]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})",
            tail,
        )
        if mat:
            offset = start + mat.start()
            first_page = 1
            for part in pages:
                if offset < len(part):
                    break
                offset -= len(part)
                first_page += 1
            token = (
                mat[1].replace(",", "").replace("−", "-").replace("－", "-")
            )
            compare = None
            tag = ""
            if field in ("total_assets", "revenue"):
                value = re.match(r"([-−－]?[\d,]+\.\d{2})", tail[mat.end() :])
                require(value is not None, "比较列缺失")
                compare = Decimal(
                    value[1]
                    .replace(",", "")
                    .replace("−", "-")
                    .replace("－", "-")
                )
                if field == "total_assets":
                    pair = re.search(
                        str(year) + r"年12月31日(\d{4}年\d{1,2}月\d{1,2}日)",
                        header,
                    )
                    require(
                        pair
                        and pair[1]
                        in (f"{year}年1月1日", f"{year-1}年12月31日"),
                        "资产两期表头",
                    )
                    tag = pair[1]
                else:
                    require(f"{year}年度{year-1}年度" in header, "收入表头")
                    tag = f"{year-1}年度"
            return first_page, Decimal(token), compare, tag
    return "", None, None, ""


def run():
    check_sources()
    docs = check_index()
    d = table("financial").set_index(KEY)
    require(d.index.is_unique, "财务键冲突")
    values = []
    for r in docs[docs.role.isin(["annual", "previous"])].itertuples():
        prior = r.role == "previous"
        y = int(r.year) - int(prior)
        row = d.loc[(r.symbol, y)]
        require(
            row.published_on == pd.Timestamp(r.date), r.doc_id + " 日期不一致"
        )
        pages = text_pages(r)
        scope_page = ""
        if r.symbol == "001270":
            scope_page = 119 if prior else 123
            require(
                "无子公司，未编制合并财务报表" in pages[scope_page - 1],
                "铖昌合并范围声明",
            )
        for k in (["total_assets", "revenue"] if prior else LINES):
            page, amount, comp, tag = locate(pages, y, k, r.symbol)
            reference = None if pd.isna(row[k]) else Decimal(str(row[k]))
            flag = "未定位"
            if amount is not None:
                flag = "金额相符" if amount == reference else "差异待核"
            if (
                r.symbol == "001270"
                and amount == reference
                and amount is not None
            ):
                flag = "同额但未编合并表"
            values.append(
                dict(
                    case_id=r.case_id,
                    symbol=r.symbol,
                    year=y,
                    role=r.role,
                    variable=k,
                    sheet=("非合并" if r.symbol == "001270" else "合并")
                    + SHEETS[LINES[k][0]],
                    label=LINES[k][1].split(")")[-1],
                    unit="元",
                    scope_page=scope_page,
                    scope=(
                        "无子公司，未编合并报表，纳入政策待核"
                        if scope_page
                        else "合并表"
                    ),
                    db_amount=reference,
                    pdf_amount=amount,
                    comparative=comp if not prior else None,
                    second_heading=tag if not prior else "",
                    page=page,
                    result=flag,
                    doc_id=r.doc_id,
                    source=r.source,
                )
            )
    a = pd.DataFrame(values)
    require(
        len(a) == 20 * 8 + 14 * 2
        and not a.duplicated(["symbol", "year", "variable"]).any(),
        "金额检查粒度有误",
    )
    require(a.pdf_amount.notna().all(), "有未定位金额，须重核")
    comparative = a[a.comparative.notna()].copy()
    prev = (
        a[a.role.eq("previous")].set_index(["symbol", "variable"]).pdf_amount
    )
    require(prev.index.is_unique and len(comparative) == 40, "前期检查键")
    comparative["last_report"] = [
        prev.get((s, k))
        for s, k in zip(comparative.symbol, comparative.variable)
    ]
    comparative["comparison"] = [
        (
            "未取上期原件"
            if pd.isna(v)
            else ("相符" if u == v else "与上期原件不同")
        )
        for u, v in zip(comparative.comparative, comparative.last_report)
    ]
    report(comparative, "comparison_checks")
    print(comparative.groupby(["variable", "comparison"]).size())
    report(a, "amount_checks")
    print(a.groupby(["role", "result"]).size())
    print(
        a.loc[
            a.result != "金额相符",
            ["case_id", "year", "variable", "db_amount", "pdf_amount", "page"],
        ]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
