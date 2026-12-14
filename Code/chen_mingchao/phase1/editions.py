"""【AI 辅助生成】02 在巨潮年报分类可查范围内确认原件顺序，独立保留数据库冲突。"""

import re, sys
from decimal import Decimal
from urllib.request import urlopen
import fitz
import numpy as np
import pandas as pd
from common import (
    BASE,
    PDF,
    CODE,
    KEY,
    check,
    unique,
    digest,
    mid,
    original,
    emit,
    save,
    text_csv,
    evidence,
    count,
)

sys.path.insert(0, str(BASE / "scripts"))
from amounts import locate, LINES
from documents import text_pages

NOTE = "https://static.cninfo.com.cn/finalpage/2023-04-18/1216443472.PDF"
HASH = "595a08987b6dd4b3e66e61aa2ab3fb23024c27d7474ea8deab784a17a2b0c2bb"


def note_check():
    p = BASE / "local/phase1_support/1216443472.pdf"
    if not p.exists():
        with urlopen(NOTE, timeout=30) as r:
            b = r.read()
        check(digest(b) == HASH, "更正公告原件有变动")
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.open("xb") as handle:
            handle.write(b)
    check(digest(p.read_bytes()) == HASH, "更正公告哈希")
    with fitz.open(p) as doc:
        s = re.sub(r"\s+", "", doc[0].get_text())
        check(
            all(
                w in s
                for w in (
                    "003032",
                    "2023年4月18日",
                    "披露了《2022年年度报告》",
                    "经事后核查",
                    "更正",
                )
            ),
            "未获同日版本证据",
        )


def catalog():
    note_check()
    p = CODE / "sources/annual_catalog.csv"
    check(
        digest(p.read_bytes().replace(b"\r\n", b"\n"))
        == "70269ed986cd5a8f5b743d69fb9e0fab42dbe00b5ad10f9e82a32fe6fe52cbfc",
        "年度目录版本不符",
    )
    d = text_csv(p)
    unique(d, ["doc_id"])
    check(
        d.groupby("symbol").doc_id.transform("count").eq(d.entries.astype(int)).all(),
        "分页覆盖不足",
    )
    f = d[~d.title.str.contains("摘要")].copy()
    f["year"] = f.title.str.extract(r"(\d{4})年年度报告", expand=False).astype(int)
    f["later"] = f.title.str.contains(r"(?:更正|更新|修正|修订)后")
    first = f[~f.later].copy()
    unique(first, KEY)
    check(len(first) == 34 and len(f) == 39, "索引报告数")
    rows = []
    for item in first.itertuples():
        g = f[(f.symbol == item.symbol) & (f.year == item.year)]
        day = pd.Timestamp(item.date)
        check(
            item.period[:10] == f"{item.year+1}-01-01"
            or item.period[:10] < f"{item.year+1}-01-01",
            "窗口起点",
        )
        check(item.date == g.date.min() and item.date <= item.period[-10:], "在此前另有全文")
        other = g[g.later]
        same = other.date.eq(item.date).any()
        if same:
            check(
                item.doc_id == "1216437448" and set(other.doc_id) == {"1216443473"},
                "同日版本需另查",
            )
        rows.append(
            dict(
                doc_id=item.doc_id,
                symbol=item.symbol,
                year=item.year,
                indexed_on=day,
                source=item.source,
                versions=len(g),
                revision_ids="|".join(other.doc_id),
                tie_note=NOTE if same else "",
                catalog_first=True,
            )
        )
    return pd.DataFrame(rows)


def cell(pages, r, field):
    # 宏达新材2022版的利润表未跨页。铖昌2022版的非合并表项在页间断行。
    if field == "operating_profit" and r.doc_id == "1216246460":
        m = re.search(r"三、营业利润（亏损以“－”号填([,\d]+\.\d{2})", pages[108])
        check(m and "列）加：营业外收入" in pages[109], "铖昌营业利润跨页")
        return 109, Decimal(m[1].replace(",", "")), None, ""
    if field == "operating_profit" and r.doc_id == "1216692158":
        m = re.search(r"营业利润（亏损以“－”号填列）([,\d]+\.\d{2})", pages[76])
        check(m is not None and "合并利润表" in "".join(pages[74:77]), "宏达2022合并营业利润")
        return 77, Decimal(m[1].replace(",", "")), None, ""
    return locate(pages, r.year, field, r.symbol)


def amounts():
    raw = original("public_documents")
    reports = raw[raw.role.isin(["annual", "previous"])].copy()
    reports["year"] = reports.year.astype(int) - reports.role.eq("previous").astype(int)
    doc = reports.merge(
        catalog(), on=["doc_id", "source"] + KEY, how="outer", indicator=True, validate="1:1"
    )
    check(doc._merge.eq("both").all(), "索引、原件或选择范围不一致")
    doc = doc.sort_values(["case_id", "year"])
    baseline = original("amount_checks")
    baseline["year"] = baseline.year.astype(int)
    old = baseline.set_index(KEY + ["variable"])
    unique(baseline, KEY + ["variable"])
    finance = mid("financial").set_index(KEY)
    check(finance.index.is_unique, "数据库必须唯一")
    values = []
    for r in doc.itertuples():
        check(digest((PDF / (r.doc_id + ".pdf")).read_bytes()) == r.sha256, "年报文件哈希变动")
        stock = finance.loc[(r.symbol, r.year)]
        check(
            stock.published_on == r.indexed_on == pd.Timestamp(r.index_day),
            "实际日期与独立索引不符",
        )
        pages = text_pages(r)
        consolidated = r.symbol != "001270"
        if not consolidated:
            scope_page = 123 if r.role == "annual" else 119
            check("无子公司，未编制合并财务报表" in pages[scope_page - 1], "报表范围依据")
        for key, (kind, _) in LINES.items():
            page, val, comp, heading = cell(pages, r, key)
            check(val is not None, (r.case_id, r.year, key))
            db = Decimal(str(stock[key]))
            table = ("bs", "inc", "cf")[kind]
            revision = stock[table + "_revision"]
            revised_after = (
                any(pd.Timestamp(d) > stock.score_date for d in str(revision).split(","))
                if pd.notna(revision)
                else False
            )
            idx = (r.symbol, r.year, key)
            flag = (
                "同额但未编合并表"
                if not consolidated and val == db
                else ("金额相符" if val == db else "差异待核")
            )
            if idx in old.index:
                prior = old.loc[idx]
                check(
                    int(prior.page) == page
                    and Decimal(prior.db_amount) == db
                    and Decimal(prior.pdf_amount) == val
                    and prior.result == flag,
                    idx,
                )
                if prior.comparative:
                    check(
                        Decimal(prior.comparative) == comp and prior.second_heading == heading,
                        "比较列不一致",
                    )
            values.append(
                dict(
                    case_id=r.case_id,
                    symbol=r.symbol,
                    year=r.year,
                    role=r.role,
                    doc_id=r.doc_id,
                    source=r.source,
                    variable=key,
                    page=page,
                    pdf=str(val),
                    db=str(db),
                    delta=str(val - db),
                    comparison=str(comp) if comp is not None else "",
                    heading=heading,
                    source_row=int(stock[table + "_row"]),
                    table=table,
                    correction_dates=revision,
                    revision_after_score=revised_after,
                    prior_check=idx in old.index,
                    scope="合并" if consolidated else "未编合并表",
                    result=flag,
                )
            )
    a = pd.DataFrame(values)
    unique(a, KEY + ["variable"])
    check(
        len(a) == 272 and a.prior_check.sum() == 188 and a.groupby("doc_id").size().eq(8).all(),
        "回查范围",
    )
    check(
        a.loc[a.prior_check, "result"].value_counts().to_dict()
        == {"金额相符": 156, "差异待核": 22, "同额但未编合并表": 10},
        "原件复查计数",
    )
    check(
        a.loc[a.prior_check & a.result.eq("差异待核"), "revision_after_score"].all(),
        "先前差异需再查",
    )
    emit(a, "02_amount_trail", False)
    emit(
        a[a.result.ne("金额相符")][
            [
                "case_id",
                "year",
                "doc_id",
                "variable",
                "page",
                "prior_check",
                "result",
                "revision_after_score",
                "source",
            ]
        ],
        "02_anomalies",
    )
    dif = (
        a.assign(diff=a.result.eq("差异待核"))
        .groupby("doc_id")
        .agg(differences=("diff", "sum"), fields=("variable", "size"))
        .reset_index()
    )
    doc = doc.merge(dif, on="doc_id", validate="1:1")
    doc["consolidated"] = doc.symbol.ne("001270")
    doc["before"] = doc.indexed_on.lt(pd.to_datetime((doc.year + 1).astype(str) + "-04-30"))
    doc["clean_match"] = doc.consolidated & doc.differences.eq(0)
    doc["first_usable"] = doc.consolidated & doc.before & doc.catalog_first
    emit(
        doc[
            [
                "case_id",
                "role",
                "symbol",
                "year",
                "doc_id",
                "indexed_on",
                "versions",
                "revision_ids",
                "tie_note",
                "source",
                "fields",
                "catalog_first",
                "consolidated",
                "differences",
                "before",
                "first_usable",
            ]
        ],
        "02_doc_evidence",
    )
    print("188 + 84", a.groupby(["prior_check", "result"]).size().to_dict())
    return doc


def main():
    doc = amounts()
    panel = mid("review_panel")
    unique(panel, KEY)
    x = panel[KEY + ["company_id", "score_date", "timing", "has_revision"]].merge(
        doc[
            KEY
            + [
                "case_id",
                "doc_id",
                "catalog_first",
                "consolidated",
                "differences",
                "first_usable",
                "clean_match",
            ]
        ],
        on=KEY,
        how="outer",
        indicator=True,
        validate="1:1",
    )
    emit(x.loc[x._merge != "both", KEY + ["doc_id", "_merge"]], "02_doc_anti", False)
    use = x.loc[x._merge != "right_only"].copy()
    check(len(use) == 28001, "底表口径")
    use["located"] = use._merge.eq("both")
    use["status"] = np.select(
        [~use.located, use.consolidated.eq(False), use.differences.gt(0)],
        ["未取得原件", "未编合并表", "原件与库值差异"],
        default="首份原件八项同额",
    )
    use["eligible_pdf"] = use.first_usable.eq(True)
    use["score_year"] = use.year + 1
    use["n"] = 1
    use["unknown"] = ~use.located
    use["non_group"] = use.consolidated.eq(False)
    use["conflict"] = use.differences.gt(0)
    use["same_amount"] = use.clean_match.eq(True)
    use["db_clear_before"] = use.same_amount & use.eligible_pdf
    use["strict"] = use.timing.eq("早于")
    use["revised_before_pool"] = use.has_revision & use.strict
    fields = [
        "n",
        "located",
        "unknown",
        "non_group",
        "conflict",
        "same_amount",
        "strict",
        "revised_before_pool",
        "eligible_pdf",
        "db_clear_before",
    ]
    g = count(use, ["year", "score_year"], fields)
    check(
        g[["unknown", "non_group", "conflict", "same_amount"]].sum(axis=1).eq(g.n).all(),
        "版本分母未闭合",
    )
    emit(g, "02_coverage")
    print(g.to_string(index=False))
    save(
        use[KEY + ["status", "eligible_pdf", "db_clear_before", "doc_id", "case_id"]],
        "02_panel",
    )
    all_docs = doc.assign(
        reports=1, different=doc.differences.gt(0), matched_on_time=doc.clean_match & doc.before
    )
    annual = count(
        all_docs,
        ["year"],
        [
            "reports",
            "catalog_first",
            "consolidated",
            "different",
            "clean_match",
            "before",
            "first_usable",
            "matched_on_time",
        ],
    )
    emit(annual, "02_reports")
    print(annual.to_string(index=False))
    evidence(
        "02_checks",
        {
            "documents": len(doc),
            "outside": int(x._merge.eq("right_only").sum()),
            "correction_notice": NOTE,
            "sha256": HASH,
        },
    )


if __name__ == "__main__":
    main()
