"""【AI 辅助生成｜Codex · GPT-6】04 原件定位。检索命中不能自动认定“首次”。"""

import fitz
from common import pd, PDF, original, check, unique, digest, re, emit, save

DECISIONS = dict(
    C11="2024-09-06", C12="2024-08-09", C13="2024-08-21", C14="2020-05-27", C15="2023-03-15"
)
DATES = dict(
    C11="2024-09-18", C12="2024-08-30", C13="2024-08-28", C14="2020-07-20", C15="2023-03-17"
)
ANCHORS = {
    "1225115454": {1: ["可能被实施"]},
    "1225132337": {1: ["2026年4月22日"], 4: ["2026年4月21日"]},
    "1210302800": {1: ["2021年6月22日起撤销"], 2: ["2021年6月23日", "撤销"]},
    "1219869897": {104: ["2021年6月23日起撤销"]},
    "1216618141": {109: ["2021年6月23日起撤销"]},
    "1207916139": {4: ["不再进行退市风险警示"]},
    "1216701340": {1: ["2023年5月5日", "2022年5月5日"]},
    "1213877755": {i: ["风险警示"] for i in [63, 65, 69]},
    "1213879756": {i: ["风险警示"] for i in [3, 48, 107]},
    "1217155784": {3: ["已被实施退市风险警示"], 4: ["风险警示"]},
}
CHANGES = dict(
    C02="4月18日仅提示，原件为2026年4月21日公告、22日生效。库内提前一年，隔离，不延伸覆盖。",
    C07="撤销公告第1页写6月22日，第2页复牌并撤销指向23日，两份年报支持23日。保留冲突，不重置首次。",
    C14="年报第4页说明终止上市决定后不再作退市风险警示处理，仍须核全部早期历史。",
    C18="实施公告第1页同时出现2023年和2022年5月5日，前报仅提示风险。隔离生效日冲突。",
    C19="年报第3、48、107页同日涉及两类实施，晚于评分。",
    C20="年报第3—4页与同日警示公告合看，5月停牌不作首次公告。",
)


def chinese(d):
    a, b, c = map(int, d.split("-"))
    return f"{a}年{b}月{c}日"


def inspect():
    docs = original("public_documents")
    notices = original("notice_checks")
    unique(docs, ["doc_id"])
    unique(notices, ["doc_id"])
    check(
        len(docs) == 64 and len(notices) == 30 and set(ANCHORS) <= set(docs.doc_id), "文档总量"
    )
    n = notices.set_index("doc_id")
    rows = []
    hits = []
    for r in docs.itertuples():
        f = PDF / (r.doc_id + ".pdf")
        check(digest(f.read_bytes()) == r.sha256, "PDF改变")
        with fitz.open(f) as doc:
            check(len(doc) == int(r.pages), "页数")
            pages = {i + 1: re.sub(r"\s+", "", pg.get_text()) for i, pg in enumerate(doc)}
        points = ANCHORS.get(r.doc_id, {})
        for i, keywords in points.items():
            check(all(w in pages[i] for w in keywords), r.doc_id + " 页码或原文有误")
        annual = r.role in ("annual", "previous")
        found = []
        if annual:
            for i, t in pages.items():
                m = re.search(r"风险警示|特别处理|(?:\*|＊)ST|被实施.{0,10}警示", t, re.I)
                if m:
                    found.append(i)
                    hits.append(
                        dict(
                            case_id=r.case_id,
                            doc_id=r.doc_id,
                            page=i,
                            context=t[max(0, m.start() - 65) : m.end() + 65],
                        )
                    )
        else:
            z = n.loc[r.doc_id]
            check(
                z.case_id == r.case_id
                and z.public_date == r.index_day
                and z.source == r.source,
                "原件与索引",
            )
            if r.case_id in DATES:
                text = pages[1] + pages[2]
                check(
                    z.effect == DATES[r.case_id]
                    and all(chinese(day) in text for day in (DECISIONS[r.case_id], z.effect)),
                    "退出日",
                )
                points = {1: [], 2: []}
            elif not points:
                points = {int(z.page): []}
        rows.append(
            dict(
                case_id=r.case_id,
                doc_id=r.doc_id,
                role=r.role,
                published=r.index_day,
                effect="" if annual else z.effect,
                effect_disputed=r.doc_id in {"1210302800", "1216701340"},
                effect_alt={"1210302800": "2021-06-23", "1216701340": "2022-05-05"}.get(
                    r.doc_id, ""
                ),
                db_year_disputed=r.doc_id == "1225132337",
                decision=DECISIONS.get(r.case_id, "") if not annual else "",
                pages="、".join(map(str, points)),
                hit_pages="、".join(map(str, found)),
                source=r.source + "#page=" + str(min(points or found or [1])),
            )
        )
    emit(pd.DataFrame(rows), "04_documents")
    emit(pd.DataFrame(hits), "04_page_hits", False)
    save(notices, "04_original_notices")
    print("原件", len(rows), "年报关键词命中页", len(hits))
    return notices
