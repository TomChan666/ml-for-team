"""【AI 辅助生成】可选重查巨潮年报分类，按每家公司完整自然年取数，另存不覆盖冻结索引。"""

from datetime import datetime, timedelta, timezone
import json, re, sys, time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import pandas as pd
from common import BASE, DETAIL, check, original, unique, emit

sys.path.insert(0, str(BASE / "scripts"))
from public_index import URL, ORG

TZ = timezone(timedelta(hours=8))


def company(symbol, start, end):
    interval = f"{start}-01-01~{end}-12-31"
    rows = []
    page = 1
    while True:
        params = dict(
            column="szse",
            plate="",
            stock=symbol + "," + ORG[symbol],
            tabName="fulltext",
            pageSize=30,
            pageNum=page,
            searchkey="",
            category="category_ndbg_szsh",
            seDate=interval,
            isHLtitle="false",
        )
        request = Request(
            URL,
            data=urlencode(params).encode(),
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"},
        )
        for retry in range(3):
            try:
                time.sleep(0.38 + retry)
                with urlopen(request, timeout=20) as r:
                    obj = json.load(r)
                check(obj["announcements"] and obj["totalAnnouncement"] > 0, "空目录")
                break
            except Exception:
                if retry == 2:
                    raise
        for a in obj["announcements"]:
            check(a["secCode"] == symbol, "证券不符")
            day = (
                datetime.fromtimestamp(int(a["announcementTime"]) / 1000, TZ).date().isoformat()
            )
            title = re.sub("<[^>]+>", "", a["announcementTitle"]).strip()
            check(
                re.fullmatch(r"finalpage/[\d-]+/\d+\.[Pp][Dd][Ff]", a["adjunctUrl"]),
                "非报告文件",
            )
            rows.append(
                dict(
                    symbol=symbol,
                    period=interval,
                    entries=obj["totalAnnouncement"],
                    doc_id=a["announcementId"],
                    date=day,
                    title=title,
                    source="https://static.cninfo.com.cn/" + a["adjunctUrl"],
                )
            )
        if len(rows) >= obj["totalAnnouncement"]:
            break
        page += 1
    check(len(rows) == obj["totalAnnouncement"], "目录分页不完整")
    return rows


def main():
    docs = original("public_documents")
    reports = docs[docs.role.isin(["annual", "previous"])]
    rows = []
    for s, g in reports.groupby("symbol"):
        # 起点为最早一份财报的下一年1月1日，覆盖至最近一份财报披露年末。
        years = g["year"].astype(int) - g.role.eq("previous").astype(int)
        rows.extend(company(s, int(years.min() + 1), int(years.max() + 1)))
        print(s, len(rows), flush=True)
    d = pd.DataFrame(rows).sort_values(["symbol", "date", "doc_id"])
    unique(d, ["doc_id"])
    check(set(reports.doc_id) <= set(d.doc_id), "披露索引未覆盖原件")
    emit(d, "02_catalog_refresh", False)


if __name__ == "__main__":
    main()
