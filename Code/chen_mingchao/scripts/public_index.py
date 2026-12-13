"""【AI 辅助生成｜Codex · GPT-6】按巨潮披露索引独立验证日期。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
import re
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from base import REF, require
from documents import sources

ORG = {
    "600297": "gssh0600297",
    "002748": "9900023138",
    "002932": "gfbj0430591",
    "003032": "gfbj0839976",
    "001270": "9900052541",
    "002762": "9900023705",
    "002211": "9900004082",
    "002529": "9900006138",
    "002058": "9900000201",
    "002076": "9900001102",
    "000595": "gssz0000595",
    "000861": "gssz0000861",
    "002505": "9900015880",
    "002509": "9900015939",
    "002013": "gssz0002013",
    "000420": "gssz0000420",
    "002433": "9900012931",
    "002118": "9900002187",
    "002411": "9900012607",
    "002564": "9900018669",
}
URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
INDEX = REF / "disclosure_index.csv"


def match(r):
    # 日期只用来限定查询，结果必须重新核证券、公告编号、原文路径和时间。
    term = "年度报告" if r.role in ("annual", "previous") else "风险警示"
    if r.case_id in ["C11", "C12", "C13", "C14", "C15"] and r.role == "notice":
        term = "终止上市"
    for attempt in range(3):
        try:
            data = dict(
                column="szse",
                plate="",
                stock=r.symbol + "," + ORG[r.symbol],
                tabName="fulltext",
                pageSize=30,
                pageNum=1,
                searchkey=term if attempt == 0 else "",
                seDate=r.index_day + "~" + r.index_day,
                isHLtitle="true",
            )
            req = Request(
                URL,
                data=urlencode(data).encode(),
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Referer": "https://www.cninfo.com.cn/",
                },
            )
            sleep(0.28)
            with urlopen(req, timeout=18) as resp:
                rows = json.load(resp)["announcements"] or []
            for a in rows:
                if a["announcementId"] == r.doc_id:
                    day = datetime.fromtimestamp(
                        a["announcementTime"] / 1000,
                        timezone(timedelta(hours=8)),
                    )
                    require(
                        r.symbol == a["secCode"]
                        and r.source.endswith(a["adjunctUrl"]),
                        "证券或来源不符",
                    )
                    return dict(
                        symbol=r.symbol,
                        doc_id=r.doc_id,
                        date=day.date().isoformat(),
                        title=re.sub("<[^>]+>", "", a["announcementTitle"]),
                        indexed_ms=a["announcementTime"],
                        checked=datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    )
        except Exception:
            if attempt == 2:
                raise
            sleep(attempt + 1)
    raise ValueError(r.source)


def check_index():
    d = sources()
    if not INDEX.exists():
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(match, d.itertuples()))
        pd.DataFrame(rows).to_csv(
            INDEX, index=False, mode="x", encoding="utf-8-sig"
        )
    idx = pd.read_csv(INDEX, dtype=str)
    require(len(idx) == len(d) and idx.doc_id.is_unique, "未完整匹配披露索引")
    out = d.merge(
        idx, on=["doc_id", "symbol"], how="left", validate="one_to_one"
    )
    dates = pd.to_datetime(out.indexed_ms.astype("int64"), unit="ms", utc=True)
    days = dates.dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
    require(
        (days.eq(out.date) & out.date.eq(out.index_day)).all(), "披露日有冲突"
    )
    print("巨潮披露日期与公告编号核验", len(idx))
    return out


if __name__ == "__main__":
    check_index()
