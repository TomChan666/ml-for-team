"""【AI 辅助生成｜Codex · GPT-6｜待本人复核】获取巨潮公开原件。"""

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from time import sleep
from urllib.request import Request, urlopen

import fitz
import pandas as pd

from base import REF, ROOT, require, digest, report

PDF = ROOT / "evidence/pdf"
PINS = REF / "public_hashes.csv"


def sources():
    d = pd.read_csv(REF / "public_sources.csv", dtype=str)
    require(not d.isna().any().any(), "公开来源缺项")
    require(d.symbol.str.fullmatch(r"\d{6}").all(), "代码不是六位文本")
    require(
        d.source.is_unique and not d.duplicated(["case_id", "role"]).any(),
        "重复",
    )
    require(
        d.source.str.fullmatch(
            r"https://static\.cninfo\.com\.cn/finalpage/"
            r"\d{4}-\d\d-\d\d/\d+\.(PDF|pdf)"
        ).all(),
        "须为巨潮公开原件",
    )
    d["doc_id"] = d.source.str.split("/").str[-1].str[:-4]
    require(d.doc_id.is_unique, "文件编号冲突")
    d["index_day"] = d.source.str.split("/").str[-2]
    pd.to_datetime(d.index_day, format="%Y-%m-%d", errors="raise")
    return d


def file_path(row):
    return PDF / (row.doc_id + ".pdf")


def retrieve(row):
    path = file_path(row)
    if not path.exists():
        for attempt in range(3):
            try:
                req = Request(
                    row.source, headers={"User-Agent": "Mozilla/5.0"}
                )
                with urlopen(req, timeout=45) as response:
                    data = response.read()
                require(data.startswith(b"%PDF-"), "非 PDF")
                if row.sha256:
                    require(
                        sha256(data).hexdigest() == row.sha256,
                        "远端文件已变化",
                    )
                with path.open("xb") as f:
                    f.write(data)
                break
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(row.source) from exc
                sleep(2**attempt)
    value = digest(path)
    require(not row.sha256 or row.sha256 == value, row.doc_id + " 校验失败")
    return value


def text_pages(r, n=None):
    with fitz.open(file_path(r)) as f:
        return [
            re.sub(r"\s+", "", f[i].get_text())
            for i in range(min(len(f), n) if n else len(f))
        ]


def fetch():
    PDF.mkdir(exist_ok=True, parents=True)
    data = sources()
    if PINS.exists():
        old = pd.read_csv(PINS, dtype=str)
        require(set(old.doc_id) == set(data.doc_id), "公开来源编号变化")
        data = data.merge(
            old, on=["doc_id", "source"], how="left", validate="1:1"
        )
        require(data.sha256.notna().all(), "公开来源链接变化")
    else:
        data["sha256"] = ""
    with ThreadPoolExecutor(max_workers=3) as pool:
        data["sha256"] = list(pool.map(retrieve, data.itertuples()))
    if not PINS.exists():
        data["accessed"] = [
            datetime.fromtimestamp(file_path(r).stat().st_mtime)
            .astimezone()
            .isoformat(timespec="seconds")
            for r in data.itertuples()
        ]
        data[["doc_id", "source", "sha256", "accessed"]].to_csv(
            PINS, index=False, mode="x"
        )
    evidence = []
    for r in data.itertuples():
        with fitz.open(file_path(r)) as f:
            pages = len(f)
        head = "".join(text_pages(r, 16))
        is_report = r.role in ("annual", "previous")
        year = int(r.year) - int(r.role == "previous")
        evidence.append(
            dict(
                **r._asdict(),
                pages=pages,
                code_found=r.symbol in head,
                cover=head[:70],
                subject_ok=(
                    (str(year) + "年" in head and "年度报告" in head)
                    if is_report
                    else any(
                        x in head for x in ["风险警示", "终止上市", "摘牌"]
                    )
                )
            )
        )
    df = pd.DataFrame(evidence).drop(columns="Index")
    require((df.code_found & df.subject_ok).all(), "代码或主题待核")
    report(df, "public_documents")
    print(
        df.groupby("role")[["code_found", "subject_ok"]].agg(["sum", "size"])
    )
    print(
        df.loc[~(df.code_found & df.subject_ok), ["doc_id", "cover"]].head(10)
    )


if __name__ == "__main__":
    fetch()
