"""【AI 辅助生成｜Codex · GPT-6】只核数据。固定输入与上游原始 Excel 按键及金额复核。"""

from pathlib import Path
import argparse
import io
import sys
import json
import re
from hashlib import sha256
from zipfile import ZipFile
from lxml import etree
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from common import BASE, KEY, check, unique, mid, get, prior, text_csv, digest

RAW = BASE / "data/raw"
OUTPUT = BASE / "local/completeness"
TASKS = {
    "bs": (
        "资产负债表",
        "170910797",
        "FS_Combas.xlsx",
        [
            "total_assets",
            "total_liabilities",
            "total_current_assets",
            "total_current_liabilities",
        ],
    ),
    "inc": (
        "利润表",
        "170426554",
        "FS_Comins.xlsx",
        ["revenue", "operating_profit", "net_profit"],
    ),
    "cf": ("现金流量表(直接法)", "170340357", "FS_Comscfd.xlsx", ["cfo_net"]),
}
FIELDS = [x for _, _, _, names in TASKS.values() for x in names]
K = ["stkcd", "accper"]
# 仅针对本批 CSMAR xlsx 的行、单元格及内嵌字符串，任何不符均停止检查。
ROW = re.compile(rb'<row r="(\d+)"[^>]*>')
DATE = re.compile(
    rb'<c r="C\d+" t="inlineStr"><is><t>(\d{4}-\d{2}-\d{2})</t></is></c><c r="D\d+" t="inlineStr"><is><t>([^<]+)</t></is></c>'
)


def iter_rows(src):
    tail = b""
    for block in iter(lambda: src.read(1024 * 1024), b""):
        parts = (tail + block).split(b"</row>")
        tail = parts.pop()
        for row in parts:
            yield row
    check(b"<row " not in tail and b"</worksheet>" in tail, "工作表未读完")


def cells(row, seq):
    root = etree.fromstring(
        row + b"</row>", parser=etree.XMLParser(resolve_entities=False, no_network=True)
    )
    result = {}
    for c in root:
        addr = c.get("r")
        check(c.get("t") in ("inlineStr", "n", None) and c.find("f") is None, "异常单元格")
        col = addr.rstrip("0123456789")
        check(addr == col + str(seq) and col not in result, "单元格行列冲突")
        result[col] = "".join(c.itertext())
    return result


def source_table(folder, tag):
    title, batch, filename, fields = TASKS[tag]
    pkg = folder / (title + batch + "(仅供中山大学使用).zip")
    schema = text_csv(RAW / "schema.csv")
    schema = schema[schema["表"].eq(title)]
    check(schema["入库列名"].is_unique, "字典重名")
    actual = pd.read_parquet(RAW / (tag + ".parquet"))
    unique(actual, K)
    check(actual.columns.tolist() == schema["入库列名"].tolist(), "字段清单变动")
    num = actual.columns[6:].tolist()
    with ZipFile(pkg) as outer:
        check(outer.namelist().count(filename) == 1, "工作簿名")
        body = outer.read(filename)
    source_hash = digest(body)
    records = []
    positions = []
    print("核对", tag, batch, source_hash, flush=True)
    with ZipFile(io.BytesIO(body)) as wb:
        path = "xl/worksheets/sheet1.xml"
        check(
            [n for n in wb.namelist() if n.startswith("xl/worksheets/") and n.endswith(".xml")]
            == [path],
            "分表变化",
        )
        with wb.open(path) as src:
            for i, block in enumerate(iter_rows(src), 1):
                match = ROW.search(block, 0, 3000 if i == 1 else 64)
                check(match is not None and int(match.group(1)) == i, "原始行缺口")
                if i == 1:
                    expected = int(re.search(rb'dimension ref="A1:A(\d+)"', block).group(1))
                    en = cells(block[match.start() :], i)
                    check(
                        [en[k] for k in "ABCD"] == ["Stkcd", "ShortName", "Accper", "Typrep"],
                        "键列变动",
                    )
                    continue
                if i == 2:
                    cn = cells(block[match.start() :], i)
                    continue
                if i == 3:
                    unit = cells(block[match.start() :], i)
                    alias = {}
                    for k, ident, name in schema[
                        ["入库列名", "CSMAR代码", "中文名"]
                    ].itertuples(index=False, name=None):
                        cols = [c for c in cn if cn[c] == name]
                        check(len(cols) == 1, "来源列无法唯一确定 " + name)
                        c = cols[0]
                        if k in num:
                            check(unit[c] == "元" and en[c] == ident, "字段码或单位不符 " + k)
                        alias[k] = c
                    continue
                found = DATE.search(block, 0, 1024)
                check(found is not None, f"{tag} 日期类型需要核查 {i}")
                day, kind = found.groups()
                if (
                    kind != b"A"
                    or not day.endswith(b"-12-31")
                    or not 2012 <= int(day[:4]) <= 2025
                ):
                    continue
                row = cells(block[match.start() :], i)
                check(row["D"] == "A" and row["C"].encode() == day, "初筛键")
                values = [row[alias[k]] for k in num]
                # 保留源空单元格。非空值无法解释成数值时直接报错，不用强制转换制造空值。
                records.append(
                    [row["A"], row["C"]] + [float(s) if s != "" else np.nan for s in values]
                )
                positions.append(i)
            check(expected == i, "源行数与维度不符")
    d = pd.DataFrame(records, columns=K + num)
    unique(d, K)
    check(np.isfinite(d[num].to_numpy()[d[num].notna().to_numpy()]).all(), "原始非有限值")
    # 对称键差集与次序分别复核。键包括六位代码及年末日期。
    pk = pd.MultiIndex.from_frame(d[K])
    ik = pd.MultiIndex.from_frame(actual[K])
    check(len(pk.difference(ik)) == len(ik.difference(pk)) == 0, "原表与精简表键差集非空")
    check(
        d[K].astype(str).equals(actual[K].astype(str)) and actual.typrep.eq("A").all(),
        "次序或合并范围变动",
    )
    src = d[num].to_numpy(float)
    dst = actual[num].to_numpy(float)
    check(np.array_equal(np.isnan(src), np.isnan(dst)), "源空值位置有变化")
    changed = (src != dst) & ~np.isnan(src)
    check(not changed.any(), f"{tag} 非空金额存在不同 {int(changed.sum())} 项")
    result = dict(
        table=tag,
        batch=batch,
        xlsx_sha256=source_hash,
        source_rows=expected - 3,
        annual_rows=len(d),
        amount_fields=len(num),
        cells=src.size,
        missing=int(np.isnan(src).sum()),
        key_differences=0,
        value_differences=0,
    )
    print(result, flush=True)
    link = d[K].copy()
    link["xlsx_row"] = positions
    link.rename(columns={"stkcd": "symbol"}, inplace=True)
    link["year"] = link.pop("accper").str[:4].astype(int)
    return result, link


def verify_inputs():
    prior()
    inputs = text_csv(BASE / "references/inputs.csv")
    unique(inputs, ["name"])
    required = set(TASKS) | {
        "roster",
        "market",
        "firms",
        "dates",
        "events",
        "history",
        "schema",
    }
    check(set(inputs.name) == required, "输入表名")
    for r in inputs.itertuples():
        f = RAW / (r.name + Path(r.source).suffix)
        check(
            f.stat().st_size == int(r.bytes) and digest(f.read_bytes()) == r.sha256,
            r.name + " 本地源表不符",
        )
    p = mid("review_panel")
    unique(p, ["company_id", "score_date"])
    unique(p, ["symbol", "score_date"])
    unique(p, KEY)
    check(
        p.score_date.dt.year.eq(p.year + 1).all()
        and p.score_date.dt.strftime("%m-%d").eq("04-30").all(),
        "评分截面",
    )
    check(
        len(p) == 28001 and p.year.nunique() == 11 and p.year.between(2014, 2024).all(),
        "底表期间",
    )
    keys = [
        "company_id",
        "industry",
        "listing_state",
        "listed_on",
        "published_on",
        "report_date",
        "score_date",
    ]
    check(
        not p[keys].isna().any().any() and not p[keys].astype(str).eq("").any().any(),
        "入表关键字段空",
    )
    full = {}
    for tag, (_, _, _, fields) in TASKS.items():
        raw = pd.read_parquet(RAW / (tag + ".parquet"))
        unique(raw, K)
        check(raw.typrep.eq("A").all() and raw.accper.str.endswith("-12-31").all(), "报表类型")
        d = raw[["stkcd"] + fields].rename(columns={"stkcd": "symbol"}).copy()
        d["year"] = raw.accper.str[:4].astype("int32")
        check(set(d.year) == set(range(2012, 2026)), "财务表年度缺口")
        d[tag + "_row"] = np.arange(1, len(d) + 1)
        unique(d, KEY)
        records = mid("clean_" + tag)
        for name in KEY + fields + [tag + "_row"]:
            pd.testing.assert_series_equal(d[name], records[name], check_exact=True)
        view = d.set_index(KEY).reindex(pd.MultiIndex.from_frame(p[KEY]))
        check(view[tag + "_row"].notna().all(), "左表有未匹配")
        np.testing.assert_array_equal(view[tag + "_row"].to_numpy(), p[tag + "_row"].to_numpy())
        np.testing.assert_array_equal(view[fields].to_numpy(), p[fields].to_numpy())
        full[tag] = d
    # 并集保留另两表独有记录，避免以资产表作起点时漏记。
    keys_union = pd.concat([x[KEY] for x in full.values()]).drop_duplicates()
    unique(keys_union, KEY)
    for tag, d in full.items():
        keys_union = keys_union.merge(
            d[KEY + [tag + "_row"]], on=KEY, how="left", validate="1:1"
        )
        keys_union[tag] = keys_union[tag + "_row"].notna()
    keys_union["all_three"] = keys_union[list(TASKS)].all(axis=1)
    check(len(keys_union) == 57833 and keys_union.all_three.sum() == 57830, "主库三表交集")
    mismatch = keys_union[~keys_union.all_three]
    dates = mid("clean_dates")
    unique(dates, KEY)
    ref = dates.set_index(KEY).published_on.reindex(pd.MultiIndex.from_frame(p[KEY]))
    check(np.array_equal(ref.values, p.published_on.values), "实际公布日不同")
    joint = get("05_joint")
    unique(joint, KEY)
    merged = p.merge(
        joint[
            KEY
            + [
                "score_date",
                "company_id",
                "eligible_pdf",
                "pdf_known",
                "ready9",
                "approved_for_model",
                "y1",
                "y2_plan",
                "y2_team",
            ]
        ],
        on=KEY + ["score_date", "company_id"],
        how="outer",
        validate="1:1",
        indicator=True,
        suffixes=("", "_final"),
    )
    check(merged._merge.eq("both").all() and len(merged) == len(p), "联表缺口")
    check(
        merged[["y1_final", "y2_plan", "y2_team"]].isna().all().all()
        and not merged.approved_for_model_final.any(),
        "有未核实标签",
    )
    merged["missing_cells"] = merged[FIELDS].isna().sum(axis=1)
    merged["all_eight"] = merged.missing_cells.eq(0)
    merged["strict_eight"] = merged.strict_time & merged.all_eight
    merged["market_unmatched"] = ~merged.market_matched
    merged["same_day"] = merged.published_on.eq(merged.score_date)
    merged["late"] = merged.published_on.gt(merged.score_date)
    merged["rows"] = 1
    for k in FIELDS:
        merged["null_" + k] = merged[k].isna()
    cols = (
        ["rows", "all_eight", "missing_cells"]
        + ["null_" + k for k in FIELDS]
        + [
            "strict_time",
            "same_day",
            "late",
            "strict_eight",
            "market_unmatched",
            "pdf_known",
            "eligible_pdf",
            "ready9",
            "w1_time_covered",
            "w2_time_covered",
            "approved_for_model_final",
        ]
    )
    annual = merged.groupby("year")[cols].sum().reset_index()
    check((annual.strict_time + annual.same_day + annual.late).eq(annual.rows).all(), "时点数")
    check(annual.all_eight.sum() == 27998 and annual.missing_cells.sum() == 5, "金额缺口有变化")
    counts = keys_union.groupby("year")[list(TASKS) + ["all_three"]].sum().reset_index()
    return (
        annual,
        counts,
        mismatch,
        merged.loc[
            ~merged.all_eight,
            KEY + ["bs_row", "inc_row", "cf_row"] + ["null_" + k for k in FIELDS],
        ],
    )


def write_csv(folder, name, table):
    filename = folder / (name + ".csv")
    raw = table.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
    with filename.open("xb") as f:
        f.write(raw)
    check(filename.read_bytes() == raw and text_csv(filename).shape == table.shape, "读回不同")


def run(source=None):
    from datetime import datetime

    start = datetime.now().astimezone()
    dest = OUTPUT / start.strftime("%Y%m%d%H%M%S%f")
    dest.mkdir(exist_ok=False, parents=True)
    print("本地核查批次", dest.name, flush=True)
    annual, counts, mismatch, exceptions = verify_inputs()
    write_csv(dest, "by_year", annual)
    write_csv(dest, "all_keys", counts)
    write_csv(dest, "private_unmatched", mismatch)
    raw = []
    if source is not None:
        for tag in TASKS:
            meta, idx = source_table(source, tag)
            raw.append(meta)
            exceptions = exceptions.merge(
                idx.rename(columns={"xlsx_row": tag + "_xlsx_row"}),
                on=KEY,
                how="left",
                validate="1:1",
            )
            check(exceptions[tag + "_xlsx_row"].notna().all(), "缺原件行")
        write_csv(dest, "source_check", pd.DataFrame(raw))
    write_csv(dest, "private_missing", exceptions)
    info = {
        "started": start.isoformat(),
        "finished": datetime.now().astimezone().isoformat(),
        "checked_raw_xlsx": bool(raw),
        "script": digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        "files": {p.name: digest(p.read_bytes()) for p in sorted(dest.glob("*.csv"))},
    }
    target = dest / "run.json"
    target.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    check(json.loads(target.read_text("utf8")) == info, "批次读回")
    print("通过", annual.drop(columns="year").sum().to_dict(), flush=True)
    print("原包已检查" if raw else "本次仅核固定输入与底表，未检查原包")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="三份经许可的原始压缩包所在目录")
    run(parser.parse_args().source)
