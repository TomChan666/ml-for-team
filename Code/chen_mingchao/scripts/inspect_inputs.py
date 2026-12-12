"""【AI 辅助生成】04-2 P05—07。保留各原行及原字段。"""

import openpyxl
import pandas as pd

from base import SOURCES, check_sources, log_json, raw, report, require, save

KEYS = {
    "events": ["Symbol", "ChangeDate", "ChangedItem"],
    "roster": ["Symbol", "EndDate"],
    "dates": ["Stkcd", "Accper", "Reptyp"],
    "firms": ["Stkcd"],
    "market": ["Stkcd"],
}
KEYS["history"] = KEYS["events"]
for code in ("bs", "inc", "cf"):
    KEYS[code] = ["stkcd", "accper"]
DATES = {
    "DeclareDate",
    "ChangeDate",
    "EndDate",
    "LISTINGDATE",
    "Accper",
    "Annodt",
    "ListedDate",
    "DelistedDate",
    "Listdt",
    "accper",
}


def load_sheet(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    require(len(wb.sheetnames) == 1, str(path))
    sheet = wb.active
    # CSMAR 文件标记的区域可能仅含第一列，按实际单元格读取。
    sheet.reset_dimensions()
    lines = iter(sheet.values)
    header, labels, units = next(lines), next(lines), next(lines)
    frame = pd.DataFrame(lines, columns=header, dtype="string")
    wb.close()
    require(frame.columns.is_unique, path.name)
    return frame, dict(zip(header, labels)), dict(zip(header, units))


def audit(name, frame, labels, units):
    cols = KEYS[name]
    symbol = frame[cols[0]].astype("string")
    bad = ~symbol.str.fullmatch(r"\d{6}", na=False)
    key_null = frame[cols].isna().any(axis=1)
    exact = frame.duplicated(keep=False)
    conflict = frame.drop_duplicates().duplicated(cols, keep=False)
    repeated = frame.duplicated(cols, keep=False)
    issue = repeated | key_null | bad
    fields = []
    invalid = {}
    for key, series in frame.items():
        known = series.dropna()
        invalid_count = 0
        if key in DATES:
            parsed = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
            invalid_date = series.notna() & parsed.isna()
            issue |= invalid_date
            invalid_count = int(invalid_date.sum())
            invalid[key] = invalid_count
        if pd.api.types.is_numeric_dtype(series):
            low, high = known.min(), known.max()
            place = 0
        else:
            known = known.astype("string")
            low, high = known.min(), known.max()
            place = int(known.str.strip().isin(["", "--", "NA", "NaN"]).sum())
        fields.append(
            {
                "source": name,
                "column": key,
                "type": str(series.dtype),
                "label": labels.get(key, key),
                "unit": units.get(key, "见来源说明"),
                "missing": int(series.isna().sum()),
                "placeholders": place,
                "distinct": known.nunique(),
                "invalid_date": invalid_count,
                "min": str(low)[:120],
                "max": str(high)[:120],
            }
        )
    stats = {
        "rows": len(frame),
        "fields": len(frame.columns),
        "key": cols,
        "empty_key": int(key_null.sum()),
        "bad_symbol": int(bad.sum()),
        "invalid": invalid,
        "exact_extra": int(frame.duplicated().sum()),
        "conflict_rows_after_exact": int(conflict.sum()),
        "flagged": int(issue.sum()),
    }
    frame.insert(
        0,
        "source_row",
        frame.index
        + (
            4
            if name
            in {"dates", "events", "history", "market", "firms", "roster"}
            else 1
        ),
    )
    save(frame, "input_" + name)
    save(frame.loc[issue], "issues_" + name)
    save(pd.concat([frame.head(2), frame.tail(2)]), "ends_" + name)
    print(name, stats, flush=True)
    return stats, fields


def run():
    check_sources()
    meta = pd.read_csv(raw("schema"))
    require(len(meta) == 106, "字典列数")
    summary, stats = {}, []
    for n in [
        "bs",
        "inc",
        "cf",
        "events",
        "history",
        "firms",
        "market",
        "roster",
        "dates",
    ]:
        if SOURCES[n][1].endswith(".xlsx"):
            frame, labels, units = load_sheet(raw(n))
        else:
            frame = pd.read_parquet(raw(n))
            title = {"bs": "资产负债表", "inc": "利润表", "cf": "现金流量表"}[
                n
            ]
            subset = meta.loc[meta["表"].str.startswith(title)]
            labels = dict(zip(subset["入库列名"], subset["中文名"]))
            require(set(frame) == set(labels), "字典列不一致 " + n)
            units = {c: "元" for c in frame.columns[6:]}
        summary[n], fields = audit(n, frame, labels, units)
        stats.extend(fields)
    report(pd.DataFrame(stats), "input_fields")
    log_json(summary, "diagnostics")


if __name__ == "__main__":
    run()
