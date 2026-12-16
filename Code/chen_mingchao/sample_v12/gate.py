"""【AI 辅助生成】陈铭超，v1.2 的年报时点、版本证据与分窗准入。"""

from pathlib import Path
import sys
import io
import datetime
import json
import hashlib
import platform

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "phase1"))
from common import prior, check, unique, mid, gitbytes, KEY, ID, digest

RULES = "2884211cb536efaeef631a6ad8e5d3cacb915d2b"
TEAM = "729287f644c7282947d9bba0df02ef253a70280f"
ROOT = BASE / "local/sample_v12"


class Run:
    def __init__(self):
        prior()
        now = datetime.datetime.now().astimezone()
        self.path = ROOT / now.strftime("%Y%m%d_%H%M%S_%f")
        self.path.mkdir(parents=True, exist_ok=False)
        print(self.path.name, flush=True)
        self.info = dict(
            start=now.isoformat(),
            rules=RULES,
            team=TEAM,
            python=platform.python_version(),
            pandas=pd.__version__,
            scripts={p.name: digest(p.read_bytes()) for p in HERE.glob("*.py")},
            inputs={"v1.2": digest(gitbytes(RULES, "docs/研究口径约定_v1.2.md"))},
            files={},
        )

    def load(self, key):
        path = BASE / "data/processed" / (key + ".parquet")
        self.info["inputs"][key] = digest(path.read_bytes())
        return mid(key)

    def csv(self, name, content):
        self.info["inputs"][name] = digest(content)
        return pd.read_csv(
            io.BytesIO(content),
            dtype={"symbol": str, "listed_co_id": str, "doc_id": str},
        )

    def save(self, name, df, detail=False):
        check(df.columns.is_unique, name)
        file = self.path / (name + (".parquet" if detail else ".csv"))
        if detail:
            x = df.reset_index(drop=True)
            x.to_parquet(file, index=False)
            pd.testing.assert_frame_equal(
                x, pd.read_parquet(file), check_exact=True, check_dtype=False
            )
        else:
            df.to_csv(file, index=False, encoding="utf-8-sig", lineterminator="\n")
            back = pd.read_csv(file, dtype=str, keep_default_na=False)
            check(df.shape == back.shape, name)
            if "symbol" in df:
                check(
                    back.symbol.tolist() == df.symbol.fillna("").tolist(), name + "代码"
                )
        self.info["files"][file.name] = dict(
            rows=len(df), sha256=digest(file.read_bytes())
        )

    def finish(self):
        self.info["end"] = datetime.datetime.now().astimezone().isoformat()
        (self.path / "manifest.json").write_text(
            json.dumps(self.info, ensure_ascii=False, indent=2), encoding="utf8"
        )


def approve(date_ok, scope_ok, at_risk, outcome_known):
    """逐窗调用。已知失败为否，其余有待核证据时保持未知。禁止以是否抽查作输入。"""
    for s in (date_ok, scope_ok, at_risk, outcome_known):
        check(
            s.index.equals(date_ok.index) and pd.api.types.is_bool_dtype(s),
            "准入标记类型或索引",
        )
    return (
        date_ok.astype("boolean")
        & scope_ok.astype("boolean")
        & at_risk.astype("boolean")
        & outcome_known.astype("boolean")
    )


def add_approvals(df):
    # 接入正式事件版本后须按窗口提供以下布尔列。旧试做的恒否字段不继承。
    for w in ["w1", "w2", "w2_cond"]:
        for k in ["at_risk", "outcome_known"]:
            if w + "_" + k not in df:
                df[w + "_" + k] = pd.Series(pd.NA, index=df.index, dtype="boolean")
        for timing in ["day_end", "strict"]:
            df["approved_for_model_" + w + "_" + timing] = approve(
                df[timing + "_eligible"],
                df.scope_ok,
                df[w + "_at_risk"],
                df[w + "_outcome_known"],
            )
    return df


def annual(run):
    d = run.load("financial")
    unique(d, KEY)
    check(d.symbol.str.fullmatch(r"[0-9]{6}").all(), "代码格式")
    check(
        (d.report_date == pd.to_datetime(d.year.astype(str) + "-12-31")).all(), "年末"
    )
    check(
        (d.score_date == pd.to_datetime((d.year + 1).astype(str) + "-04-30")).all(),
        "评分日",
    )
    ann = run.load("clean_dates")
    unique(ann, KEY)
    check(ann.published_on.notna().all(), "空公布日")
    test = d[KEY + ["published_on", "dates_row"]].merge(
        ann, on=KEY, how="outer", validate="1:1", indicator=True
    )
    for col in ["published_on", "dates_row"]:
        pd.testing.assert_series_equal(
            test[col + "_x"],
            test[col + "_y"].where(test._merge != "right_only"),
            check_dtype=False,
            check_names=False,
        )
    run.save("dates_anti", test[test._merge != "both"], True)
    path = BASE / "local/phase1/tables/02_doc_evidence.csv"
    docs = run.csv(path.name, path.read_bytes())
    unique(docs, KEY)
    diffs = run.csv(
        "02_amount_trail.csv",
        (BASE / "local/phase1/audit/02_amount_trail.csv").read_bytes(),
    )
    unique(diffs, ["doc_id", "variable"])
    check(
        set(docs.doc_id) == set(diffs.doc_id)
        and diffs.groupby("doc_id").size().eq(8).all(),
        "原报证据",
    )
    z = diffs.result.eq("差异待核").groupby(diffs.doc_id).sum()
    check(docs.doc_id.map(z).eq(docs.differences).all(), "原报差异计数")
    docs["symbol"] = docs.symbol.astype(d.symbol.dtype)
    docs["year"] = docs.year.astype(d.year.dtype)
    use = docs[
        KEY + ["doc_id", "indexed_on", "catalog_first", "consolidated", "differences"]
    ]
    a = d.merge(use, on=KEY, how="left", validate="1:1")
    pd.testing.assert_frame_equal(
        d.reset_index(drop=True), a[d.columns], check_exact=True
    )
    check(a.doc_id.count() == len(docs), "未接入的原件")
    a["first_edition_checked"] = a.doc_id.notna()
    a["first_consolidated"] = (
        a.catalog_first.eq(True)
        & a.consolidated.eq(True)
        & pd.to_datetime(a.indexed_on).eq(a.published_on)
    )
    a["amount_consistent"] = (
        a.differences.eq(0).astype("boolean").where(a.first_consolidated)
    )
    a["known_no_consolidation"] = a.consolidated.eq(False)
    a["three_tables"] = a.cf_matched & a.inc_matched
    a["score_year"] = a.year + 1
    for name, flag in [
        ("day_end", a.published_on.le(a.score_date)),
        ("strict", a.published_on.lt(a.score_date)),
    ]:
        check(flag.eq(a[name + "_time"].fillna(False)).all(), name)
        a[name + "_eligible"] = flag & a.three_tables
    check((~a.strict_eligible | a.day_end_eligible).all(), "日期包含关系")
    trace = (
        a.groupby(
            [
                "timing",
                "three_tables",
                "first_edition_checked",
                "first_consolidated",
                "amount_consistent",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="rows")
    )
    check(trace.rows.sum() == len(a), "未计全")
    run.save("version_counts", trace)
    run.save("annual_gate", a, True)
    print(
        "年报",
        len(a),
        a.day_end_eligible.sum(),
        a.strict_eligible.sum(),
        "抽查",
        a.first_edition_checked.sum(),
    )
    return a


def test_gate():
    import itertools

    rows = list(itertools.product([True, False, None], repeat=4))
    cols = pd.DataFrame(rows, dtype="boolean")
    ans = approve(*(cols[i] for i in range(4)))
    for row, value in zip(rows, ans):
        if False in row:
            check(not value, "失败放行")
        elif None in row:
            check(pd.isna(value), "未知误判")
        else:
            check(value, "合格未放行")
    print("逐窗准入 81 种组合通过")


if __name__ == "__main__":
    test_gate()
    run = Run()
    annual(run)
    run.finish()
