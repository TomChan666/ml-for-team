"""【AI 辅助生成｜Codex · GPT-6】个人目录复建联调材料，仅供获授权的组内成员核对。"""

import argparse
import csv
import os
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
# 批次固定在不纳入版本控制的个人结果目录。拒绝覆盖已保存的核查结果。
BATCH = os.environ.get("ST_HANDOFF_BATCH", "20261213")
if not re.fullmatch(r"[0-9]{8}(?:_[0-9]{1,10})?", BATCH):
    raise ValueError("ST_HANDOFF_BATCH 应为八位日期，可追加下划线和数字序号")
WORK = ROOT / "local" / ("复建_" + BATCH)
REPO = ROOT.parents[1]
TEAM = WORK / "组内联调"
EV = TEAM / "01_公告核查"
FIN = TEAM / "02_日期与特征"
DIFF = TEAM / "03_模型对账"
OUT = ROOT / "outputs"
MID = ROOT / "data/processed"
X = "eea5cac61f95d5aece548b09aef0cd18527fea4c"
L = "cfac967704780ff35afb3457a6d5a8bfeb0fa256"
A = "eca5637f57224820ba124bce59cc3942402ab048"
KEY = ["listed_co_id", "year"]
META = {}
SRC = {}
TICK = [
    "case_id",
    "symbol",
    "listed_co_id",
    "year",
    "dt",
    "published_on",
    "timing",
]
ALIAS = dict(
    roa="roa",
    op_margin="opm",
    leverage="lev",
    working_capital="wc_ta",
    turnover="aturn",
    growth="rev_growth",
    log_assets="size",
    cfo_assets="ocf_ta",
    cfo_debt="ocf_td",
)
CHANGES = ["d_roa", "d_lev", "d_ocf_ta"]


def ok(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def gitfile(ref, name):
    raw = subprocess.check_output(["git", "show", f"{ref}:{name}"], cwd=REPO)
    SRC[ref[:7] + "/" + name] = sha(raw)
    return raw


def gitcsv(ref, name):
    return pd.read_csv(
        io.BytesIO(gitfile(ref, name)),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )


def unique(x, keys):
    ok(not x[keys].isna().any().any(), f"空键 {keys}")
    ok(not x.duplicated(keys).any(), f"重复键 {keys}")


def export(df, path):
    df = df.reset_index(drop=True)
    df.to_csv(path, encoding="utf-8-sig", index=False, lineterminator="\n")
    read = pd.read_csv(
        path, dtype="string", keep_default_na=False, encoding="utf-8-sig"
    )
    want = df.astype("string").fillna("")
    pd.testing.assert_frame_equal(read, want, check_dtype=False)
    META[path.name] = [len(df), len(df.columns)]


def sources(exports):
    for sub in (EV, FIN, DIFF):
        sub.mkdir(exist_ok=True, parents=True)
    baseline = json.loads((OUT / "last_run.json").read_text(encoding="utf8"))
    for name, sig in baseline["hashes"].items():
        ok(sig == sha((ROOT / name).read_bytes()), name + " 自上次复跑已变化")
    manifest = pd.read_csv(ROOT / "references/inputs.csv", dtype=str)
    for key, part, num, excel in [
        ("events", EV, "102410418", "STK_ITEMCHANGE"),
        ("dates", FIN, "194849499", "IAR_Rept"),
    ]:
        f = next(exports.glob("*" + num + "*.zip"))
        item = manifest[manifest.name == key].iloc[0]
        with ZipFile(f) as z:
            payload = z.read(excel + ".xlsx")
            ok(
                sha(payload)
                == item.sha256
                == sha(gitfile(item.revision, item.source)),
                "导出包与已核输入不一致",
            )
            name = excel + "[DES][xlsx].txt"
            raw = z.read(name)
            (part / name).write_bytes(raw)
            SRC[num + "/" + name] = sha(raw)
    book = next(OUT.glob("陈铭超_第一周试做与核查.xlsx"))
    shutil.copyfile(book, EV / book.name)
    shutil.copyfile(OUT / "trial_20.csv", FIN / "trial_20.csv")
    return baseline


def dates():
    # 保留报告当年的名录信息。最新名录映射仅供后面还原旧程序的取行顺序。
    a = pd.read_parquet(MID / "financial.parquet").sort_values("bs_row")
    bs = pd.read_parquet(ROOT / "data/raw/bs.parquet")
    ok(a.bs_row.tolist() == list(range(1, len(a) + 1)), "资产表顺序")
    ok(a.symbol.tolist() == bs.stkcd.tolist(), "代码顺序")
    ok(
        a.report_date.dt.strftime("%Y-%m-%d").tolist() == bs.accper.tolist(),
        "日期顺序",
    )
    b = a[a.inc_matched & a.cf_matched].copy()
    unique(b, ["symbol", "report_date"])
    unique(b, ["symbol", "year"])
    src = pd.read_parquet(MID / "input_dates.parquet")
    s = src.loc[
        pd.to_numeric(src.Reptyp) == 4,
        ["Stkcd", "Accper", "Annodt", "source_row"],
    ].copy()
    s.columns = ["symbol", "report_date", "annodt", "source_row"]
    for k in ("report_date", "annodt"):
        s[k] = pd.to_datetime(s[k], format="%Y-%m-%d")
    unique(s, ["symbol", "report_date"])
    k = ["symbol", "report_date"]
    side = b.merge(s, on=k, how="outer", validate="1:1", indicator=True)
    stats = side._merge.value_counts().to_dict()
    META["基准表外连接"] = {k: int(v) for k, v in stats.items()}
    ok(
        stats == {"both": 56213, "left_only": 1617, "right_only": 8236},
        "覆盖有变",
    )
    side.loc[side._merge.ne("both"), k + ["_merge"]].to_csv(
        WORK / "年报日期双侧未匹配.csv", index=False, encoding="utf-8-sig"
    )
    both = side[side._merge == "both"]
    ok(
        both.published_on.eq(both.annodt).all()
        and both.dates_row.eq(both.source_row).all(),
        "年报日期与来源不符",
    )
    dt = pd.to_datetime((b.year + 1).astype(str) + "-04-30")
    ok(dt.eq(b.score_date).all(), "截面不符")
    expected = pd.Series("未匹配", index=b.index)
    for flag, val in [
        (b.published_on.lt(dt), "早于"),
        (b.published_on.eq(dt), "当日"),
        (b.published_on.gt(dt), "晚于"),
    ]:
        expected.loc[flag] = val
    ok(
        b.timing.eq(expected).all()
        and b.strict_time.isna().eq(expected == "未匹配").all()
        and b.strict_time.fillna(False).eq(expected == "早于").all(),
        "日期核查失败",
    )
    b["dates_row"] = b.dates_row.astype("Int64")
    pub = b[
        [
            "symbol",
            "year",
            "report_date",
            "score_date",
            "published_on",
            "timing",
            "strict_time",
            "dates_row",
        ]
    ].rename(columns={"report_date": "end_date", "score_date": "dt"})
    export(pub, FIN / "annual_dates.csv")
    META["年报公布状态"] = {
        k: int(v) for k, v in expected.value_counts().items()
    }
    return a, pub


def event_table():
    x = gitcsv(X, "data/processed/st_first_events.csv")
    raw = pd.read_parquet(MID / "input_events.parquet")
    e = raw[raw.ChangedItem.eq("证券简称")].copy()

    def side(s, modern):
        s = s.fillna("").str.upper()
        if modern:
            return s.str.replace(r"\s+", "", regex=True).str.match(r"^S?\*?ST")
        return s.str.startswith(("ST", "*ST"))

    pairs = []
    for modern in [False, True]:
        enters = ~side(e.ValueBefore, modern) & side(e.ValueAfter, modern)
        a = e[enters].sort_values(["DeclareDate", "ChangeDate", "Symbol"])
        ok(len(a) == (854 if modern else 851), "事件次数")
        first = a.drop_duplicates("InstitutionID")
        pairs.append(first.set_index("InstitutionID").DeclareDate)
    unique(x, ["listed_co_id"])
    ok(len(x) == len(pairs[1]) == 728 and len(pairs[0]) == 726, "主体数量")
    ok(
        x.listed_co_id.map(pairs[1]).eq(x.first_st_date).all(),
        "候选公告日对不上",
    )
    for k, source in [
        ("symbol", "Symbol"),
        ("first_st_change_date", "ChangeDate"),
        ("first_st_reason", "ReasonID"),
    ]:
        val = x.listed_co_id.map(first.set_index("InstitutionID")[source])
        ok(val.fillna("").eq(x[k]).all(), "事件表原值不符 " + k)
    # 原码与研究分组分列，不能拿字段说明替代时点适用规则或公告原文。
    rawdesc = (EV / "STK_ITEMCHANGE[DES][xlsx].txt").read_text(
        encoding="utf-8-sig"
    )
    dic = dict(re.findall(r"(S\d{4})：([^；\n\r]+)", rawdesc))
    codes = x.first_st_reason.str.split(",").explode().str.strip()
    ok(set(codes) <= set(dic), "出现未知码")
    rows = []
    for code, n in codes.value_counts().sort_index().items():
        gr = x.loc[codes[codes == code].index, "reason_class"].value_counts()
        rows.append(
            [
                code,
                dic[code],
                n,
                "、".join(f"{x} {int(y)}" for x, y in gr.items()),
            ]
        )
    export(
        pd.DataFrame(
            rows,
            columns=[
                "reason_id",
                "official_text",
                "candidate_mentions",
                "observed_groups",
            ],
        ),
        EV / "reason_review.csv",
    )
    return x, pairs


def cases(pub, x):
    t = pd.read_parquet(MID / "trial_20.parquet")
    t = t.rename(columns={"company_id": "listed_co_id", "score_date": "dt"})
    unique(t, ["case_id"])
    unique(t, ["listed_co_id", "dt"])
    unique(t, ["symbol", "dt"])
    check = t.merge(
        pub,
        on=["symbol", "year"],
        how="left",
        validate="1:1",
        suffixes=("", "_source"),
        indicator=True,
    )
    ok(len(t) == 20 and check._merge.eq("both").all(), "试做日期未匹配")
    for k in ["published_on", "dt", "timing"]:
        ok(check[k].eq(check[k + "_source"]).all(), k)
    ok(
        not t.approved_for_model.any() and t[["y1", "y2"]].isna().all().all(),
        "训练状态变动",
    )
    view = t[TICK + list(ALIAS)].rename(columns=ALIAS).copy()
    view["size"] = view["size"] - math.log(1000000)
    for k in CHANGES + ["w1_label", "w2_label"]:
        view[k] = pd.NA
    view["approved_for_model"] = False
    ok(
        view[list(ALIAS.values())].notna().all(axis=1).sum() == 10,
        "九项有效数",
    )
    ok(
        view.loc[view.timing.ne("早于"), list(ALIAS.values())]
        .isna()
        .all()
        .all(),
        "未来值",
    )
    export(view, FIN / "trial_features_20.csv")
    evidence = t[TICK + ["reason_code", "position", "evidence"]].merge(
        x[
            [
                "listed_co_id",
                "symbol",
                "first_st_date",
                "first_st_change_date",
                "first_st_reason",
                "reason_class",
            ]
        ],
        on="listed_co_id",
        how="left",
        suffixes=("", "_event"),
        validate="1:1",
        indicator=True,
    )
    evidence = evidence.rename(
        columns={
            "reason_code": "selected_reason_code",
            "first_st_reason": "candidate_reason_code",
            "first_st_date": "candidate_announcement",
            "first_st_change_date": "candidate_effect",
            "reason_class": "candidate_group",
            "_merge": "event_match",
        }
    )
    ok(evidence.event_match.eq("both").sum() == 14, "事件匹配数")
    evidence["event_match"] = evidence.event_match.astype("string")
    export(evidence, EV / "trial_event_audit.csv")
    return view


def compare_predictions(fin, pairs, trial):
    df = gitcsv(L, "Code/机器学习-lpc-预测分数.csv")
    q = df[["window", "split", "listed_co_id", "year", "dt", "label"]].copy()
    q["year"] = q.year.astype(int)
    q["dt"] = pd.to_datetime(q.dt, format="%Y-%m-%d")
    unique(q, ["listed_co_id", "dt", "window"])
    ok(
        len(q) == 61418
        and set(q.window) == {"W1", "W2"}
        and q.dt.eq(pd.to_datetime((q.year + 1).astype(str) + "-04-30")).all(),
        "旧模型键或年份",
    )
    # 只在此处复现旧模型的名录映射、同主体年保留首行，绝不将其升级为正式去重规则。
    roster = pd.read_parquet(MID / "clean_roster.parquet")
    codes = roster[["symbol", "company_id"]].drop_duplicates()
    unique(codes, ["symbol"])
    b = fin.copy()
    b["listed_co_id"] = b.symbol.map(codes.set_index("symbol").company_id)
    b = b.dropna(subset=["listed_co_id"]).copy()
    b["listed_co_id"] = b.listed_co_id.astype("string")
    q["listed_co_id"] = q.listed_co_id.astype("string")
    b["multi_code_year"] = b.duplicated(KEY, keep=False)
    b["roster_year_missing"] = b.company_id.isna()
    ok(
        (b.company_id.isna() | b.company_id.eq(b.listed_co_id)).all(),
        "历史主体冲突",
    )
    first = b.drop_duplicates(KEY, keep="first")
    sides = q.merge(
        first[KEY], how="outer", on=KEY, indicator=True, validate="m:1"
    )
    META["旧预测对年度表连接"] = {
        k: int(v) for k, v in sides._merge.value_counts().items()
    }
    sides.loc[sides._merge.ne("both"), KEY + ["_merge"]].to_csv(
        WORK / "预测双侧未匹配.csv", index=False, encoding="utf-8-sig"
    )
    z = q.merge(
        first[
            KEY
            + [
                "symbol",
                "score_date",
                "published_on",
                "timing",
                "multi_code_year",
                "roster_year_missing",
                "inc_matched",
                "cf_matched",
            ]
        ],
        on=KEY,
        validate="m:1",
        how="left",
        indicator=True,
    )
    ok(
        len(z) == len(q)
        and z._merge.eq("both").all()
        and z.score_date.eq(z.dt).all(),
        "历史模型对照存在未匹配",
    )
    ok(z.cf_matched.all() and z.inc_matched.all(), "三表缺失")
    pd.testing.assert_frame_equal(z[list(q.columns)], q, check_exact=True)
    del z["_merge"]
    z = z.drop(columns=["score_date", "inc_matched", "cf_matched"])
    z = z.merge(
        trial[["listed_co_id", "symbol", "dt", "case_id"]],
        on=["listed_co_id", "symbol", "dt"],
        how="left",
        validate="m:1",
    )
    unique(z, ["listed_co_id", "dt", "window"])
    ok(len(z) == len(q) and z.label.equals(q.label), "试做对照后错位")

    def state(event):
        start = z.dt.where(z.window.eq("W1"), z.dt + pd.DateOffset(years=1))
        end = start + pd.DateOffset(years=1)
        ok(end.max() <= pd.Timestamp("2025-12-30"), "终点超出范围")
        tag = pd.Series("0", index=z.index)
        tag.loc[event.gt(start) & event.le(end)] = "1"
        tag.loc[event.le(start)] = "剔除"
        return tag

    z["old_date"] = pd.to_datetime(z.listed_co_id.map(pairs[0]))
    z["new_candidate"] = pd.to_datetime(z.listed_co_id.map(pairs[1]))
    ok(state(z.old_date).eq(z.label).all(), "旧版复算不符")
    z["new_if_only_event_changes"] = state(z.new_candidate)
    delta = z[z.new_if_only_event_changes.ne(z.label)]
    ok(
        len(delta) == 34
        and delta.new_if_only_event_changes.value_counts().to_dict()
        == {"剔除": 30, "1": 4},
        "事件差异有变",
    )
    ok(
        delta.case_id.isna().all() and delta.split.eq("test").sum() == 8,
        "涉及样本有变",
    )
    export(
        delta[
            [
                "window",
                "split",
                *KEY,
                "symbol",
                "dt",
                "old_date",
                "new_candidate",
                "label",
                "new_if_only_event_changes",
            ]
        ],
        DIFF / "event_delta_34.csv",
    )
    export(
        z.loc[
            z.timing.ne("早于") | z.multi_code_year | z.roster_year_missing,
            [
                "window",
                "split",
                *KEY,
                "symbol",
                "dt",
                "published_on",
                "timing",
                "case_id",
                "multi_code_year",
                "roster_year_missing",
            ],
        ],
        DIFF / "timing_review.csv",
    )
    stats = []
    for (window, split), g in z.groupby(["window", "split"]):
        times = g.timing.value_counts()
        stats.append(
            [
                window,
                split,
                len(g),
                *[
                    int(times.get(i, 0))
                    for i in ["早于", "当日", "晚于", "未匹配"]
                ],
                int(g.multi_code_year.sum()),
                int(g.roster_year_missing.sum()),
                int(g.new_if_only_event_changes.ne(g.label).sum()),
            ]
        )
    export(
        pd.DataFrame(
            stats,
            columns=[
                "window",
                "split",
                "rows",
                "before",
                "same_day",
                "late",
                "unmatched",
                "multi_code_year",
                "roster_year_missing",
                "event_delta",
            ],
        ),
        DIFF / "summary.csv",
    )
    META["晚报公司年"] = len(z[z.timing == "晚于"].drop_duplicates(KEY))
    META["晚报与多代码交集"] = int(
        (z.multi_code_year & z.timing.eq("晚于")).sum()
    )
    META["试做与旧模型"] = [z.case_id.nunique(), int(z.case_id.notna().sum())]
    META["同年多代码的主体年"] = int(b.duplicated(KEY).sum())
    META["来源"] = SRC
    (WORK / "过程清单.json").write_text(
        json.dumps(META, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(META, ensure_ascii=False, indent=1)[:1050])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用授权原始输入复建交接包。")
    parser.add_argument(
        "--exports",
        required=True,
        type=Path,
        help="包含两个原始导出压缩包的目录",
    )
    parser.add_argument(
        "--original-zip",
        required=True,
        type=Path,
        help="外层解压后得到的第一周联调 ZIP 文件",
    )
    args = parser.parse_args()
    # 从审核版本中取静态说明和核查程序。只有原包哈希一致才允许复制。
    ok(
        sha(args.original_zip.read_bytes())
        == "801186fe935dbafa585cf3101dbc553be1415a54895ef1f8cd3a69ce8121e7bd",
        "原包校验失败",
    )
    WORK.mkdir(parents=True, exist_ok=False)
    TEAM.mkdir()
    with ZipFile(args.original_zip) as source:
        for template in ("先读我.md", "check_handoff.py"):
            (TEAM / template).write_bytes(source.read(template))
    sources(args.exports)
    a, dates_frame = dates()
    x, pairs = event_table()
    v = cases(dates_frame, x)
    compare_predictions(a, pairs, v)
