"""【AI 辅助生成｜Codex · GPT-6】1. 年报公布日与模型记录逐行核验。"""

import io
import numpy as np
import pandas as pd
from common import (
    CURRENT,
    ID,
    KEY,
    check,
    unique,
    mid,
    emit,
    save,
    count,
    prior,
    package,
    gitcsv,
    text_csv,
    evidence,
)

OBS = ["window", "split", "company_id", "year", "score_date"]
STATES = ["早于", "当日", "晚于", "未匹配"]


def calendar(box):
    f = mid("financial").sort_values("bs_row")
    f = f[f.inc_matched & f.cf_matched].copy()
    unique(f, KEY)
    dates = mid("input_dates")
    d = dates[pd.to_numeric(dates.Reptyp).eq(4)].copy()
    d = d.rename(
        columns=dict(
            Stkcd="symbol", Accper="report_date", Annodt="actual", source_row="excel_row"
        )
    )
    d["report_date"] = pd.to_datetime(d.report_date)
    d["actual"] = pd.to_datetime(d.actual)
    keys = ["symbol", "report_date"]
    unique(d, keys)
    check(
        d.report_date.dt.strftime("%m-%d").eq("12-31").all() and d.actual.notna().all(),
        "报告期或公布日异常",
    )
    join = f.merge(
        d[keys + ["actual", "excel_row"]], on=keys, how="outer", validate="1:1", indicator=True
    )
    emit(
        join.loc[join._merge != "both", keys + ["bs_row", "excel_row", "_merge"]],
        "01_date_unmatched",
        False,
    )
    counts = join._merge.value_counts().to_dict()
    check(counts == {"both": 56213, "left_only": 1617, "right_only": 8236}, "双侧覆盖变化")
    y = join[join._merge != "right_only"].copy().sort_values("bs_row")
    check(
        y.published_on.equals(y.actual)
        and y.excel_row.eq(y.dates_row).fillna(False).sum() == 56213,
        "IAR行索引或日期不符",
    )
    check(y.total_assets.sum() == f.total_assets.sum(), "连接后资产合计改变")
    y["gap_days"] = (y.actual - y.score_date).dt.days
    y["state"] = np.select(
        [y.actual.isna(), y.gap_days.lt(0), y.gap_days.eq(0)],
        ["未匹配", "早于", "当日"],
        default="晚于",
    )
    check(y.state.eq(y.timing).all(), "原面板日期分类错误")
    arch = text_csv(io.BytesIO(box["02_日期与特征/annual_dates.csv"]))
    arch["year"] = arch.year.astype(int)
    z = y.merge(
        arch[KEY + ["dt", "published_on", "timing", "strict_time", "dates_row"]],
        on=KEY,
        how="outer",
        indicator="match",
        validate="1:1",
        suffixes=("", "_zip"),
    )
    check(z.match.eq("both").all(), "历史交接遗漏")
    for col, expected in {
        "dt": z.score_date.dt.strftime("%Y-%m-%d"),
        "published_on_zip": z.actual.dt.strftime("%Y-%m-%d"),
        "timing_zip": z.state,
        "strict_time_zip": z.strict_time.astype("string"),
        "dates_row_zip": z.excel_row.astype("Int64").astype("string"),
    }.items():
        check(z[col].eq(expected.fillna("")).all(), "交接口径差异 " + col)
    check(z.loc[z.actual.isna(), "strict_time"].isna().all(), "缺日期不能判按时或迟报")
    return y, counts


def model_dates(box):
    # 只为重建模型选行才用最后一次代码映射与首条。冲突保留标记，正式样本另行核查。
    f = mid("financial").sort_values("bs_row")
    r = mid("clean_roster")[["symbol", "company_id"]].drop_duplicates()
    unique(r, ["symbol"])
    f = f.rename(columns={"company_id": "annual_id"})
    b = f.merge(r, on="symbol", how="left", validate="m:1").dropna(subset=["company_id"])
    check((b.annual_id.isna() | b.annual_id.eq(b.company_id)).all(), "跨年映射冲突")
    b["multi"] = b.duplicated(ID, keep=False)
    b["roster_missing"] = b.annual_id.isna()
    emit(b.loc[b.multi, ID + ["symbol", "bs_row", "roster_row"]], "01_aliases", False)
    cols = ID + [
        "symbol",
        "bs_row",
        "inc_row",
        "cf_row",
        "dates_row",
        "roster_row",
        "timing",
        "published_on",
        "multi",
        "roster_missing",
    ]
    ref = b.drop_duplicates(ID)[cols]
    pred = gitcsv(CURRENT, "Code/机器学习-lpc-预测分数.csv")
    pred["pred_row"] = np.arange(len(pred)) + 2
    pred = pred.rename(columns={"listed_co_id": "company_id", "dt": "score_date"})
    pred.year = pred.year.astype(int)
    pred.score_date = pd.to_datetime(pred.score_date)
    unique(pred, ["company_id", "score_date", "window"])
    x = pred[OBS + ["pred_row", "label"]].merge(
        ref, on=ID, how="outer", validate="m:1", indicator=True
    )
    emit(
        x.loc[x._merge != "both", OBS + ["symbol", "_merge"]], "01_prediction_unmatched", False
    )
    check(not x._merge.eq("left_only").any(), "预测缺源行")
    q = x[x._merge.eq("both")].sort_values("pred_row").reset_index(drop=True)
    check(
        len(q) == len(pred) == 61388
        and q.label.equals(pred.label)
        and q[["inc_row", "cf_row"]].notna().all().all(),
        "预测记录或顺序错误",
    )
    check(
        q.score_date.eq(pd.to_datetime((q.year + 1).astype(str) + "-04-30")).all(), "评分年不符"
    )
    q["gap_days"] = (q.published_on - q.score_date).dt.days
    q["score_year"] = q.score_date.dt.year
    # 复核 6 个模型共享的测试行，不能把模型个数乘进分母。
    wide = gitcsv(CURRENT, "Code/机器学习-lpc-宽口径测试预测.csv").rename(
        columns={"listed_co_id": "company_id", "dt": "score_date"}
    )
    wide["score_date"] = pd.to_datetime(wide.score_date)
    wide["year"] = wide.year.astype(int)
    fields = ["company_id", "window", "score_date"]
    unique(wide, fields + ["model"])
    check(
        wide.model.nunique() == 6 and wide.groupby(fields).size().eq(6).all(),
        "宽表模型集合不完整",
    )
    rr = wide.merge(
        q[q.split == "test"][fields + ["symbol", "label", "year"]],
        on=fields,
        how="outer",
        validate="m:1",
        indicator=True,
        suffixes=("", "_check"),
    )
    check(
        rr._merge.eq("both").all()
        and all(rr[n].eq(rr[n + "_check"]).all() for n in ["symbol", "label", "year"]),
        "宽表与预测表不一致",
    )
    old = text_csv(io.BytesIO(box["03_模型对账/timing_review.csv"])).rename(
        columns={"listed_co_id": "company_id", "dt": "score_date"}
    )
    old.year = old.year.astype(int)
    old.score_date = pd.to_datetime(old.score_date)
    old = old[old.timing != "早于"]
    audit = q[q.timing != "早于"].merge(
        old, on=OBS + ["symbol", "timing"], how="outer", validate="1:1", indicator="diff"
    )
    check(not audit["diff"].eq("left_only").any(), "发现历史例外清单外的时点差异")
    removed = audit[audit["diff"].eq("right_only")]
    check(
        removed.timing.value_counts().to_dict() == {"当日": 2, "晚于": 1}, "历史差异构成已改变"
    )
    shared = audit[audit["diff"].eq("both")]
    check(
        shared.published_on_x.dt.strftime("%Y-%m-%d")
        .fillna("")
        .eq(shared.published_on_y)
        .all(),
        "两版日期不一致",
    )
    late = q[q.timing == "晚于"]
    check(len(late) == 183 and late.split.eq("test").sum() == 5, "晚披露数变化")
    for col in [
        "bs_row",
        "inc_row",
        "cf_row",
        "dates_row",
        "roster_row",
        "pred_row",
        "gap_days",
    ]:
        q[col] = q[col].astype("Int64")
    cols = OBS + [
        "symbol",
        "pred_row",
        "bs_row",
        "inc_row",
        "cf_row",
        "dates_row",
        "roster_row",
        "published_on",
        "gap_days",
        "timing",
        "multi",
        "roster_missing",
    ]
    for state, name in zip(STATES[1:], ["same_day", "late", "no_date"]):
        emit(q.loc[q.timing == state, cols], "01_" + name, False)
    emit(q.loc[q.multi | q.roster_missing, cols], "01_id_exceptions", False)
    emit(q.loc[(q.timing == "晚于") & (q.split == "test"), cols], "01_test_late", False)
    q["company_id"] = q.company_id.astype("string")
    locator = q.loc[
        q.timing.ne("早于") | q.multi | q.roster_missing,
        [
            "window",
            "split",
            "score_year",
            "pred_row",
            "bs_row",
            "inc_row",
            "cf_row",
            "dates_row",
            "roster_row",
            "gap_days",
            "timing",
            "multi",
            "roster_missing",
        ],
    ]
    unique(locator, ["pred_row"])
    emit(locator, "01_source_rows")
    save(q[cols], "01_predictions")
    return q, dict(
        wide_rows=len(wide),
        model_count=6,
        unique_test=len(wide) // 6,
        late_firm_years=len(late.drop_duplicates(ID)),
        unmatched_map=x._merge.value_counts().to_dict(),
    )


def report(df, by, name):
    x = df.copy()
    x["n"] = 1
    for val, key in zip(STATES, ["before", "same_day", "late", "no_date"]):
        x[key] = x.timing.eq(val).astype(int)
    cols = ["before", "same_day", "late", "no_date"]
    flags = [k for k in ["multi", "roster_missing"] if k in df]
    t = count(x, by, ["n"] + cols + flags)
    check(t[cols].sum(axis=1).eq(t.n).all() and t.n.sum() == len(x), "时点合计错误")
    emit(t, name)
    print(name, t[["n"] + cols + flags].sum().to_dict())


def main():
    prior()
    box = package()
    y, stat = calendar(box)
    report(y, ["year"], "01_dates")
    q, meta = model_dates(box)
    report(q, ["window", "split", "score_year"], "01_model_dates")
    print(meta)
    evidence("01_checks", dict(dates=stat, model=meta))


if __name__ == "__main__":
    main()
