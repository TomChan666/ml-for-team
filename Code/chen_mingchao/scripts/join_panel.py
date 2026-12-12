"""【AI 辅助生成】连接与时点核验。不得当作最终标签。"""

import pandas as pd

from base import KEY, check_sources, log_json, report, require, save, table
from clean import check_key

BOARD = ("600", "601", "603", "605", "000", "001", "002", "003")
AUDIT = []
FLOW = []


def join(left, right, keys, step, relation="1:1"):
    """用键查左右差集。保留左表原始次序和所有字段。"""
    for d in (left, right):
        require(not d[keys].isna().any().any(), step + " 空键")
    check_key(left, KEY)
    require(not right.duplicated(keys).any(), step + " 非唯一右键")
    a, b = (pd.MultiIndex.from_frame(d[keys]) for d in (left, right))
    lost, extra = ~a.isin(b), ~b.isin(a)
    save(left.loc[lost, list(dict.fromkeys(KEY + keys))], step + "_left")
    save(right.loc[extra, keys], step + "_right")
    col = step + "_matched"
    out = left.merge(
        right,
        on=keys,
        how="left",
        validate=relation,
        indicator=col,
        suffixes=(False, False),
    )
    out[col] = out[col].eq("both")
    require((out[col].to_numpy() == ~lost).all(), step + " 标记")
    require(len(out) == len(left), step + " 行数")
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True), out[left.columns], check_exact=True
    )
    check_key(out, KEY)
    AUDIT.append(
        {
            "step": step,
            "relation": relation,
            "keys": ",".join(keys),
            "left_n": len(left),
            "left_codes": left.symbol.nunique(),
            "right_n": len(right),
            "after_n": len(out),
            "matched": int(out[col].sum()),
            "rate": round(float(out[col].mean()), 8),
            "left_unmatched": int(lost.sum()),
            "right_unmatched": int(extra.sum()),
            "assets_before": float(left.total_assets.sum()),
            "assets_after": float(out.total_assets.sum()),
        }
    )
    return out


def candidates(data, flag, prefix):
    cols = ["symbol", "company_id", "announced_on", "effective_on"]
    d = data.loc[data[flag], cols].sort_values(cols).drop_duplicates()
    key = cols[:2]
    require(
        not d.duplicated(key + ["announced_on"]).any(), prefix + " 同日多条"
    )
    d = d.drop_duplicates(key, keep="first")
    return d.rename(columns={c: prefix + "_" + c for c in cols[2:]})


def step(d, condition, why):
    mask = condition.fillna(False)
    save(d.loc[~mask, KEY], "out_" + str(len(FLOW)))
    r = d.loc[mask].reset_index(drop=True)
    FLOW.append(
        {
            "condition": why,
            "before": len(d),
            "excluded": len(d) - len(r),
            "observations": len(r),
            "symbols": r.symbol.nunique(),
            "issuers": r.company_id.nunique() if "company_id" in r else None,
            "min_year": r.year.min(),
            "max_year": r.year.max(),
        }
    )
    check_key(r, KEY)
    return r


def financial():
    f = table("clean_bs")
    for n in ["inc", "cf", "dates", "roster"]:
        f = join(f, table("clean_" + n), KEY + ["report_date"], n)
    prev = f[
        [
            "symbol",
            "year",
            "total_assets",
            "revenue",
            "published_on",
            "company_id",
            "bs_corrected",
            "inc_corrected",
        ]
    ].copy()
    prev.year += 1
    prev = prev.rename(columns={k: "prev_" + k for k in prev if k not in KEY})
    f = join(f, prev, KEY, "lag")
    f["score_date"] = pd.to_datetime((f.year + 1).astype(str) + "-04-30")
    f["timing"] = "未匹配"
    f.loc[f.dates_matched & f.published_on.isna(), "timing"] = "源值缺失"
    for cmp, label in [("lt", "早于"), ("eq", "当日"), ("gt", "晚于")]:
        mask = getattr(f.published_on, cmp)(f.score_date)
        f.loc[mask, "timing"] = label
    f["strict_time"] = f.published_on.lt(f.score_date).astype("boolean")
    f.loc[f.published_on.isna(), "strict_time"] = pd.NA
    f["day_end_time"] = f.published_on.le(f.score_date).astype("boolean")
    f.loc[f.published_on.isna(), "day_end_time"] = pd.NA
    common = f.inc_matched & f.cf_matched
    timing = f.loc[common].groupby(["year", "timing"]).size()
    report(timing.rename("rows").reset_index(), "disclosure")
    print(
        "三表共有",
        common.sum(),
        f.loc[common, "timing"].value_counts().to_dict(),
    )
    save(f, "financial")
    return f


def scope(f):
    d = step(f, f.year.between(2014, 2024), "2015—2025 评分日")
    d = step(d, d.inc_matched & d.cf_matched, "三表存在")
    d = step(
        d,
        d.roster_matched & d.listed_on.notna() & d.company_id.notna(),
        "当年名录有上市日及主体",
    )
    d = join(
        d, table("clean_firms"), ["symbol", "listed_on"], "company", "m:1"
    )
    d = join(d, table("clean_market"), ["symbol"], "market", "m:1")
    d = step(
        d,
        d.company_matched
        & d.stock_type.eq("A")
        & d.symbol.str.startswith(BOARD),
        "上市期明确的沪深主板 A 股候选",
    )
    d = step(
        d,
        ~d.market_matched
        | (
            d.market_code.isin(["1.0", "4.0"])
            & d.market_listed_on.eq(d.listed_on)
        ),
        "有市场表时须板块和上市日一致",
    )
    exit_conflict = (
        d.exit_on.notna()
        & d.market_exit_on.notna()
        & (d.exit_on != d.market_exit_on)
    )
    d = step(d, ~exit_conflict, "剔除退市日冲突")
    d["exit_known_on"] = d.exit_on.fillna(d.market_exit_on)
    d = step(
        d,
        d.listed_on.le(d.score_date)
        & (d.exit_known_on.isna() | d.exit_known_on.gt(d.score_date)),
        "评分时已上市且未发现已退市",
    )
    d = step(
        d,
        d.industry.str.match(r"^[A-S]") & ~d.industry.str.startswith("J"),
        "年末行业有记录且非金融",
    )
    d = step(d, d.listing_state.eq("正常上市"), "报告年末正常上市")
    return d


def follow(d):
    ev, hist = table("clean_events"), table("clean_history")
    keys = ["symbol", "company_id"]
    for src, flag, prefix in [
        (ev, "entry", "base"),
        (ev, "ending", "delist"),
        (hist, "entry", "past"),
    ]:
        d = join(d, candidates(src, flag, prefix), keys, prefix, "m:1")
    d["w1_end"] = d.score_date + pd.DateOffset(years=1)
    d["w2_end"] = d.score_date + pd.DateOffset(years=2)
    # 历史补证仅提示更早风险，绝不延伸主库随访终点。
    end = ev.announced_on.max()
    d["history_alert"] = (
        d.past_announced_on.lt(d.base_announced_on)
        | (d.past_announced_on.notna() & d.base_announced_on.isna())
    ) & (d.past_announced_on <= end)
    d["date_alert"] = False
    for name in ["base", "past", "delist"]:
        d["date_alert"] |= d[name + "_announced_on"].gt(
            d[name + "_effective_on"]
        )
    d["prior_alert"] = d.base_announced_on.le(d.score_date)
    d["entry_in_w1"] = d.base_announced_on.gt(d.score_date) & (
        d.base_announced_on <= d.w1_end
    )
    d["entry_in_w2"] = d.base_announced_on.gt(d.w1_end) & (
        d.base_announced_on <= d.w2_end
    )
    d["first_edition_checked"] = False
    d["approved_for_model"] = False
    d["source_end"] = end
    for w in ("w1", "w2"):
        last = d[w + "_end"]
        d[w + "_time_covered"] = last <= end
        status = pd.Series("无候选，个体随访待核", index=d.index)
        status.loc[last > end] = "窗口超过主库"
        status.loc[d.exit_known_on.le(last) & d.exit_known_on.le(end)] = (
            "退市及此前无警示待核"
        )
        status.loc[d["entry_in_" + w]] = "窗内警示候选"
        if w == "w2":
            status.loc[d.entry_in_w1] = "第一年有候选，核实后记0并单列"
        status.loc[d.prior_alert] = "评分前已有警示候选"
        status.loc[d.history_alert] = "更早历史待核"
        status.loc[d.date_alert] = "日期逆序待核"
        d[w + "_check"] = status
    check_key(d, ["symbol", "score_date"])
    f = d.groupby(["year", "score_date"]).agg(
        observations=("symbol", "size"),
        issuers=("company_id", "nunique"),
        before=("strict_time", "sum"),
        by_day_end=("day_end_time", "sum"),
        late=("timing", lambda s: s.eq("晚于").sum()),
        unknown=("published_on", lambda s: s.isna().sum()),
        earlier_history=("history_alert", "sum"),
        w1_time_covered=("w1_time_covered", "sum"),
        w2_time_covered=("w2_time_covered", "sum"),
    )
    report(f.reset_index(), "coverage")
    for w in ["w1", "w2"]:
        a = d.groupby(["year", w + "_check"]).size().reset_index(name="rows")
        require(a.rows.sum() == len(d), "窗口计数")
        report(a, w + "_review")
    return d


def run():
    check_sources()
    d = follow(scope(financial()))
    report(pd.DataFrame(AUDIT), "joins")
    report(pd.DataFrame(FLOW), "flow")
    log_json(
        {
            "missing": d.isna().sum().to_dict(),
            "types": d.dtypes.astype(str).to_dict(),
        },
        "panel_fields",
    )
    print(pd.DataFrame(FLOW).to_string(index=False))
    print("覆盖终点", d.source_end.max())
    save(d, "panel")


if __name__ == "__main__":
    run()
