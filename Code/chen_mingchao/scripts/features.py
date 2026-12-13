"""【AI 辅助生成】九项严格时点的算术试算，不认证原版。"""

import math

import numpy as np
import pandas as pd

from base import KEY, check_sources, report, require, save, table
from clean import check_key

VAR = {
    "roa": ("资产收益率", "net_profit / total_assets", "小数"),
    "op_margin": ("营业利润率", "operating_profit / revenue", "小数"),
    "leverage": ("资产负债率", "total_liabilities / total_assets", "小数"),
    "working_capital": (
        "营运资本率",
        "(total_current_assets - total_current_liabilities) / total_assets",
        "小数",
    ),
    "turnover": (
        "资产周转率（代理）",
        "2 × revenue / (total_assets + prev_total_assets)",
        "次",
    ),
    "growth": ("营收增长率", "revenue / prev_revenue - 1", "小数"),
    "log_assets": ("规模", "ln(total_assets)，资产以元计", "自然对数"),
    "cfo_assets": ("经营现金流资产比", "cfo_net / total_assets", "小数"),
    "cfo_debt": ("经营现金流负债比", "cfo_net / total_liabilities", "小数"),
}


def calculate(d):
    strict = d.strict_time.fillna(False)
    d["listed_after_report"] = d.listed_on.gt(d.report_date)
    d["later_history"] = d.past_announced_on.gt(d.source_end)
    same = d.prev_company_id.eq(d.company_id).fillna(False)
    prior = d.lag_matched & same & d.prev_published_on.lt(d.score_date)
    d["prev_check"] = "相邻年可按时匹配"
    d.loc[~d.prev_published_on.lt(d.score_date), "prev_check"] = (
        "前期未确认早于截面"
    )
    d.loc[~same, "prev_check"] = "前期主体不明或不同"
    d.loc[~d.lag_matched, "prev_check"] = "缺上期"
    d["has_revision"] = (
        d[["bs_corrected", "inc_corrected", "cf_corrected"]]
        .eq("1.0")
        .any(axis=1)
    )
    assets = d.total_assets
    sales = d.revenue
    debt = d.total_liabilities
    cash = d.cfo_net
    terms = {
        "roa": (d.net_profit, assets),
        "op_margin": (d.operating_profit, sales),
        "leverage": (debt, assets),
        "working_capital": (
            d.total_current_assets - d.total_current_liabilities,
            assets,
        ),
        "turnover": (sales, (assets + d.prev_total_assets) / 2),
        "growth": (sales, d.prev_revenue),
        "log_assets": (assets, assets),
        "cfo_assets": (cash, assets),
        "cfo_debt": (cash, debt),
    }
    reasons = []
    for key, (num, den) in terms.items():
        why = pd.Series("可试算", index=d.index)
        why.loc[num.isna()] = "分子缺失"
        why.loc[den.le(0)] = "分母非正"
        why.loc[den.isna()] = "分母缺失"
        if key == "turnover":
            why.loc[assets.le(0) | d.prev_total_assets.le(0)] = (
                "期初或期末资产非正"
            )
        if key in ("turnover", "growth"):
            why.loc[~prior] = d.loc[~prior, "prev_check"]
        why.loc[~strict] = "公布状态：" + d.loc[~strict, "timing"]
        valid = why.eq("可试算")
        value = num / den.where(valid)
        if key == "growth":
            value -= 1
        if key == "log_assets":
            value = np.log(assets.where(valid))
        require(value.notna().equals(valid), key + " 有效数")
        require(np.isfinite(value[valid]).all(), key + " 非有限值")
        d[key] = value
        d[key + "_why"] = why
        for reason, n in why.value_counts().items():
            reasons.append({"variable": key, "why": reason, "rows": int(n)})
    report(pd.DataFrame(reasons), "missing_reasons")
    return d


def verify(d):
    # 独立标量回算。换一种表达计算增长率及营运资本率。
    checks = []
    complete = d.dropna(subset=list(VAR)).sort_values(KEY)
    for r in complete.iloc[[0, len(complete) // 2, -1]].itertuples():
        a = r.total_assets
        s = r.revenue
        b = r.total_liabilities
        values = [
            r.net_profit / a,
            r.operating_profit / s,
            b / a,
            r.total_current_assets / a - r.total_current_liabilities / a,
            s / ((a + r.prev_total_assets) * 0.5),
            (s - r.prev_revenue) / r.prev_revenue,
            math.log(a),
            r.cfo_net / a,
            r.cfo_net / b,
        ]
        for name, val in zip(VAR, values, strict=True):
            y = getattr(r, name)
            require(math.isclose(y, val, rel_tol=1e-11, abs_tol=1e-12), name)
            checks.append(
                {
                    "symbol": r.symbol,
                    "year": r.year,
                    "variable": name,
                    "observed": y,
                    "recomputed": val,
                    "absolute_gap": abs(y - val),
                }
            )
    report(pd.DataFrame(checks), "recalculation")
    require(
        d.loc[~d.strict_time.fillna(False), list(VAR)].isna().all().all(),
        "混入未来或当日",
    )
    require(not d.approved_for_model.any(), "未核首版")
    check_key(d, KEY)


def run():
    check_sources()
    original = table("panel")
    result = calculate(original.copy())
    verify(result)
    pd.testing.assert_frame_equal(
        original, result[original.columns], check_exact=True
    )
    save(result, "ratios")
    fields = []
    stats = []
    for key, (title, formula, unit) in VAR.items():
        condition = "本期严格早于4月30日"
        if key in ("turnover", "growth"):
            condition += "，同代码同主体上期也须已公布"
        fields.append(
            {
                "variable": key,
                "label": title,
                "formula": formula,
                "unit": unit,
                "time": condition,
                "rule": "缺失或分母非正不算，保留有效负数",
                "use": (
                    "当期对数要求资产正值"
                    if key == "log_assets"
                    else (
                        "上年期末暂代期初，两者可能不同，正式值须核年报期初"
                        if key == "turnover"
                        else "试算，不代表通过首版检查"
                    )
                ),
            }
        )
        s = result[key].dropna()
        stats.append(
            {
                "variable": key,
                "total": len(result),
                "valid": len(s),
                "codes": result.loc[s.index, "symbol"].nunique(),
                "missing": len(result) - len(s),
                "negative": int(s.lt(0).sum()),
                "min": s.min(),
                "median": s.median(),
                "max": s.max(),
            }
        )
    report(pd.DataFrame(fields), "variable_dictionary")
    report(pd.DataFrame(stats), "ratio_summary")
    # P09、P11，逐年列出公司年分母。保留各指标极值原行供追查。
    annual = []
    extremes = []
    for date, rows in result.groupby("score_date"):
        for key in VAR:
            annual.append(
                {
                    "date": date.date(),
                    "variable": key,
                    "total": len(rows),
                    "codes": rows.symbol.nunique(),
                    "strict": int(rows.strict_time.sum()),
                    "valid": int(rows[key].count()),
                    "all_nine": int(rows[list(VAR)].notna().all(axis=1).sum()),
                }
            )
    for key in VAR:
        for side, pos in [
            ("最小", result[key].idxmin()),
            ("最大", result[key].idxmax()),
        ]:
            r = result.loc[pos]
            extremes.append(
                {
                    "variable": key,
                    "side": side,
                    "symbol": r.symbol,
                    "year": r.year,
                    "value": r[key],
                    "revenue": r.revenue,
                    "prev_revenue": r.prev_revenue,
                    "row": r.inc_row,
                    "note": "原值保留，需核口径可比性及首版",
                }
            )
    counts = pd.DataFrame(annual)
    for record in stats:
        part = counts[counts.variable == record["variable"]]
        require(part.valid.sum() == record["valid"], "逐年有效数")
    report(counts, "annual_counts")
    report(pd.DataFrame(extremes), "extreme_cases")
    print(pd.DataFrame(stats).to_string(index=False))
    print(result.prev_check.value_counts())


if __name__ == "__main__":
    run()
