"""【AI 辅助生成｜Codex · GPT-6】对照两个交付表中的每一列。"""

import pandas as pd
from base import report, table, require
from features import VAR

LABELS = dict(
    symbol="六位证券代码，保留前导零",
    report_date="财报期末，12月31日",
    year="报告年，评分年前一年",
    company_id="名录主体号，与变更表机构号直连",
    total_assets="资产总计",
    total_liabilities="负债合计",
    total_current_assets="流动资产",
    total_current_liabilities="流动负债",
    revenue="营业收入",
    operating_profit="营业利润",
    net_profit="合并净利润，含少数股东损益",
    cfo_net="经营活动产生的现金流量净额",
    published_on="年报实际公布日",
    industry="报告年行业",
    listed_on="历史上市日",
    listing_state="报告年末上市状态",
    stock_name="报告年末简称",
    score_date="次年4月30日",
    timing="年报公布日相对评分日的状态",
    strict_time="公布日严格早于评分日",
    day_end_time="公布日早于或等于评分日",
    stock_type="证券类型",
    exit_on="公司基本情况表退市日",
    firm_name="公司基本情况表名称",
    market_code="公司文件市场代码",
    market_listed_on="公司文件上市日",
    market_exit_on="公司文件退市日",
    exit_known_on="核对两表后已知的证券退市日",
    w1_end="评分日加一年，右端包含",
    w2_end="评分日加两年，右端包含",
    history_alert="补充历史在库期内有更早警示候选",
    date_alert="公告日迟于实施日，日期逆序",
    prior_alert="首次候选不晚于截面",
    entry_in_w1="库内最早候选是否落在评分后第一年，左开右闭",
    entry_in_w2="库内最早候选是否落在评分后第二年，左开右闭",
    first_edition_checked="完整首版核验完成，本轮均否",
    approved_for_model="允许建模，本轮均否",
    source_end="主库最晚变更公告日",
    listed_after_report="报告年末以后才上市",
    later_history="历史候选晚于主库上界",
    prev_check="上期连续性、身份与可得性检查",
    has_revision="任一当期三表标记更正",
    event_conflict="明德库内日期与公告跨年，改变相对位置",
    text_warning="紫鑫原件日期矛盾，窗口可能受影响",
    y1="未来一年正式标签，尚未认定",
    y2="满一年正式标签，尚未认定",
    case_id="手工选案顺序号",
    group="主要入选原因，边界可重叠",
    position="个案时点解释",
    evidence="本轮原件能证明的范围",
    reason_code="所选变更行的原始原因码",
    reason="原表原因文字，未作原因重分类",
)
PREFIX = dict(
    bs="资产负债表",
    inc="利润表",
    cf="现金流量表",
    dates="年报公布日",
    roster="年度名录",
    firms="公司基本情况",
    company="公司基本情况",
    market="公司文件",
    lag="上年财报",
    base="主库首次警示候选",
    past="历史警示候选",
    delist="终止上市",
)
UNITS = [
    "total_assets",
    "total_liabilities",
    "total_current_assets",
    "total_current_liabilities",
    "revenue",
    "operating_profit",
    "net_profit",
    "cfo_net",
]


def explain(k, trial):
    if k in VAR:
        label, formula, unit = VAR[k]
        if trial and k == "turnover":
            label = "资产周转率"
            formula = "2 × revenue / (明确期初资产 + total_assets)"
        elif trial and k == "growth":
            formula = "revenue / 当期年报上年比较营业收入 − 1"
        return label, unit, formula
    if k.endswith("_why"):
        return VAR[k[:-4]][0] + "试算或缺失原因", "类别", "按指标检查顺序"
    if k.startswith("prev_") and k != "prev_check":
        name, unit, _ = explain(k[5:], trial)
        return "上年" + name, unit, "同代码相邻上一财年，使用前另核主体"
    for i in (1, 2):
        if k == f"w{i}_time_covered":
            return (
                f"第{i}窗结束日在主库时间范围内",
                "布尔",
                "不代表个体随访完整",
            )
        if k in [f"w{i}_check", f"window_{i}", f"review_window{i}"]:
            return (
                f"第{i}窗核查状态",
                "类别",
                (
                    "原始候选，仍须叠加隔离"
                    if k[0:2] in ["w1", "w2"]
                    else "已叠加日期隔离，非标签"
                ),
            )
    if k in LABELS:
        unit = "名义元" if k in UNITS else "见类型"
        return LABELS[k], unit, "研究方案第6—7页及字段映射表"
    prefix, tail = k.split("_", 1)
    label = {
        "row": "原记录号",
        "corrected": "更正标记",
        "revision": "更正日期",
        "matched": "匹配标记",
        "announced_on": "公告日",
        "effective_on": "实施日",
    }[tail]
    return (
        PREFIX[prefix] + label,
        "见类型",
        "财报行从1起，其余为原表行号" if tail == "row" else "原表或按键匹配",
    )


def run():
    rows = []
    for name in ["trial_20", "review_panel"]:
        d = table(name)
        for k in d:
            label, unit, rule = explain(k, name == "trial_20")
            rows.append(
                dict(
                    dataset=name,
                    variable=k,
                    label=label,
                    dtype=str(d[k].dtype),
                    unit=unit,
                    rule=rule,
                    valid=int(d[k].count()),
                    missing=int(d[k].isna().sum()),
                )
            )
    fields = pd.DataFrame(rows)
    require(not fields.duplicated(["dataset", "variable"]).any(), "字典重复")
    report(fields, "delivery_fields")
    print(fields.groupby("dataset").size())


if __name__ == "__main__":
    run()
