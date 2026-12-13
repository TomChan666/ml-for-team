"""【AI 辅助生成｜Codex · GPT-6】仅供获授权组内复核。"""

from datetime import datetime
from io import BytesIO
import math
import unicodedata

import openpyxl
import pandas as pd
import xlsxwriter

from base import OUT, REF, require, digest
from features import VAR

BOOK = OUT / "陈铭超_第一周试做与核查.xlsx"
INK = "#172E47"
TEAL = "#006E68"
AMBER = "#975510"
ROLES = dict(
    annual="当年年报",
    previous="上期年报",
    notice="警示或摘牌",
    earlier="前次警示",
    removal="撤销警示",
    possible="可能提示",
)
LINKS = {"source", "annual_link", "notice_link"}
HUMAN = ["verdict", "review_note", "reviewer", "reviewed"]
NUMBERS = set("""year matched different non_consolidated page scope_page pages
db_amount pdf_amount comparative last_report asset_comparison sales_comparison
observations issuers before_n by_day_end late unknown earlier_history
w1_time_covered
w2_time_covered rows codes matched_issuers missed_by_symbol strict
isolated candidate1
candidate2 time1 time2 complete9 approved total valid missing negative
min median max
excluded symbols min_year max_year events_row""".split()) | set(VAR)
MONEY = {
    "db_amount",
    "pdf_amount",
    "comparative",
    "last_report",
    "asset_comparison",
    "sales_comparison",
}


def data(name):
    return pd.read_csv(OUT / (name + ".csv"), dtype=str, keep_default_na=False)


def tabs():
    t = data("trial")
    for k in HUMAN:
        t[k] = ""
    a = data("amount_checks")
    b = data("comparison_checks")
    e = data("notice_checks")
    links = data("public_documents").merge(
        pd.read_csv(REF / "disclosure_index.csv", dtype=str)[
            ["doc_id", "title"]
        ],
        on="doc_id",
        validate="1:1",
    )
    for d in [a, b, e, links]:
        d["role"] = d.role.map(ROLES)
        require(d.role.notna().all(), "原件用途")
    return [
        (
            "本人复核",
            "浅黄栏留给陈铭超。建议另存填写，保留未签原版。",
            t,
            "case_id symbol stock_name group annual_link notice_link "
            "verdict review_note reviewer reviewed ai_comment",
            "编号 代码 简称 选案类别 年报 公告 本人结论 本人依据及差异 复核人 复核日 AI核查意见",
        ),
        (
            "案例判断",
            "按边界有意选取，各组5例。首发、退市前无警示均需进一步核历史。",
            t,
            "case_id symbol stock_name group score_date published_on "
            "timing db_notice public_notice effect position evidence "
            "ai_comment matched different non_consolidated company_id",
            "编号 代码 简称 选案类别 评分日 年报公布 相对评分日 库内公告日 原件披露日 实施或摘牌日 窗口判断 证据范围 "
            "AI核查意见 合并同额项 差异项 非合并项 主体号",
        ),
        (
            "警示与退出",
            "对照首页日期，原始原因码与原文另存。C02 提示不作事件，C18 年号有疑。",
            e,
            "case_id symbol role public_date effect db_date db_effect "
            "check source events_row before after reason_id reason title",
            "编号 代码 公告用途 披露日 实施或摘牌 库内公告 库内生效 原件核对 公告 原表行号 变更前 变更后 原因码 "
            "库内原文 索引标题",
        ),
        (
            "原件试算",
            "当期披露值。比率均为小数，资产周转率以次计。空白不可填零。",
            data("statement_trial"),
            "case_id symbol score_date status "
            + " ".join(VAR)
            + " opening_tag asset_comparison sales_comparison",
            "编号 代码 评分日 试算处理 资产收益率 营业利润率 资产负债率 营运资本率 资产周转率 营收增长率 资产自然对数 "
            "经营现金流资产比 经营现金流负债比 资产比较列时点 资产比较数_元 收入比较数_元",
        ),
        (
            "金额核对",
            "年报正文按PDF页序定位。金额为名义元，保留两位小数。差异不覆盖数据库。",
            a,
            "case_id symbol year role sheet label page db_amount "
            "pdf_amount result scope scope_page source",
            "编号 代码 报告年 取数来源 报表 行项目 页码 库内金额 年报金额 核查结果 报表口径 声明页 原件",
        ),
        (
            "年初与前报",
            "当期比较列与上年独立原件对照。明确列为1月1日才用作期初。",
            b,
            "case_id symbol year label second_heading comparative "
            "last_report comparison page source",
            "编号 代码 报告年 项目 比较列时点 当期比较数_元 上年原件数_元 核对结果 当期页码 当期原件",
        ),
        (
            "日期冲突",
            "明德生物。保留库内日期，按公告重看位置，三条均隔离。",
            data("date_conflict"),
            "symbol score_date w1_end w2_end base_announced_on "
            "public_date old_position new_position",
            "代码 评分日 第一年末 第二年末 库内公告日 正式公告日 原始位置 复核位置",
        ),
        (
            "年度覆盖",
            "按评分日统计。日终前含当日，时间覆盖只比较窗口末日与主库上界。",
            data("coverage").rename(columns={"before": "before_n"}),
            "year score_date observations issuers before_n by_day_end "
            "late unknown earlier_history w1_time_covered w2_time_covered",
            "报告年 评分日 公司年 主体数 严格早于 日终前含当日 晚于 未知 更早历史待核 一窗时间覆盖 二窗时间覆盖",
        ),
        (
            "逐年候选",
            "位置候选含未过时点者。时间筛查额外要求严格早于且整体窗口足够，覆盖不足留空。",
            data("annual_candidates"),
            "date rows strict isolated candidate1 candidate2 covered1 "
            "covered2 time1 time2 complete9 approved",
            "评分日 公司年 严格早于 日期隔离 一窗位置候选 二窗位置候选 一窗覆盖 二窗覆盖 一窗时间筛查 二窗时间筛查 "
            "库内九项全 正式准入",
        ),
        (
            "主体核对",
            "主库 InstitutionID 直接对照 ListedCoID。810 覆盖所有变更类型。",
            data("identity_counts"),
            "group rows codes issuers matched_issuers missed_by_symbol",
            "事件范围 原表记录 证券数 主体数 名录匹配主体数 仅按代码漏掉行数",
        ),
        (
            "样本流量",
            "逐步筛查公司年。末行为检查底表，正式样本尚未确定。",
            data("flow").rename(columns={"before": "before_n"}),
            "condition before_n excluded observations symbols issuers "
            "min_year max_year",
            "保留条件 筛前行数 移出行数 筛后行数 证券数 主体数 期初报告年 期末报告年",
        ),
        (
            "九项统计",
            "来自数据库代理试算。全量严格时点，保留负值、缺失与极端值。",
            data("ratio_summary"),
            "variable total valid codes missing negative min median max",
            "变量 公司年 有效值 有效证券 缺失 负值 最小值 中位数 最大值",
        ),
        (
            "字段字典",
            "试做表30列，检查底表105列。两表的周转率、增长率来源不同。",
            data("delivery_fields"),
            "dataset variable label dtype unit rule valid missing",
            "数据表 变量 含义 数据类型 单位 取值规则 有效数 缺失数",
        ),
        (
            "原件目录",
            "每条链接指向巨潮原件，日期按披露索引核对。完整校验值见来源清单。",
            links,
            "case_id symbol role index_day title doc_id pages source sha256",
            "编号 代码 用途 披露日 索引标题 公告编号 总页数 原件 SHA-256",
        ),
    ]


def width(text):
    return sum(
        2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in str(text)
    )


def cell_value(k, v):
    if v == "":
        return None
    if k in NUMBERS:
        return float(v)
    if v in ("True", "False"):
        return "是" if v == "True" else "否"
    return v


def export(path):
    items = tabs()
    buf = BytesIO()
    book = xlsxwriter.Workbook(
        buf,
        {
            "in_memory": True,
            "strings_to_formulas": False,
            "strings_to_urls": False,
        },
    )
    book.set_properties(
        {
            "title": "陈铭超 · 第一周财报与警示核查",
            "author": "Codex（AI 辅助生成）",
            "created": datetime(2026, 12, 13),
        }
    )

    def style(bg, fg=INK, bold=False, size=10, **kw):
        return book.add_format(
            dict(
                font_name="Microsoft YaHei",
                font_size=size,
                font_color=fg,
                bold=bold,
                bg_color=bg,
                valign="vcenter",
                **kw,
            )
        )

    title = style(INK, "white", True, 15, indent=1)
    subtitle = style("#E2F2EF", TEAL, False, 10, indent=1)
    head = style(TEAL, "white", True, align="center", text_wrap=True)
    alert = style("#FCE9D7", "#863200", True, text_wrap=True, indent=1)
    yellow = style(
        "#FFF2C8", INK, False, text_wrap=True, border=1, border_color="#EBDCB1"
    )
    nav = style("#E1F1F2", TEAL, True, 11, underline=True, indent=1)
    plain = style("#F2F6FA", INK, False, 10, text_wrap=True, indent=1)
    chapter = style(TEAL, "white", True, 11, indent=1)
    formats = {}
    for i, c in enumerate(["#FFFFFF", "#F1F6FA"]):
        formats[i, "text"] = style(c, text_wrap=True, indent=1)
        formats[i, "url"] = style(
            c, "#036AA4", True, underline=True, align="center"
        )
        for cat, pat in [
            ("int", "#,##0"),
            ("money", "#,##0.00;[Red](#,##0.00);0.00"),
            ("ratio", "0.000000;[Red](0.000000);0.000000"),
        ]:
            formats[i, cat] = style(c, align="right", indent=1, num_format=pat)
    home = book.add_worksheet("查阅说明")
    home.hide_gridlines(2)
    home.set_tab_color(INK)
    home.set_column(0, 0, 21)
    home.set_column(1, 1, 104)
    home.merge_range(
        "A1:B1",
        "陈铭超    /    财报指标与首次风险警示     ·     第一周核查",
        title,
    )
    home.merge_range(
        "A2:B2",
        "2026-12-13      研究试做     |     AI 辅助生成 · Codex GPT-6     | "
        "    待本人复核     |     仅限获授权组内使用",
        subtitle,
    )
    home.set_row(0, 40)
    home.set_row(1, 26)
    notes = [
        (
            "计算范围",
            "主库 6542c8f，个人补证 18cbd5d。28,001 个公司年度中，26,181 条年报严格早于评分日。"
            "库内九项齐全 25,059 条，周转率暂用上年期末代理。",
        ),
        (
            "公开原件",
            "64 份原件，188 项金额。156 项合并同额，22 项存在差异，10 项未编合并表。20 例中 10 "
            "例按原件算齐九项，2 例缺明确期初。",
        ),
        (
            "主体键",
            "810 个原表主体全部对上。警示按主体直连，退市同时查证券。仅按主体取退市日会改变 23 条日期。",
        ),
        (
            "判断边界",
            "明德、紫鑫共 6 条日期有疑。正式准入为 0，未知标签留空。需续核授权、首版、首次警示和个体随访。",
        ),
        (
            "个人核查",
            "先到“本人复核”另存一份，打开原件后填入判断、证据与日期。栏目空白均表示尚未签认。",
        ),
    ]
    for i, (left, right) in enumerate(notes, 2):
        home.write(i, 0, left, chapter)
        home.write(i, 1, right, alert if i == 5 else plain)
        home.set_row(i, 40)
    home.merge_range("A8:B8", "目录     /     单击页签名称查看证据", title)
    home.set_row(7, 30)
    sheets = []
    for i, (name, desc, d, keys, labels) in enumerate(items):
        ws = book.add_worksheet(name)
        col = keys.split()
        labels = labels.split()
        require(len(col) == len(labels), name)
        home.write_url(8 + i, 0, f"internal:'{name}'!A1", nav, name)
        home.write(8 + i, 1, desc, plain)
        home.set_row(8 + i, 29)
        ws.hide_gridlines(2)
        ws.set_tab_color(AMBER if i == 0 else TEAL if i < 7 else INK)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.repeat_rows(0, 2)
        ws.set_zoom(90)
        ws.set_row(0, 32)
        ws.set_row(1, 26)
        ws.set_row(2, 34)
        ws.write_url("A1", "internal:'查阅说明'!A1", nav, "返回目录")
        ws.merge_range(
            0,
            1,
            0,
            len(col) - 1,
            f"{i+1:02d}    /    {name}     ·     {len(d)} 行",
            title,
        )
        ws.merge_range(1, 0, 1, len(col) - 1, desc, subtitle)
        ws.freeze_panes(3, 2 if i < 6 else 1)
        ws.autofilter(2, 0, 2 + len(d), len(col) - 1)
        widths = []
        for j, (k, l) in enumerate(zip(col, labels)):
            w = max(13, width(l) + 5, min(44, max(width(v) for v in d[k]) + 5))
            if k in LINKS:
                w = 13
            if k in MONEY:
                w = 24
            if k in VAR:
                w = max(17, width(l) + 4)
            if k in ("review_note", "ai_comment", "title", "rule"):
                w = 50
            if k in ("verdict", "reviewed"):
                w = 17
            if k == "sha256":
                w = 73
            if k == "symbol":
                w = 12
            if k in ("min", "max", "median"):
                w = 18
            ws.set_column(j, j, w)
            widths.append(w)
            ws.write(2, j, l, head)
        if name == "本人复核":
            ws.data_validation(
                "G4:G23",
                {
                    "validate": "list",
                    "source": ["核对相符", "有差异", "证据不足", "需讨论"],
                },
            )
        values = []
        for n, row in enumerate(d[col].itertuples(index=False, name=None)):
            expected = []
            lines = 1
            for j, (k, x) in enumerate(zip(col, row)):
                v = cell_value(k, x)
                expected.append(v)
                if k in HUMAN:
                    ws.write_blank(3 + n, j, None, yellow)
                    continue
                cat = "text"
                if k in LINKS and v:
                    ws.write_url(
                        3 + n, j, v, formats[n % 2, "url"], "打开原件"
                    )
                    continue
                if k in NUMBERS:
                    cat = (
                        "money"
                        if k in MONEY
                        else (
                            "ratio"
                            if k in VAR or k in ["min", "median", "max"]
                            else "int"
                        )
                    )
                else:
                    lines = max(lines, math.ceil(width(x) / (widths[j] - 4)))
                fmt = formats[n % 2, cat]
                if k in (
                    "position",
                    "result",
                    "check",
                    "comparison",
                    "evidence",
                    "status",
                ) and any(
                    a in x
                    for a in ["冲突", "待核", "差异", "未编", "留空", "不同"]
                ):
                    fmt = alert
                ws.write(3 + n, j, v, fmt)
            ws.set_row(3 + n, max(43 if i == 0 else 28, lines * 17 + 8))
            values.append(expected)
        sheets.append((name, col, values))
    book.close()
    # 从内存和落盘文件读回，证实链接、数值、空白审核栏与代码前导零。
    z = buf.getvalue()
    fingerprint = path.with_suffix(".generated.sha256")
    if path.exists():
        require(
            fingerprint.is_file()
            and digest(path) == fingerprint.read_text().strip(),
            "工作簿可能已人工编辑。请另存已有复核结果并更换输出名。",
        )
    path.write_bytes(z)
    require(path.read_bytes() == z, "工作簿写入不完整")
    verify = openpyxl.load_workbook(path)
    require(len(verify.sheetnames) == 1 + len(sheets), "缺页")
    cells = links = 0
    for name, col, rows in sheets:
        ws = verify[name]
        require(ws.max_row == 3 + len(rows) and ws.auto_filter.ref, name)
        for i, row in enumerate(rows, 4):
            for j, (k, v) in enumerate(zip(col, row), 1):
                cell = ws.cell(i, j)
                if k in LINKS and v:
                    require(cell.hyperlink.target == v, "链接不符")
                    links += 1
                elif isinstance(v, float):
                    require(
                        math.isclose(
                            cell.value, v, rel_tol=1e-14, abs_tol=1e-12
                        ),
                        k,
                    )
                else:
                    require(
                        cell.value == v and cell.data_type != "f", name + k
                    )
                cells += 1
    verify.close()
    fingerprint.write_text(digest(path) + "\n", encoding="utf8")
    print(path.name, len(sheets) + 1, "页", cells, "格", links, "个外链")


if __name__ == "__main__":
    export(BOOK)
