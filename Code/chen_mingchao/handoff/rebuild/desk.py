"""【AI 辅助生成｜Codex · GPT-6】交接确认工作簿。手工回执一律留空。"""

from io import BytesIO
import math
import unicodedata
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.hyperlink import Hyperlink

from prepare import TEAM, OUT, EV, FIN, DIFF, ok, pd

DEST = TEAM / "交接确认表.xlsx"
NAVY = "172D49"
TEAL = "006A66"
FILL = "FFF1C3"
BLUE = "065095"
WHITE = "FFFFFF"
book = openpyxl.Workbook()
home = book.active
home.title = "交接顺序"
tables = {}
menus = []


def fill(c, text, color, fg=NAVY, size=10, bold=False, align="left"):
    c.value = text
    c.font = Font(name="Microsoft YaHei", size=size, color=fg, bold=bold)
    c.fill = PatternFill("solid", fgColor=color)
    c.alignment = Alignment(
        horizontal=align, vertical="center", wrap_text=True, indent=1
    )
    return c


def sheet_style(ws):
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:3"
    ws.sheet_properties.tabColor = TEAL


def span(ws, r, start, end, value, color, fg, size, bold=False):
    ws.merge_cells(start_row=r, start_column=start, end_row=r, end_column=end)
    return fill(ws.cell(r, start), value, color, fg, size, bold)


def chars(v):
    return sum(
        2 if unicodedata.east_asian_width(c) in "FWA" else 1 for c in str(v)
    )


def link(c, name):
    c.hyperlink = Hyperlink(
        ref=c.coordinate, location="'" + name + "'!A1", display=c.value
    )


def grid(name, caption, headers, widths, rows, editable=(), choices=None):
    ws = book.create_sheet(name)
    sheet_style(ws)
    n = len(headers)
    menus.append((name, caption, len(rows)))
    ok(len(widths) == n and all(len(r) == n for r in rows), name)
    ws.freeze_panes = "C4"
    if editable:
        ws.sheet_properties.tabColor = "B46A0D"
    link(fill(ws.cell(1, 1), "返回首页", "E0F3F1", TEAL, 10, True), "交接顺序")
    span(
        ws,
        1,
        2,
        n,
        name + "     /     " + str(len(rows)) + " 项",
        NAVY,
        WHITE,
        15,
        True,
    )
    span(ws, 2, 1, n, caption, "E0F3F1", TEAL, 10)
    ws.row_dimensions[1].height = 34
    ws.row_dimensions[2].height = 37
    ws.row_dimensions[3].height = 34
    for j, (h, w) in enumerate(zip(headers, widths), 1):
        ws.column_dimensions[get_column_letter(j)].width = w
        fill(
            ws.cell(3, j),
            h,
            "A5620B" if j in editable else TEAL,
            WHITE,
            10,
            True,
        )
    ws.auto_filter.ref = "A3:" + get_column_letter(n) + str(3 + len(rows))
    for i, row in enumerate(rows, 4):
        lines = 2
        for j, value in enumerate(row, 1):
            cell = ws.cell(i, j)
            bg = FILL if j in editable else ("EDF3F8" if i % 2 else WHITE)
            if str(value).startswith("https://"):
                fill(cell, "查原件", bg, BLUE, 10, True)
                cell.hyperlink = value
            else:
                fill(cell, value, bg, NAVY, 10, j == 1)
                lines = max(lines, math.ceil(chars(value) / (widths[j - 1] - 4)))
        ws.row_dimensions[i].height = max(40, 17 * lines + 9)
    if choices:
        c, options = choices
        rules = DataValidation(
            type="list",
            formula1='"' + ",".join(options) + '"',
            allow_blank=True,
        )
        rules.showErrorMessage = True
        rules.error = "请从列表选项里选择，未核实可留空。"
        ws.add_data_validation(rules)
        rules.add(f"{c}4:{c}{len(rows)+3}")
    tables[name] = (rows, set(editable))
    return ws


def load(f):
    return pd.read_csv(
        f, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )


def actions():
    data = [
        (
            "01 范围",
            "方案第6页限定沪深主板非金融A股。组内版本保留创业板和科创板。",
            "先做方案主板表。若三人改用扩展样本，须同步题目、规则与版本。",
        ),
        (
            "02 观察键",
            "方案用证券代码和评分日，模型用主体号和报告年。",
            "保留六位代码和主体号，双键查重。历史行业和状态按当期查。多代码先核上市区间。",
        ),
        (
            "03 年报日期",
            "年报公布日可取得。4月30日当日没有盘前盘后信息。",
            "联调按课堂示例只取严格早于。方案日终含当日另计。晚报和未匹配分列。",
        ),
        (
            "04 首版金额",
            "更正日不能证明首版。已查188个金额，22项差异，10项来自未编合并表。",
            "首版未核不得进正式样本。针对无子公司且未编合并报表的情况另定规则。",
        ),
        (
            "05 事件日",
            "728为库内主体最早候选，可能提示及摘帽再警示不作首次。",
            "核更早的明确实施决定，另存生效日。明德、紫鑫保留冲突，不准拿候选当确认。",
        ),
        (
            "06 满一年窗",
            "方案第7页对第一年已警示者记0并单列。v1.1.1及旧模型从第二窗移出。",
            "两列并行对账，三人确认主口径及第二窗分母。第二窗正例定义保持不变。",
        ),
        (
            "07 随访",
            "数据上界2025-12-30。完整第一窗最晚2024截面，第二窗最晚2023截面。",
            "逐户核历史。无事且随访完整方记0。已知正式退市且此前无警示按方案记0并单列。",
        ),
        (
            "08 时间切分",
            "年报年和评分年相差1年。旧模型已有结果，第二窗相邻组存在标签时间重叠风险。",
            "按评分年讨论。W1训练2015—20、验证2021—22、测试2023—24。W2训练2015—19、验证2021、测试2023，留空2020和2022。已见过结果须披露。",
        ),
        (
            "09 特征",
            "旧模型步骤5将d_ocf_ta计入10项基础组，基础组已有现金流信息。",
            "按方案先同样本7对9。三项变化量只在两年首版可用的相同子样本上另比7、9、12。",
        ),
        (
            "10 单位与分母",
            "库内用上年期末暂代期初。已比对的14组中有5组不相等。",
            "组内规模按百万元取对数。周转率明确使用年初年末均值，上年末代理另标。增长率标注比较数来源。",
        ),
        (
            "11 模型验证",
            "模型现行基准与方案规定的常数、负ROA有差异。",
            "保留方案两基准，其他结果另列。预处理仅在训练集拟合。基础组验证选C后同组对照共用。",
        ),
        (
            "12 发布",
            "字段、标签、剔除、原因与预测要能追到同版。",
            "登记输入提交号、代码提交号、规则版、数据哈希、逐年分母和正例，列清未解决项后签收。",
        ),
    ]
    grid(
        "共同口径",
        "三人讨论用建议，未自动改动任何既有口径。请由小组记录最后决定及其适用版本。",
        [
            "议题",
            "现有差异或限制",
            "建议处理",
            "组内结论与版本",
            "确认人及日期",
        ],
        [20, 48, 59, 30, 23],
        [list(r) + [None, None] for r in data],
        (4, 5),
    )
    cases = load(OUT / "trial.csv")
    base = load(EV / "trial_event_audit.csv")
    ok(cases.case_id.equals(base.case_id), "选案顺序")
    feedback = []
    for q in cases.itertuples():
        feedback.append(
            [
                q.case_id,
                q.symbol,
                q.stock_name,
                q.group,
                q.annual_link or None,
                q.notice_link or None,
                q.ai_comment,
                None,
                None,
                None,
            ]
        )
    grid(
        "公告回执",
        "陈炫烨核查。先查C02、C18及C06—10。C16只用年报作证。浅黄栏请人工填，引用原件页码与日期。",
        [
            "案例",
            "代码",
            "简称",
            "类别",
            "年报",
            "公告",
            "AI 辅助核查提示",
            "复核结果",
            "依据、日期与修正",
            "复核人及日期",
        ],
        [15, 12, 15, 21, 13, 13, 53, 18, 36, 21],
        feedback,
        (8, 9, 10),
        ("H", ["相符", "发现差异", "证据不足", "需共同确认"]),
    )
    tests = [
        [
            "01 输入",
            "试做20行",
            "两套键均唯一，6位代码保留零。时间早于13、同日1、晚6。",
        ],
        [
            "02 事件",
            "试做20行",
            "14行可命中库内候选，6行未命中不得补零。对照事件原码与选案原码。",
        ],
        [
            "03 试算",
            "字段换算",
            "106个有效数，10行九项齐全，2行仅缺周转率，8行不试算。三项变化量及两窗标签为空。",
        ],
        [
            "04 勘误",
            "原模型分数",
            "只换新版事件后30条移出、4条翻正，按窗口计34条，其中测试8条。",
        ],
        [
            "05 晚报",
            "原模型日期",
            "晚报184条，涉及115个公司年，含5条测试。明确分开同日2,567、未匹配43。",
        ],
        [
            "06 多代码",
            "原模型日期",
            "59条预测行涉及多代码同一主体年。旧程序保留第一条的办法只用于重现并定位。",
        ],
        [
            "07 标签",
            "合成边界",
            "分别对照本表的两种第二窗规则。疑点与未知不能进入负类。",
        ],
        [
            "08 正式接入",
            "待共同签认",
            "回传各窗各年总数、唯一键、覆盖、剔除原因、正负类和未知数，登记最晚训练标签可知日。",
        ],
        [
            "09 重跑",
            "待同版数据",
            "两窗训练均有两类且各至少一个随访完整可评价的测试截面。若有一窗不满足，按方案另报覆盖。",
        ],
    ]
    grid(
        "模型回执",
        "林沛成核对。先做01—07，08—09等待同版数据。成功读入20行仍不能据此训练。",
        [
            "检查",
            "核对范围",
            "预期或判断条件",
            "实测与差异",
            "处理结果",
            "核对人及版本",
        ],
        [17, 20, 65, 34, 18, 22],
        [r + [None] * 3 for r in tests],
        (4, 5, 6),
        ("E", ["相符", "有差异", "待定稿", "待补证"]),
    )


def reference():
    rows = [
        [
            "symbol",
            "symbol",
            "证券代码，文本保留6位",
            "和 dt 作为方案主键，保留换码历史。财报侧按当期名录及可用上市区间复核。",
        ],
        [
            "company_id",
            "listed_co_id",
            "主体编号，按文本读取",
            "事件用 InstitutionID 直连 ListedCoID。联调另查主体和 dt 唯一。冲突不得静默去重。",
        ],
        [
            "year / score_date",
            "year / dt",
            "报告年 / 次年4月30日",
            "year 是财年。按 dt 的年份分训练、验证和测试。",
        ],
        [
            "published_on",
            "published_on",
            "IAR_Rept.Annodt",
            "年度报告实际公布日，仍须核实首版金额。timing 分早于、当日、晚于、未匹配。",
        ],
        [
            "reason_code",
            "selected_reason_code",
            "选案所涉记录原码",
            "可能是再警示或退出。请勿当作首次警示原因。",
        ],
        [
            "first_st_reason",
            "candidate_reason_code / candidate_group",
            "不同分支同名异义",
            "陈炫烨表的 first_st_reason 是原码，reason_class 是研究分组。林沛成旧表的 first_st_reason 是分类。分列后再合并。",
        ],
        ["roa", "roa", "净利润 / 年末总资产", "合并净利润，负利润保留。"],
        [
            "op_margin",
            "opm",
            "营业利润 / 营业收入",
            "使用营业收入，不混用营业总收入。",
        ],
        ["leverage", "lev", "年末总负债 / 年末总资产", "以小数保存。"],
        [
            "working_capital",
            "wc_ta",
            "（流动资产 − 流动负债）/ 年末总资产",
            "允许负营运资本。",
        ],
        [
            "turnover",
            "aturn",
            "营业收入 / 期初期末总资产的均值",
            "期初取首版年报年初数。旧程序用上年末的差异要列出。",
        ],
        [
            "growth",
            "rev_growth",
            "营业收入 / 上年营业收入 − 1",
            "试算取首版年报内比较数。上期收入非正或缺失则留空。",
        ],
        [
            "log_assets",
            "size",
            "ln（总资产元 / 1,000,000）",
            "试做源列以元取对数。转换时减去 ln(1,000,000)，已经转换的列不可再减。",
        ],
        [
            "cfo_assets",
            "ocf_ta",
            "经营活动现金流量净额 / 年末总资产",
            "新增现金流项之一。保留有效负值。",
        ],
        [
            "cfo_debt",
            "ocf_td",
            "经营活动现金流量净额 / 年末总负债",
            "新增现金流项之二。保留有效负值。",
        ],
        [
            "未试算",
            "d_roa / d_lev / d_ocf_ta",
            "本年比率 − 上一财年比率",
            "须同一主体、相邻财年且两份首版当时已可得。试做留空。",
        ],
        [
            "y1 / y2",
            "w1_label / w2_label",
            "未来一年 / 满一年",
            "试做留空。正式版另附两窗状态、原因、随访上界、证据和口径版本。",
        ],
        [
            "approved_for_model",
            "approved_for_model",
            "准入标记",
            "20条均为 False。不得将本字段或任何标签、事件日期、事后状态当特征。",
        ],
    ]
    grid(
        "字段对应",
        "对照表从左向右读。财务项统一用合并首版，原始金额单位为元。分母缺失或非正时相应指标留空。",
        ["输入", "联调对应字段", "定义或单位", "需核对"],
        [26, 34, 39, 57],
        rows,
    )
    # 边界期望值手写，另以日期算术检验。只验证规则，不推定真实公司的首次性。
    bounds = [
        [
            "历史已有首次警示，后续再警示",
            "2020-05-10",
            "排除",
            "排除",
            "排除",
            "已不在首次警示风险集",
        ],
        ["评分当日", "2022-04-30", "排除", "排除", "排除", "入组前先查历史"],
        ["次日", "2022-05-01", 1, 0, "排除", "按方案在第二窗单列"],
        ["第一窗末日", "2023-04-30", 1, 0, "排除", "第一窗右端含当天"],
        ["第二窗首日", "2023-05-01", 0, 1, 1, "第二窗左开"],
        ["第二窗末日", "2024-04-30", 0, 1, 1, "第二窗右闭"],
        ["两窗之后", "2024-05-01", 0, 0, 0, "两窗均已随访"],
        ["两窗完整且未发生", "无", 0, 0, 0, "排除早期遗漏后方可判零"],
        [
            "仅有可能实施提示，无法追溯后续",
            "未核",
            "未知",
            "未知",
            "未知",
            "不以可能实施日代替确定公告",
        ],
        [
            "仅第一窗完整且无警示",
            "无可核后续",
            0,
            "未知",
            "未知",
            "第二窗结局未知",
        ],
        [
            "评分前历史缺失",
            "无法追溯",
            "未知",
            "未知",
            "未知",
            "不能确认首次性",
        ],
        [
            "窗内正式退市，退市前无警示且历史可核",
            "无",
            0,
            0,
            0,
            "依方案另记退出数，核实确为正式退市",
        ],
    ]
    for case, day, w1, w2, alt, why in bounds[:7]:
        ok(
            [w1, w2, alt]
            == (
                ["排除"] * 3
                if day <= "2022-04-30"
                else (
                    [1, 0, "排除"]
                    if day <= "2023-04-30"
                    else [0, 1, 1] if day <= "2024-04-30" else [0, 0, 0]
                )
            ),
            case,
        )
    grid(
        "窗口边界",
        "合成验收用例，评分日为2022-04-30。两种第二窗仅比较第一年已警示的处理。未知或排除行的数值标签均留空，原因另记。",
        [
            "情形",
            "首次明确公告日",
            "第一窗",
            "方案第二窗",
            "组内第二窗",
            "说明",
        ],
        [36, 20, 16, 19, 19, 43],
        bounds,
    )
    summ = load(DIFF / "summary.csv")
    rows = [[a[0], a[1]] + list(map(int, a[2:])) for a in summ.values.tolist()]
    grid(
        "时点对账",
        "按旧模型窗口和分组统计。前四种日期状态互斥，后三项可重叠。例外清单见 03_模型对账。单位为预测行。",
        [
            "窗口",
            "分组",
            "总数",
            "早于",
            "当日",
            "晚于",
            "未匹配",
            "多代码主体年",
            "当年名录缺失",
            "事件变化",
        ],
        [15, 13, 12, 12, 12, 12, 13, 19, 19, 15],
        rows,
    )
    tm = load(DIFF / "timing_review.csv")
    bad = tm[(tm.split == "test") & (tm.timing == "晚于")].copy()
    bad["late_days"] = (
        pd.to_datetime(bad.published_on) - pd.to_datetime(bad.dt)
    ).dt.days
    ok(len(bad) == 5 and bad.late_days.min() > 0, "测试晚报")
    grid(
        "晚报测试",
        "按旧程序复现的5条测试记录。请按代码、主体和报告年复核，正式主样本应排除晚报。这里不报告任何新的模型指标。",
        ["窗口", "代码", "主体", "报告年", "评分日", "年报公布日", "迟报天数"],
        [16, 16, 21, 15, 23, 23, 18],
        bad[
            [
                "window",
                "symbol",
                "listed_co_id",
                "year",
                "dt",
                "published_on",
                "late_days",
            ]
        ].values.tolist(),
    )
    dd = load(DIFF / "event_delta_34.csv")
    grid(
        "事件差异",
        "仅替换候选公告日期，沿用旧模型的时间分组及第二窗规则。旧日空白表示原表无候选。34条预测涉及3个主体，与试做案例分开计。",
        [
            "窗口",
            "分组",
            "主体",
            "报告年",
            "代码",
            "评分日",
            "旧候选日",
            "新候选日",
            "旧标签",
            "仅换候选日",
        ],
        [15, 12, 16, 12, 12, 17, 17, 17, 12, 17],
        dd.values.tolist(),
    )


def finish():
    sheet_style(home)
    home.print_title_rows = "1:2"
    for i, w in enumerate([24, 13, 23, 24, 24, 24], 1):
        home.column_dimensions[get_column_letter(i)].width = w

    def banner(i, s, bg, fg=NAVY, h=32, size=11, b=False):
        home.row_dimensions[i].height = h
        span(home, i, 1, 6, s, bg, fg, size, b)

    banner(
        1,
        "ST 预警研究   /   第一周交接确认表     ·     2026.12.13",
        NAVY,
        WHITE,
        47,
        18,
        True,
    )
    banner(
        2,
        "AI 辅助整理（Codex · GPT-6）    /    陈铭超待核    /    仅限获授权组内使用    /    试做材料，不进入训练",
        "E0F3F1",
        TEAL,
        30,
        11,
        True,
    )
    banner(
        3,
        "① 陈铭超先核实试做记录并保留原包。② 陈炫烨、林沛成各另存一份，在各自回执的浅黄色栏中填写。",
        WHITE,
    )
    banner(
        4,
        "③ 三人确认共同口径，登记决定和版本。④ 按同一版样本、标签、特征逐年对数，再决定哪些窗口可建模。",
        "EDF3F8",
    )
    banner(
        5,
        "点击下方表名跳转    /    试做 20 例    ·    库内最早候选 728 个    ·    旧预测按窗口计 61,418 条",
        TEAL,
        WHITE,
        31,
        11,
        True,
    )
    for i, (name, info, count) in enumerate(menus, 6):
        home.row_dimensions[i].height = 46
        bg = WHITE if i % 2 else "EDF3F8"
        link(
            fill(
                home.cell(i, 1),
                name,
                FILL if tables[name][1] else bg,
                BLUE,
                12,
                True,
            ),
            name,
        )
        fill(home.cell(i, 2), f"{count} 项", bg, TEAL, 10, True)
        span(home, i, 3, 6, info, bg, NAVY, 10)
    banner(
        6 + len(menus),
        "来源见《先读我》。确认表不代签、不覆盖原始记录。人工核完后请将署名副本单独交给陈铭超。",
        NAVY,
        WHITE,
        34,
    )
    out = BytesIO()
    book.save(out)
    clone = openpyxl.load_workbook(BytesIO(out.getvalue()))
    count = 0
    for i, (name, (rows, editable)) in enumerate(tables.items(), 6):
        ws = clone[name]
        ok(ws.max_row == 3 + len(rows), name)
        ok(
            clone.worksheets[0].cell(i, 1).hyperlink.location
            == f"'{name}'!A1",
            name + "跳转",
        )
        ok(ws.cell(1, 1).hyperlink.location == "'交接顺序'!A1", name + "返回")
        for r, row in enumerate(rows, 4):
            for j, v in enumerate(row, 1):
                c = ws.cell(r, j)
                if str(v).startswith("https://"):
                    ok(c.hyperlink.target == v, name + "原件")
                else:
                    ok(c.value == (None if v == "" else v), f"{name} {r} {j}")
                if j in editable:
                    ok(c.value is None, "回执非空")
                    count += 1
    ok(
        count == 111
        and all(c.data_type != "f" for ws in clone for row in ws for c in row),
        "回执或公式",
    )
    DEST.write_bytes(out.getvalue())
    print("确认表已读回", clone.sheetnames, "留空", count)


if __name__ == "__main__":
    actions()
    reference()
    finish()
