"""【AI 辅助生成｜Codex · GPT-6】06 中文工作簿，逐列保留 CSV 字段名和原件链接。"""

from datetime import datetime
from io import BytesIO
import math
import re
from unicodedata import east_asian_width
import openpyxl
import xlsxwriter
from common import SUMMARY, check, summary

# 原始列顺序与机器可读 CSV 一致，显示行提供中文解释，英文键写在批注内。
SHEETS = {
    "01_dates": (
        "三表披露",
        "按报告财年。三表交集共 57,830 行，此处尚未按板块、行业、评分年份筛选。",
        "财年 交集 早于 同日 晚于 无公布日",
    ),
    "01_model_dates": (
        "预测时点",
        "按窗口、数据分组和评分年计。末两项和披露时点可重叠。",
        "窗口 分组 评分年 预测记录 早于 同日 晚于 无公布日 多代码 缺当年名录",
    ),
    "01_source_rows": (
        "差异定位",
        "筛选“测试”和“晚于”定位 5 条。预测从第 2 行计，三表从第 1 行计，其余按工作表行号。",
        "窗口 分组 评分年 预测行 资产表行 利润表行 现金流行 年报信息行 名录行 相差天数 披露时点 多代码 缺当年名录",
    ),
    "02_coverage": (
        "首版覆盖",
        "核查底表为分母。已核原报须为最早可查、合并口径且严格早于评分日。",
        "财年 评分年 底表 有原件 尚未核 未编合并 金额有异 合并同额 早于 早于且有更正标志 已核原报 原报同额且早于",
    ),
    "02_reports": (
        "年报总数",
        "按独立报告计，包含 2 份在底表外的前期报告。",
        "财年 报告数 最早全文 合并口径 金额有异 合并同额 早于 已核原报 合并同额且早于",
    ),
    "02_doc_evidence": (
        "年报来源",
        "最早以冻结的巨潮分类检索范围为限。证券代码和公告编号按文本保存。",
        "案例 时期 证券代码 财年 公告编号 索引日 全文版本数 后续版本编号 同日依据 原件 核对项 最早全文 合并报表 差异数 早于 已核原报",
    ),
    "02_anomalies": (
        "金额例外",
        "每行一个核对项目，含 24 项差异、16 项未编合并表。同一报告可出现多行。",
        "案例 财年 公告编号 金额字段 原件页 原试做已查 结果 评分后有更正 原件",
    ),
    "03_flow": (
        "逐年筛选",
        "年度内按步骤依次扣减。不适用为保留数的子集。年度为报告财年。",
        "财年 步骤 筛选条件 进入数 本步剔除 剩余数 不适用",
    ),
    "03_links": (
        "连接检查",
        "公司及市场资料以第 3 步后 45,379 行为左侧。其余连接以资产表为左侧。",
        "连接项 连接键 关系 左侧 右侧 连接后 匹配数 左侧未配 右侧未配 匹配率 原值未变",
    ),
    "03_overlap": (
        "重叠原因",
        "以全部 57,831 行逐项判定，不适用的条件不记失败。各项失败可重叠。",
        "财年 起点 总剔除 多因剔除 区间外 三表不全 名录不全 主板条件未过 市场不一致 退市冲突 上市期间不符 行业未过 年末非正常",
    ),
    "03_panel": (
        "底表复核",
        "历史板块待补交叉证据。保留后来退市的早年记录。两个组合键分别唯一。",
        "财年 底表 早于 同日 晚于 无公布日 市场缺证 期后上市 后来退市 主体多码 代码多主体 代码多期 主体年度重复 已核原报 原报同额且早于",
    ),
    "04_counts": (
        "两窗分母",
        "三种口径不可相加。两套待核数尚未逐户验明首次性或随访。候选不能作为正式正例。",
        "口径 窗口 财年 评分年 底表 达时点 随访期短 暂扣 方案待核 首年候选 组内待核 窗内候选 未见候选待核 退出待核 已核无警示退出 正式标签",
    ),
    "04_flags": (
        "历史疑点",
        "各项可重叠。退出证据按公司年度计，合计 44 行来自 5 次退出。",
        "财年 评分年 底表 评分日及以前已有候选 补史更早 历史歧义 日期疑点 退出冲突 暂扣 已核排除 未知 有退出原件",
    ),
    "04_cases": (
        "二十例",
        "位置依据库内候选，须与原件及批注合读。C07、C18 的备选日详见公告证据。",
        "案例 评分日 事项 库内位置 原件公布日 所列生效日 待核原因 第一窗 方案第二窗 组内第二窗 核查注记 公告 年报",
    ),
    "04_documents": (
        "公告证据",
        "64 份原件。生效日有疑时，同时核对备选日、原文与核查注记。空白表示未列或不适用。",
        "案例 公告编号 文件类型 公布日 所列生效日 生效日冲突 备选日 库内年份冲突 退出决定日 核查页 年报警示检索页 原件",
    ),
    "04_groups": (
        "主库分组",
        "计主库最早候选的主体数。补充史更早时，不能直接沿用主库原因分类。",
        "组内分类 补充更早 主体数",
    ),
    "04_links": (
        "警示连接",
        "按主体匹配。左侧行数是底表公司年度数，右侧按去重主体计。",
        "历史来源 底表行数 底表主体 右侧主体 匹配行数 未配行数 匹配主体 右侧独有 行匹配率",
    ),
    "04_tests": (
        "窗口边界",
        "交接表 12 项边界与新增 6 项测试。情形均为规则试验，不能当作真实公司标签。",
        "情形 评分日 事件日 历史完整 随访至 无警示退出日 冲突 第一窗 方案第二窗 组内第二窗 通过",
    ),
    "05_fields": (
        "变量定义",
        "金额以元读入，规模换算为百万元后取自然对数。比率用小数，分母非正或缺失留空。",
        "对接字段 试做字段 指标 计算口径 指标组 单位",
    ),
    "05_checks": (
        "交接复算",
        "20 例的 9 项指标，对照原试做与交接版本。试做规模先换算至同一单位。",
        "字段 对照版本 行数 有效 负值 缺失 最大绝对差 空位不同",
    ),
    "05_cases": (
        "相邻财年",
        "每份报告一行。两期均通过时点与合并检查可算差分，另核当期完整指标。",
        "案例 财年 时期 试算资格 比较列标题 有效项 七项全 九项全 已配上期 可算差分 配对说明",
    ),
    "05_panel": (
        "特征覆盖",
        "同键比较先保留缺失，再单列完整度。通过两窗初筛的行数独立计算。",
        "财年 底表 早于 库内近似九项全 取得原件 已核原报 原报同额且早于 至少一项基础 七项全 两现金流齐 九项全 已配上期 可算差分 差分可算且两期在表 十二项全 九项全暂扣 第一窗待查 第一窗候选 第二窗待查 第二窗候选 准入数",
    ),
    "05_reasons": (
        "缺失归因",
        "四个范围存在重叠。请固定范围及字段后核对原因计数之和与分母。",
        "范围 字段 有效或缺失原因 数量 分母",
    ),
}
# 以字段名明确文本、数值和类别的显示方式。
TRANSLATE = {
    "split": {"test": "测试", "train": "训练", "valid": "验证"},
    "window": {"W1": "未来一年", "W2": "满一年", "1": "未来一年", "2": "满一年"},
    "role": {
        "annual": "当期年报",
        "previous": "前期年报",
        "notice": "公告",
        "earlier": "更早公告",
        "removal": "撤销",
        "possible": "可能提示",
    },
    "step": {
        "inc": "利润表",
        "cf": "现金流量表",
        "dates": "公布日",
        "roster": "名录",
        "company": "公司文件",
        "market": "市场",
        "lag": "前期",
    },
    "variable": {
        "total_assets": "总资产",
        "total_liabilities": "负债合计",
        "net_profit": "净利润",
        "cfo_net": "经营现金流量净额",
        "revenue": "营业收入",
        "total_current_assets": "流动资产",
        "total_current_liabilities": "流动负债",
        "operating_profit": "营业利润",
    },
}
PINNED = {"symbol", "doc_id", "revision_ids", "pages", "hit_pages", "window1", "plan2", "team2"}


def show(k, v):
    if not v:
        return None
    if v in ("True", "False"):
        return "是" if v == "True" else "否"
    if k in TRANSLATE and v in TRANSLATE[k]:
        return TRANSLATE[k][v]
    if k in PINNED:
        return v
    if k in ("match_rate", "rate", "max_abs_diff"):
        return float(v)
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    return v


def length(v):
    return sum(2 if east_asian_width(c) in ["W", "F"] else 1 for c in str(v))


def safe_url(v):
    if isinstance(v, str) and v.startswith("https://"):
        check(
            bool(
                re.fullmatch(
                    r"https://static\.cninfo\.com\.cn/finalpage/[0-9-]+/[0-9]+\.(?:PDF|pdf)(?:#page=\d+)?",
                    v,
                )
            ),
            "非预期链接",
        )
        return True
    return False


def produce():
    check({f.stem for f in SUMMARY.glob("*.csv")} == set(SHEETS), "工作簿清单变化")
    buf = BytesIO()
    book = xlsxwriter.Workbook(
        buf, {"in_memory": True, "strings_to_urls": False, "strings_to_formulas": False}
    )
    book.set_properties(
        dict(
            title="首次风险警示 · 第一阶段核查",
            author="陈铭超 · AI 辅助生成",
            created=datetime(2026, 12, 14),
        )
    )
    ink = "#18334D"
    blue = "#235779"
    teal = "#08776F"
    slate = "#48627A"
    mist = "#ECF4F8"
    rust = "#A2401A"

    def style(**kwargs):
        return book.add_format(
            dict(
                {
                    "font_name": "微软雅黑",
                    "font_size": 10,
                    "valign": "vcenter",
                    "font_color": ink,
                },
                **kwargs,
            )
        )

    banner = style(font_color="white", bg_color=ink, bold=True, font_size=16, indent=1)
    caption = style(bg_color=mist, font_color=slate, text_wrap=True, indent=1)
    bar = style(bg_color=teal, font_color="white", bold=True, indent=1)
    entry = style(bg_color="#E0F1EE", font_color=teal, align="center", bold=True, underline=1)
    column = style(font_color="white", bold=True, bg_color=blue, align="center", text_wrap=True)
    normal = style(align="center", bg_color="#F3F7FA", num_format="#,##0")
    plain = style(align="center", bg_color="#F3F7FA")
    accent = style(align="center", bg_color="#FFF1E8", font_color=rust, bold=True)
    link = style(align="center", font_color=blue, underline=1)
    intro = book.add_worksheet("核查导航")
    intro.hide_gridlines(2)
    intro.set_zoom(90)
    intro.set_tab_color(ink)
    intro.set_column(0, 9, 13.2)
    intro.set_paper(9)
    intro.fit_to_pages(1, 1)
    intro.center_horizontally()
    intro.set_margins(0.28, 0.28, 0.42, 0.45)
    intro.merge_range("A1:J1", "财报指标与首次风险警示   /   第一阶段核查", banner)
    intro.set_row(0, 39)
    intro.merge_range(
        "A2:J2",
        "陈铭超   ·   2026 年 12 月 14 日   ·   AI 辅助生成   /   个人核查与试算，三方验收待完成",
        caption,
    )
    intro.set_row(1, 25)
    panels = summary("05_panel")
    keys = ["rows", "strict_time", "eligible_pdf", "ready9", "approved_for_model"]
    totals = [int(panels[k].astype(int).sum()) for k in keys]
    check(totals == [28001, 26181, 23, 17, 0], "总览基准变动")
    numstyles = [
        style(
            font_color=c,
            bg_color=b,
            font_size=19,
            bold=True,
            align="center",
            num_format="#,##0",
        )
        for c, b in [(ink, mist), (teal, "#E0F1EE"), (rust, "#FFF1E8")]
    ]
    for j, (name, n) in enumerate(
        zip(["核查底表", "严格早于评分日", "已核合并原报", "九项齐全", "正式准入"], totals)
    ):
        intro.merge_range(3, j * 2, 3, j * 2 + 1, name, column)
        intro.merge_range(4, j * 2, 4, j * 2 + 1, n, numstyles[[0, 0, 1, 1, 2][j]])
    intro.set_row(2, 7)
    intro.set_row(3, 24)
    intro.set_row(4, 36)
    intro.merge_range(
        "A6:J6",
        "时间通过后仍须核对首版、当时板块、首次警示史和个体结局。未知保留空值，不能据候选数计算事件率。",
        caption,
    )
    intro.set_row(5, 28)
    intro.merge_range("A8:J8", "01   严格早于评分日   /   两窗待查范围", bar)
    intro.set_row(7, 25)
    for j, name in enumerate(["预测窗口", "方案待核", "组内待核", "首年候选", "窗内候选"]):
        intro.merge_range(8, j * 2, 8, j * 2 + 1, name, column)
    intro.set_row(8, 21)
    cnt = summary("04_counts")
    for i, label in enumerate(["未来一年", "满一年"]):
        view = cnt[(cnt.scope == "严格早于") & (cnt.window == str(i + 1))]
        nums = [
            int(view[f].astype(int).sum())
            for f in ["plan_pool", "team_pool", "first_year", "candidates"]
        ]
        check(nums == [[19459, 19459, 274, 274], [17386, 17139, 247, 290]][i], "窗口核对")
        for j, value in enumerate([label] + nums):
            intro.merge_range(
                9 + i, j * 2, 9 + i, j * 2 + 1, value, normal if i == 0 or j != 3 else accent
            )
        intro.set_row(9 + i, 24)
    intro.merge_range(
        "A12:J12",
        "第二窗的 247 条首年候选按方案保留，按组内版本暂扣。第一窗与第二窗的时间覆盖相差一年。",
        caption,
    )
    intro.set_row(11, 24)
    intro.merge_range("A14:J14", "02   既有预测   /   5 条测试记录的年报公布晚于评分日", bar)
    intro.set_row(13, 25)
    for j, name in enumerate(["窗口", "评分年", "预测文件行", "年报信息行", "晚报天数"]):
        intro.merge_range(14, j * 2, 14, j * 2 + 1, name, column)
    intro.set_row(14, 22)
    loc = summary("01_source_rows")
    rows = loc[(loc.split == "test") & (loc.timing == "晚于")].sort_values(
        ["window", "score_year"]
    )
    check(len(rows) == 5, "测试例数")
    for i, r in enumerate(rows.itertuples()):
        for j, k in enumerate(["window", "score_year", "pred_row", "dates_row", "gap_days"]):
            intro.merge_range(
                15 + i,
                j * 2,
                15 + i,
                j * 2 + 1,
                show(k, getattr(r, k)),
                accent if j == 4 else plain,
            )
        intro.set_row(15 + i, 21)
    intro.merge_range(
        "A22:J22",
        "03   点击工作表名称查看依据   /   表头批注对应原字段，蓝色下划线可打开原件",
        bar,
    )
    intro.set_row(21, 26)
    table_names = [a[0] for a in SHEETS.values()]
    for i, group in enumerate(["披露核对", "首版证据", "样本筛选", "警示与两窗", "财务特征"]):
        intro.merge_range(22, 2 * i, 22, 2 * i + 1, group, column)
        names = [spec[0] for key, spec in SHEETS.items() if int(key[:2]) == i + 1]
        for j, name in enumerate(names):
            intro.merge_range(23 + j, i * 2, 23 + j, i * 2 + 1, "", entry)
            intro.write_url(23 + j, i * 2, "internal:'" + name + "'!A1", entry, name)
            intro.set_row(23 + j, 23)
    intro.set_row(22, 24)
    intro.merge_range(
        "A32:J32",
        "来源   /   国泰安项目固定输入、巨潮资讯网公告及年报、组内事件表与预测表。方法、版本及权限请阅同包说明。",
        caption,
    )
    intro.set_row(31, 32)
    intro.print_area("A1:J32")
    formats = {}

    def cell_fmt(kind, odd):
        key = (kind, odd)
        if key not in formats:
            spec = dict(bg_color=["#FFFFFF", "#F0F6F9"][odd], bottom=1, bottom_color="#E3EBEF")
            if kind in ("text", "long"):
                spec.update(text_wrap=True, align="left", indent=1)
            else:
                spec.update(align="center")
            if kind == "number":
                spec["num_format"] = "#,##0"
            if kind == "percent":
                spec["num_format"] = "0.0000%"
            if kind == "tiny":
                spec["num_format"] = "0.00E+00"
            if kind == "flag":
                spec.update(font_color=rust, bg_color="#FFF1E8", bold=True)
            formats[key] = style(**spec)
        return formats[key]

    for name, (title, note, headers) in SHEETS.items():
        frame = summary(name)
        sh = book.add_worksheet(title)
        sh.hide_gridlines(2)
        sh.set_zoom(85)
        sh.set_tab_color(
            ["#2D6794", "#08776F", "#446777", "#AC5B28", "#5462A4"][int(name[:2]) - 1]
        )
        sh.set_landscape()
        # 宽表改为 A3 横向，避免大量字段挤入 A4。
        sh.set_paper(8 if len(frame.columns) >= 12 else 9)
        sh.fit_to_pages(1, 0)
        sh.repeat_rows(0, 3)
        sh.set_margins(0.3, 0.3, 0.45, 0.5)
        sh.set_footer("&L陈铭超  ·  AI 辅助核算  /  " + name + "&R&P / &N")
        headers = headers.split()
        nc = len(headers)
        check(nc == len(frame.columns), title + " 表头")
        end = max(nc - 1, 5)
        sh.set_row(0, 34)
        sh.write_url("A1", "internal:'核查导航'!A1", entry, "返回导航")
        sh.merge_range(0, 1, 0, end, title + "    /    " + str(len(frame)) + " 行", banner)
        sh.merge_range(1, 0, 1, max(5, min(end, 8)), note, caption)
        sh.set_row(1, 34)
        sh.merge_range(
            2,
            0,
            2,
            max(5, min(end, 8)),
            name + ".csv     ·     2026-12-14     ·     AI 辅助核算",
            caption,
        )
        sh.set_row(2, 20)
        sh.set_row(3, 44 if nc >= 12 else 35)
        sh.freeze_panes(4, 2 if nc > 7 else 1)
        sh.autofilter(3, 0, 3 + len(frame), nc - 1)
        widths = []
        for j, (k, h) in enumerate(zip(frame, headers)):
            w = max(
                ([min(length(h) + 5, 16), 11 if j else 15] if nc >= 12 else [length(h) + 5, 14])
                + [
                    length(show(k, x)) + 4
                    for x in frame[k].unique()
                    if x and not x.startswith("https://")
                ]
            )
            w = min(w, 58 if k in ["note", "formula"] else 36)
            if k == "max_abs_diff":
                w = 20
            sh.set_column(j, j, w)
            widths.append(w)
            sh.write(3, j, h, column)
            sh.write_comment(3, j, k, {"author": "字段"})
        for i, row in enumerate(frame.itertuples(index=False, name=None), 4):
            lines = 1
            for j, (k, v) in enumerate(zip(frame, row)):
                val = show(k, v)
                if safe_url(val):
                    sh.write_url(i, j, val, link, "查看原件")
                    continue
                kind = "code"
                if k in ("rate", "match_rate"):
                    kind = "percent"
                elif k == "max_abs_diff":
                    kind = "tiny"
                elif (
                    isinstance(val, int)
                    and k not in ("year", "score_year", "step", "page")
                    and not k.endswith("_row")
                ):
                    kind = "number"
                elif isinstance(val, str) and length(val) > 15:
                    kind = "text"
                if (val in ["晚于", "迟报", "日期冲突", "未知", "未匹配"]) or (
                    k in ("effect_disputed", "db_year_disputed") and v == "True"
                ):
                    kind = "flag"
                if isinstance(val, str):
                    lines = max(lines, math.ceil(length(val) / (widths[j] - 4)))
                sh.write(i, j, val, cell_fmt(kind, i % 2))
            sh.set_row(i, 21 if lines == 1 else lines * 17 + 8)
    book.close()
    data = buf.getvalue()
    verify(data, table_names)
    return data


def verify(data, names):
    doc = openpyxl.load_workbook(BytesIO(data), data_only=False)
    check(doc.sheetnames == ["核查导航"] + names, "工作表清单")
    home = doc.worksheets[0]
    check(
        {c.hyperlink.location for row in home for c in row if c.hyperlink}
        == {"'" + n + "'!A1" for n in names},
        "目录跳转",
    )
    check(
        [home.cell(5, j).value for j in [1, 3, 5, 7, 9]] == [28001, 26181, 23, 17, 0],
        "导航计数",
    )
    n = 0
    for file, (name, _, headers) in SHEETS.items():
        view = doc[name]
        df = summary(file)
        check(
            view.max_row == 4 + len(df) and view["A1"].hyperlink.location == "'核查导航'!A1",
            "工作表范围",
        )
        for j, k in enumerate(df):
            h = view.cell(4, j + 1)
            check(h.value == headers.split()[j] and h.comment.text == k, "表头读回")
        for i, row in enumerate(df.itertuples(index=False, name=None), 5):
            for j, (k, v) in enumerate(zip(df, row), 1):
                c = view.cell(i, j)
                expected = show(k, v)
                check(c.data_type != "f", "不应含公式")
                if safe_url(expected):
                    url = c.hyperlink.target + (
                        "#" + c.hyperlink.location if c.hyperlink.location else ""
                    )
                    check(url == expected, "原件跳转")
                elif isinstance(expected, float):
                    check(math.isclose(c.value, expected, rel_tol=1e-14, abs_tol=0), "数值读回")
                else:
                    check(c.value == expected, f"{name} {c.coordinate} 读回不一致")
                n += 1
    doc.close()
    print("工作簿逐单元格回读", n)


if __name__ == "__main__":
    produce()
