"""抽出财报三表的建模精简版（parquet）。

原始包为 CSMAR 全量导出（935MB，单表 72—154 列），无法进入 Git。
本脚本按研究设计抽取：
  - 报表类型 Typrep == 'A'（合并报表，剔除母公司报表）
  - 会计年度 Accper 以 12-31 结尾（仅年报，配合 Dt=次年4月30日 的保守口径）
  - 年度 2012—2025（2012 作为 2013 的同比基期）
  - 仅保留建模所需科目

输出 data/processed/*.parquet，列名统一为英文小写下划线。
"""

import os
import sys

import pandas as pd
import python_calamine as pc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "processed")
YEAR_MIN, YEAR_MAX = 2012, 2025

KEY_COLS = ["证券代码", "证券简称", "统计截止日期", "报表类型", "是否发生差错更正", "差错更正披露日期"]
KEY_RENAME = {
    "证券代码": "stkcd",
    "证券简称": "short_name",
    "统计截止日期": "accper",
    "报表类型": "typrep",
    "是否发生差错更正": "if_correct",
    "差错更正披露日期": "declare_date",
}

# 中文科目名 -> 英文列名
BS_MAP = {
    "货币资金": "cash",
    "交易性金融资产": "trading_assets",
    "应收票据净额": "notes_receivable",
    "应收账款净额": "accounts_receivable",
    "应收款项融资": "receivable_financing",
    "预付款项净额": "prepayments",
    "其他应收款净额": "other_receivables",
    "存货净额": "inventory",
    "合同资产": "contract_assets",
    "一年内到期的非流动资产": "noncurrent_assets_due_1y",
    "其他流动资产": "other_current_assets",
    "流动资产合计": "total_current_assets",
    "长期股权投资净额": "long_term_equity_invest",
    "固定资产净额": "fixed_assets_net",
    "在建工程净额": "construction_in_progress",
    "无形资产净额": "intangible_assets",
    "商誉净额": "goodwill",
    "长期待摊费用": "long_term_deferred_exp",
    "递延所得税资产": "deferred_tax_assets",
    "其他非流动资产": "other_noncurrent_assets",
    "非流动资产合计": "total_noncurrent_assets",
    "资产总计": "total_assets",
    "短期借款": "short_term_loans",
    "应付票据": "notes_payable",
    "应付账款": "accounts_payable",
    "预收款项": "advance_receipts",
    "合同负债": "contract_liabilities",
    "应付职工薪酬": "employee_payable",
    "应交税费": "tax_payable",
    "其他应付款": "other_payables",
    "一年内到期的非流动负债": "noncurrent_liab_due_1y",
    "其他流动负债": "other_current_liabilities",
    "流动负债合计": "total_current_liabilities",
    "长期借款": "long_term_loans",
    "应付债券": "bonds_payable",
    "租赁负债": "lease_liabilities",
    "长期应付款": "long_term_payables",
    "长期负债合计": "total_long_term_liabilities",
    "预计负债": "provisions",
    "递延所得税负债": "deferred_tax_liabilities",
    "非流动负债合计": "total_noncurrent_liabilities",
    "负债合计": "total_liabilities",
    "实收资本(或股本)": "paid_in_capital",
    "资本公积": "capital_reserve",
    "盈余公积": "surplus_reserve",
    "未分配利润": "retained_earnings",
    "归属于母公司所有者权益合计": "equity_parent",
    "少数股东权益": "minority_interest",
    "所有者权益合计": "total_equity",
}

IS_MAP = {
    "营业总收入": "total_revenue",
    "营业收入": "revenue",
    "营业成本": "cost_of_sales",
    "税金及附加": "taxes_surcharges",
    "销售费用": "selling_expense",
    "管理费用": "admin_expense",
    "研发费用": "rd_expense",
    "财务费用": "finance_expense",
    "资产减值损失": "asset_impairment",
    "信用减值损失": "credit_impairment",
    "投资收益": "investment_income",
    "营业利润": "operating_profit",
    "加：营业外收入": "nonoperating_income",
    "减：营业外支出": "nonoperating_expense",
    "利润总额": "pretax_profit",
    "减：所得税费用": "income_tax",
    "净利润": "net_profit",
    "持续经营净利润": "net_profit_continuing",
    "归属于母公司所有者的净利润": "net_profit_parent",
    "少数股东损益": "minority_profit",
    "基本每股收益": "eps_basic",
    "综合收益总额": "total_comprehensive_income",
}

CF_MAP = {
    "销售商品、提供劳务收到的现金": "cash_from_sales",
    "收到的税费返还": "tax_refund",
    "经营活动现金流入小计": "cfo_inflow",
    "购买商品、接受劳务支付的现金": "cash_paid_for_goods",
    "支付给职工以及为职工支付的现金": "cash_paid_to_employees",
    "支付的各项税费": "cash_paid_for_taxes",
    "经营活动现金流出小计": "cfo_outflow",
    "经营活动产生的现金流量净额": "cfo_net",
    "购建固定资产、无形资产和其他长期资产支付的现金": "capex_cash",
    "投资活动产生的现金流量净额": "cfi_net",
    "筹资活动产生的现金流量净额": "cff_net",
    "吸收投资收到的现金": "cash_from_investors",
    "取得借款收到的现金": "cash_from_borrowings",
    "偿还债务支付的现金": "cash_repay_debt",
    "分配股利、利润或偿付利息支付的现金": "cash_dividends_interest",
    "现金及现金等价物净增加额": "cash_net_increase",
    "期末现金及现金等价物余额": "cash_end_balance",
}

TASKS = [
    (
        "资产负债表170910797(仅供中山大学使用)/FS_Combas.xlsx",
        "fs_combas_annual.parquet",
        BS_MAP,
    ),
    (
        "利润表170426554(仅供中山大学使用)/FS_Comins.xlsx",
        "fs_comins_annual.parquet",
        IS_MAP,
    ),
    (
        "现金流量表(直接法)170340357(仅供中山大学使用)/FS_Comscfd.xlsx",
        "fs_comscfd_annual.parquet",
        CF_MAP,
    ),
]


def _resolve_src(src):
    """定位原始 CSMAR 包。

    原始包体积过大不入库，可能放在仓库根目录，也可能放在仓库上一级目录
    （例如 Desktop/ST预警小组作业/ 下）。依次在这两处查找，都找不到再报错。
    """
    for base in (ROOT, os.path.dirname(ROOT)):
        cand = os.path.join(base, src)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        f"找不到原始包：{src}\n已查找：{ROOT}\n        {os.path.dirname(ROOT)}"
    )


def extract(src, dst, mapping):
    path = _resolve_src(src)
    sheet = pc.load_workbook(path).get_sheet_by_index(0)
    rows = sheet.iter_rows()

    header_en = next(rows)
    header_cn = next(rows)
    next(rows)  # 单位行

    idx_key = {}
    for name in KEY_COLS:
        if name in header_cn:
            idx_key[name] = header_cn.index(name)
    idx_item = {}
    for name in mapping:
        if name in header_cn:
            idx_item[name] = header_cn.index(name)
        else:
            print(f"  [警告] 缺少科目: {name}")

    cols = list(idx_key.items()) + list(idx_item.items())
    out_cols = [KEY_RENAME[k] for k, _ in idx_key.items()] + [
        mapping[k] for k in idx_item
    ]
    positions = [i for _, i in cols]

    data = []
    total = kept = 0
    for r in rows:
        total += 1
        try:
            typrep = r[idx_key["报表类型"]]
            accper = str(r[idx_key["统计截止日期"]])
        except (IndexError, KeyError):
            continue
        if typrep != "A" or not accper.endswith("-12-31"):
            continue
        year = int(accper[:4])
        if year < YEAR_MIN or year > YEAR_MAX:
            continue
        data.append([r[i] for i in positions])
        kept += 1

    df = pd.DataFrame(data, columns=out_cols)
    for c in ["stkcd", "accper", "typrep", "if_correct", "declare_date", "short_name"]:
        if c in df:
            df[c] = df[c].astype("string")
    for c in df.columns:
        if c not in ["stkcd", "short_name", "accper", "typrep", "if_correct", "declare_date"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, dst)
    df.to_parquet(out_path, index=False, compression="zstd")
    size = os.path.getsize(out_path) / 1024 / 1024
    print(
        f"{dst}: 读取 {total} 行 -> 保留 {kept} 行, {df.shape[1]} 列, "
        f"{size:.1f} MB, 年度 {df['accper'].str[:4].min()}—{df['accper'].str[:4].max()}"
    )
    return df


if __name__ == "__main__":
    for src, dst, mapping in TASKS:
        print(f"处理 {src} ...")
        try:
            extract(src, dst, mapping)
        except Exception as exc:  # noqa: BLE001
            print(f"  失败: {exc}", file=sys.stderr)
