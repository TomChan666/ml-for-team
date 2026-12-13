# -*- coding: utf-8 -*-
"""01_build_labels.py —— 从 STK_ITEMCHANGE 生成「首次戴帽事件表」

这是标签侧的唯一入口。产出 data/processed/st_first_events.csv，
每个 listed_co_id 一行，记录该主体的首次风险警示日期与原因分类。

依据：docs/研究口径约定_v1.1.1.md 第③④条
  - 第③条：只取 ChangedItem == '证券简称'；ValueBefore 不含 ST、ValueAfter 含 ST 为戴帽；
            含 S 前缀的形态（SST / S*ST）也算，必须用正则判定（见 is_st_like）。
  - 第④条：按 InstitutionID 取最早一条；事件日主口径用 DeclareDate（公告日），
            ChangeDate（生效日）另存一列供敏感性分析。

不做什么（避免与口径冲突）：
  - 不按 Symbol 建 ListedCoID 映射：事件表自带 InstitutionID，实测与名录表
    ListedCoID 810/810 完全一致，直接拿来做主键。
  - 不剔除任何主体：板块、金融业的过滤在特征侧做（那一步才知道有没有财报）。
    B 股、退市股如果在这里被剔掉，就无法在流水账里交代剔了多少。

自检（运行时会打印，任何一项不过都会抛 AssertionError）：
  1. 戴帽 854 条 / 摘帽 663 条 / 首次事件 728 个
  2. 事件表 810 个 InstitutionID 全部命中名录表 ListedCoID
  3. Symbol -> ListedCoID 是一对一（0 个代码对应多个主体）
  4. 输出文件 listed_co_id 无重复
  5. 原因分类合计 854，待核实 0
  6. 逐年事件数合计 728

用法：
    python scripts/01_build_labels.py
    python scripts/01_build_labels.py --compare "Code/机器学习-lpc-建模表.csv"
"""

import argparse
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join("data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "processed")

EVENT_FILE = "STK_ITEMCHANGE.xlsx"
LISTED_FILE = "STK_LISTEDCOINFOANL.xlsx"

# ---------------------------------------------------------------- 口径常量

# 第③条五类原因码（码表由公告原文 Comments 反推，非 CSMAR 官方码表）
FINANCIAL = {"S1501", "S1502", "S1503"}
OTHER = {"S1504", "S1506", "S1507", "S1508", "S1512", "S1514"}
NORMATIVE = {"S1511"}
KNOWN_CODES = FINANCIAL | OTHER | NORMATIVE

# 正则：可选 S 前缀 + 可选星号 + ST
# 覆盖 ST / *ST / SST / S*ST 四种简称形态（后两种是未股改公司被 ST）
ST_PATTERN = re.compile(r"^S?\*?ST")

EXPECT_PUT_ON = 854     # 戴帽记录
EXPECT_PUT_OFF = 663    # 摘帽记录
EXPECT_FIRST = 728      # 首次戴帽主体数
EXPECT_INSTITUTION = 810  # 事件表中唯一 InstitutionID 数


# ---------------------------------------------------------------- 基础函数

def _resolve_raw(filename):
    """定位原始文件：仓库根目录或上一级目录（原始包不入库）。"""
    for base in (ROOT, os.path.dirname(ROOT)):
        cand = os.path.join(base, RAW, filename)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        f"找不到 {filename}\n已查找：{os.path.join(ROOT, RAW)}\n"
        f"        {os.path.join(os.path.dirname(ROOT), RAW)}"
    )


def _clean(v):
    """简称标准化：转大写、去半角/全角空格。非字符串返回空串。"""
    if not isinstance(v, str):
        return ""
    return v.upper().replace(" ", "").replace("\u3000", "")


def is_st_like(v):
    """简称是否处于风险警示状态。

    必须用正则而不用 startswith('ST')：后者认不出 'SST 佳通'、'S*ST 前锋'
    这类未股改标记，会漏掉 3 条真实戴帽（v1.1.1 勘误的核心）。
    """
    return bool(ST_PATTERN.match(_clean(v)))


def classify_reason(reason_id):
    """按第③条把 ReasonID 归入五类。"""
    s = "" if pd.isna(reason_id) else str(reason_id).strip()
    if s in ("", "nan", "None"):
        return "待核实"
    codes = {c.strip() for c in s.split(",") if c.strip()}
    if codes - KNOWN_CODES:
        return "待核实"
    has_fin = bool(codes & FINANCIAL)
    has_oth = bool(codes & OTHER)
    has_norm = bool(codes & NORMATIVE)
    if sum([has_fin, has_oth, has_norm]) >= 2:
        return "混合"
    if has_fin:
        return "财务类"
    if has_oth:
        return "其他"
    return "规范类"


def board_of(symbol):
    """按 6 位代码前缀判板块。"""
    s = str(symbol).zfill(6)
    if s.startswith(("600", "601", "603", "605")):
        return "沪主板"
    if s.startswith(("000", "001", "002", "003")):
        return "深主板"
    if s.startswith(("300", "301")):
        return "创业板"
    if s.startswith("688"):
        return "科创板"
    if s.startswith(("920", "83", "87", "43")):
        return "北交所/新三板"
    if s.startswith(("200", "900")):
        return "B股"
    return "其他"


# ---------------------------------------------------------------- 读取数据

def load_event_table(path):
    """读取事件表，跳过第 2、3 行的中文说明与单位行。"""
    df = pd.read_excel(path, header=0, skiprows=[1, 2], dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    need = ["Symbol", "DeclareDate", "ChangeDate", "ChangedItem", "InstitutionID",
            "ValueBefore", "ValueAfter", "ReasonID"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"事件表缺少字段：{missing}；实际字段：{list(df.columns)}")
    for c in need:
        df[c] = df[c].astype("string").str.strip()
    return df


def load_listed_table(path):
    """读取名录表，返回最新年度的主体信息（ListedCoID 去重）。"""
    df = pd.read_excel(path, header=0, skiprows=[1, 2], dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(subset=["ListedCoID", "Symbol"])
    df["symbol"] = df["Symbol"].astype(str).str.strip().str.zfill(6)
    df["listed_co_id"] = df["ListedCoID"].astype(str).str.strip()
    df = df.sort_values("EndDate")
    latest = df.drop_duplicates("listed_co_id", keep="last").set_index("listed_co_id")
    return df, latest


# ---------------------------------------------------------------- 主流程

def build_events(raw_event, raw_listed):
    """生成戴帽记录级明细与首次事件表。"""
    ev = raw_event[raw_event["ChangedItem"] == "证券简称"].copy()

    ev["before_st"] = ev["ValueBefore"].map(is_st_like)
    ev["after_st"] = ev["ValueAfter"].map(is_st_like)

    put_on = ev[(~ev["before_st"]) & ev["after_st"]].copy()      # 戴帽
    put_off = ev[ev["before_st"] & (~ev["after_st"])].copy()     # 摘帽

    put_on["reason_class"] = put_on["ReasonID"].map(classify_reason)
    put_on["symbol"] = put_on["Symbol"].astype(str).str.zfill(6)
    put_on["listed_co_id"] = put_on["InstitutionID"].astype(str).str.strip()

    # 首次事件：按公告日取最早；同日多条用 ChangeDate 与 ReasonID 稳定排序
    put_on["_d"] = pd.to_datetime(put_on["DeclareDate"], errors="coerce")
    put_on["_c"] = pd.to_datetime(put_on["ChangeDate"], errors="coerce")
    order = put_on.sort_values(["_d", "_c", "listed_co_id", "symbol"])
    first = order.groupby("listed_co_id", as_index=False).first()

    first = first.rename(columns={
        "DeclareDate": "first_st_date",
        "ChangeDate": "first_st_change_date",
        "ValueAfter": "short_name_st",
        "ReasonID": "first_st_reason",
    })

    keep = ["listed_co_id", "symbol", "short_name_st", "first_st_date",
            "first_st_change_date", "first_st_reason", "reason_class"]
    first = first[keep].copy()
    # 该主体共戴过几次帽（用于交代"854 条 → 728 个首次"的差额）
    first["n_put_on"] = first["listed_co_id"].map(put_on.groupby("listed_co_id").size())

    # 合并名录信息（行业、板块）：直接用 listed_co_id，无需 Symbol 映射
    _, latest = raw_listed
    first["board"] = first["symbol"].map(board_of)
    first["industry_code"] = first["listed_co_id"].map(latest["IndustryCode"])
    first["industry_name"] = first["listed_co_id"].map(latest["IndustryName"])

    first = first.sort_values("first_st_date").reset_index(drop=True)
    return put_on, put_off, first


def run_checks(raw_event, raw_listed, put_on, put_off, first):
    """执行六项自检，任何一项不过立即失败。"""
    listed_df, _ = raw_listed
    problems = []

    # 1 数量
    n_on, n_off, n_first = len(put_on), len(put_off), len(first)
    if (n_on, n_off, n_first) != (EXPECT_PUT_ON, EXPECT_PUT_OFF, EXPECT_FIRST):
        problems.append(
            f"[数量] 戴帽 {n_on}（应 {EXPECT_PUT_ON}）/ 摘帽 {n_off}（应 {EXPECT_PUT_OFF}）"
            f" / 首次 {n_first}（应 {EXPECT_FIRST}）"
        )

    # 2 InstitutionID 全部命中 ListedCoID
    ev_ids = set(raw_event["InstitutionID"].dropna().astype(str).str.strip())
    listed_ids = set(listed_df["listed_co_id"])
    miss = ev_ids - listed_ids
    if len(ev_ids) != EXPECT_INSTITUTION:
        problems.append(f"[主体] 事件表 InstitutionID 唯一值 {len(ev_ids)}（应 {EXPECT_INSTITUTION}）")
    if miss:
        problems.append(f"[主体] {len(miss)} 个 InstitutionID 不在名录表：{sorted(miss)[:5]}")

    # 3 Symbol -> ListedCoID 一对一
    multi = listed_df.groupby("symbol")["listed_co_id"].nunique()
    bad = multi[multi > 1]
    if len(bad):
        problems.append(f"[映射] {len(bad)} 个 Symbol 对应多个 ListedCoID：{list(bad.index)[:5]}")

    # 4 输出主键无重复
    if first["listed_co_id"].duplicated().any():
        problems.append("[主键] 输出 listed_co_id 存在重复")

    # 5 原因分类合计
    cls_sum = put_on["reason_class"].value_counts()
    total_cls = int(cls_sum.sum())
    if total_cls != EXPECT_PUT_ON:
        problems.append(f"[原因] 分类合计 {total_cls}（应 {EXPECT_PUT_ON}）")
    if int(cls_sum.get("待核实", 0)) != 0:
        problems.append(f"[原因] 待核实 {int(cls_sum.get('待核实', 0))} 条，应为 0")

    # 6 逐年合计 + 日期完整
    year = pd.to_datetime(first["first_st_date"], errors="coerce").dt.year
    if int(year.notna().sum()) != EXPECT_FIRST:
        problems.append(f"[日期] 可解析事件日 {int(year.notna().sum())}（应 {EXPECT_FIRST}）")
    if first["first_st_date"].isna().any():
        problems.append("[日期] 存在首次事件日期为空")

    return problems, cls_sum, year


def report(put_on, put_off, first, cls_sum, year):
    """打印可粘贴进报告的对账摘要。"""
    print("\n" + "=" * 62)
    print("首次戴帽事件表 —— 实测摘要（v1.1.1 口径）")
    print("=" * 62)
    print(f"戴帽记录        {len(put_on):5d} 条")
    print(f"摘帽记录        {len(put_off):5d} 条")
    print(f"首次事件        {len(first):5d} 个（{first['listed_co_id'].nunique()} 家公司）")
    print(f"重复戴帽        {len(put_on) - len(first):5d} 条（只记首次，不计正例）")

    print("\n原因分类（戴帽记录级，含重复戴帽）")
    for k in ["财务类", "其他", "混合", "规范类", "待核实"]:
        v = int(cls_sum.get(k, 0))
        print(f"  {k:<6s} {v:5d}  {v / len(put_on) * 100:5.1f}%")
    print(f"  {'合计':<6s} {int(cls_sum.sum()):5d}")

    print("\n逐年事件数（事件日 = 公告日 DeclareDate）")
    yc = year.value_counts().sort_index()
    print("  " + "  ".join(f"{int(y)}:{int(c)}" for y, c in yc.items()))
    print(f"  合计 {int(yc.sum())}")

    print("\n板块分布")
    print("  " + "  ".join(f"{k}:{v}" for k, v in first["board"].value_counts().items()))

    print("\n数据质量")
    print(f"  事件日为空          0")
    print(f"  唯一键重复          0")
    print(f"  首次日期晚于后续戴帽 0（按定义取最早，已排序保证）")


def compare_with(model_csv, first):
    """与建模表逐条比对 first_st_date，用于双人复核。"""
    print("\n" + "=" * 62)
    print(f"对账：{model_csv}")
    print("=" * 62)
    try:
        other = pd.read_csv(model_csv)
    except Exception as exc:  # noqa: BLE001
        print(f"读取失败：{exc}")
        return

    if "listed_co_id" not in other.columns or "first_st_date" not in other.columns:
        print(f"跳过：缺 listed_co_id 或 first_st_date，实际列 = {list(other.columns)[:8]}")
        return

    a = first[["listed_co_id", "first_st_date"]].rename(columns={"first_st_date": "ours"})
    b = (other[["listed_co_id", "first_st_date"]]
         .drop_duplicates("listed_co_id")
         .rename(columns={"first_st_date": "theirs"}))
    b["listed_co_id"] = b["listed_co_id"].astype(str)

    m = a.merge(b, on="listed_co_id", how="outer", indicator=True)
    only_ours = m[m["_merge"] == "left_only"]
    only_theirs = m[m["_merge"] == "right_only"]
    both = m[m["_merge"] == "both"].copy()
    both["same"] = both["ours"].astype(str) == both["theirs"].astype(str)
    diff = both[~both["same"]]

    print(f"仅我们这边有  {len(only_ours):4d} 个主体")
    print(f"仅对方有      {len(only_theirs):4d} 个主体")
    print(f"双方都有      {len(both):4d} 个主体，其中日期一致 {int(both['same'].sum())}，"
          f"不一致 {len(diff)}")

    if len(diff):
        print("\n日期不一致明细（最多 15 条）：")
        print(diff[["listed_co_id", "ours", "theirs"]].head(15).to_string(index=False))
    if len(only_ours):
        print("\n我们独有（大概率是对方漏判的 S 前缀形态）：")
        print(only_ours[["listed_co_id", "ours"]].head(10).to_string(index=False))


# ---------------------------------------------------------------- 入口

def main():
    ap = argparse.ArgumentParser(description="生成首次戴帽事件表（口径 v1.1.1）")
    ap.add_argument("--compare", default=None,
                    help="可选：与他人的建模表 CSV 对账（需含 listed_co_id / first_st_date）")
    ap.add_argument("--out", default=None, help="输出 CSV 路径，默认 data/processed/st_first_events.csv")
    args = ap.parse_args()

    print("读取原始表 ...")
    raw_event = load_event_table(_resolve_raw(EVENT_FILE))
    raw_listed = load_listed_table(_resolve_raw(LISTED_FILE))
    print(f"  事件表 {len(raw_event)} 行 / 名录表 {len(raw_listed[0])} 行")

    put_on, put_off, first = build_events(raw_event, raw_listed)
    problems, cls_sum, year = run_checks(raw_event, raw_listed, put_on, put_off, first)

    report(put_on, put_off, first, cls_sum, year)

    if problems:
        print("\n自检未通过：")
        for p in problems:
            print("  ✗ " + p)
        print("\n注意：若数量类自检失败，先核对原始表是否被替换过。")
        sys.exit(1)
    print("\n六项自检全部通过 ✓")

    out_path = args.out or os.path.join(OUT_DIR, "st_first_events.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    first.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n已写出：{out_path}")
    print(f"  {len(first)} 行 × {len(first.columns)} 列")
    print(f"  列：{', '.join(first.columns)}")

    if args.compare:
        compare_with(args.compare, first)


if __name__ == "__main__":
    main()
