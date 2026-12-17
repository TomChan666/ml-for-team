# -*- coding: utf-8 -*-
"""01_build_labels.py —— 从全历史 STK_ITEMCHANGE 生成「终身首次戴帽事件表」

口径：docs/研究口径约定_v1.3.md（2026-12-16 定稿；2026-12-17 按全历史表补入 9 家退出主体修订）
  - 判定以 1998-04-27（ST 制度实施）起的全历史 STK_ITEMCHANGE 为准；
  - 「终身首次」：同一 InstitutionID 全历史最早一条戴帽记录；
  - 主表收录终身首次的生效年度（ChangeDate）落在 2014—2025 的主体，共 540 个；
  - 事件日主口径仍用 DeclareDate（公告日），ChangeDate（生效日）另存；
  - 2014 年以前已戴帽的主体进入「退出名单」（与 v1.3 主样本交集为 422 家）。

产出：
  data/processed/st_first_events.csv                540 行，含 institution_id 与 listed_co_id 两列
  data/processed/excluded_pre2014_st_mainboard.csv 422 行（需传入 --model-table，与主样本取交集）

不做什么：
  - 不按 Symbol 建 ListedCoID 映射：事件表自带 InstitutionID，与名录 ListedCoID 一致。
  - 不在这里剔除板块/金融业：主样本过滤属于特征侧步骤 1；本脚本只按建模表主体名单
    给退出名单做交集（422 家）。
  - 不改写原始文件：旧导出 STK_ITEMCHANGE.xlsx 保留，全历史导出另存
    STK_ITEMCHANGE_full.xlsx。

自检（全部打印；任一项不过即退出码 1）：
  1. 全历史原始表 4,470 行 / 1,201 主体（全表）、证券简称事件 3,733 条
  2. 戴帽记录 1,571 条 / 摘帽记录 1,248 条 / 终身首次 1,128 个
  3. 区间分解：2014 前 500 + 2014—2025 收录 540 + 2026 88 = 1,128
  4. 540 主键唯一、日期完整；按 ChangeDate 年度均在 2014—2025
  5. 540 原因五分类合计 540，待核实 0
  6. 540 的 institution_id 与 listed_co_id 完全一致，行业/板块无缺失
  7. 540 按生效年度逐年合计 540
  8. 旧 728 表与新 540 对账：540 ⊂ 旧 728，旧 728 − 540 = 188 且全为 2014 前首次
  9. 若传入 --model-table：退出名单 422 家 / 5,510 行，余 32,017 行 / 2,871 家（v1.3 实测）

用法：
    python scripts/01_build_labels.py
    python scripts/01_build_labels.py --model-table /path/to/机器学习-lpc-建模表.csv
    python scripts/01_build_labels.py --compare /path/to/机器学习-lpc-建模表.csv
"""

import argparse
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join("data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "processed")

EVENT_FILE_FULL = "STK_ITEMCHANGE_full.xlsx"
EVENT_FILE_OLD = "STK_ITEMCHANGE.xlsx"
LISTED_FILE = "STK_LISTEDCOINFOANL.xlsx"

# ---------------------------------------------------------------- 口径常量

# 第③条五类原因码（码表由公告原文 Comments 反推，非 CSMAR 官方码表）
FINANCIAL = {"S1501", "S1502", "S1503"}
OTHER = {"S1504", "S1506", "S1507", "S1508", "S1512", "S1514"}
NORMATIVE = {"S1511"}
KNOWN_CODES = FINANCIAL | OTHER | NORMATIVE

# 正则：可选 S 前缀 + 可选星号 + ST（覆盖 ST / *ST / SST / S*ST）
ST_PATTERN = re.compile(r"^S?\*?ST")

# 全历史表自检目标（2026-12-16 实测）
EXPECT_FULL_ROWS = 4470
EXPECT_FULL_SUBJECTS = 1201
EXPECT_FULL_SYMBOL_EVENTS = 3733
EXPECT_FULL_PUT_ON = 1571
EXPECT_FULL_PUT_OFF = 1248
EXPECT_FULL_FIRST = 1128
EXPECT_PRE2014_FIRST = 500
EXPECT_POS_2014_2025 = 540
EXPECT_POST2025_FIRST = 88
EXPECT_POS_2026_ANNOUNCE = 2       # 2025-12-31 公告、2026 生效，不入 540
EXPECT_OLD_FIRST = 728

# 主样本与退出名单目标（v1.3 建模表实测，2026-12-17 核定）
EXPECT_MAIN_ROWS = 37527
EXPECT_MAIN_FIRMS = 3293
EXPECT_EXIT_FIRMS = 422
EXPECT_EXIT_ROWS = 5510
EXPECT_KEPT_ROWS = 32017
EXPECT_KEPT_FIRMS = 2871
EXPECT_EXIT_IN_OLD_728 = 185
EXPECT_EXIT_NOT_OLD_728 = 237

MAIN_COLUMNS = [
    "institution_id", "listed_co_id", "symbol", "short_name_st",
    "first_st_date", "first_st_change_date",
    "first_st_year", "first_st_change_year",
    "first_st_reason", "reason_class", "n_put_on",
    "board", "industry_code", "industry_name",
]

EXIT_COLUMNS = MAIN_COLUMNS + ["in_old_728_candidate", "model_rows"]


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
    if not isinstance(v, str):
        return ""
    return v.upper().replace(" ", "").replace("\u3000", "")


def _norm_id(v):
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def is_st_like(v):
    """简称是否处于风险警示状态；兼容 ST / *ST / SST / S*ST。"""
    return bool(ST_PATTERN.match(_clean(v)))


def classify_reason(reason_id):
    """按第③条把 ReasonID 归入五类；未知码或缺失记「待核实」。"""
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
    """读取事件表，跳过第 2、3 行中文说明与单位行。"""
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
    """读取名录表，返回最新年度主体信息（ListedCoID 去重）。"""
    df = pd.read_excel(path, header=0, skiprows=[1, 2], dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(subset=["ListedCoID", "Symbol"])
    df["symbol"] = df["Symbol"].astype(str).str.strip().str.zfill(6)
    df["listed_co_id"] = df["ListedCoID"].astype(str).str.strip()
    df = df.sort_values("EndDate")
    latest = df.drop_duplicates("listed_co_id", keep="last").set_index("listed_co_id")
    return df, latest


# ---------------------------------------------------------------- 主流程

def build_first_events(raw_event, latest):
    """生成全历史戴帽/摘帽记录及每个主体的终身首次事件。"""
    ev = raw_event[raw_event["ChangedItem"] == "证券简称"].copy()
    ev["before_st"] = ev["ValueBefore"].map(is_st_like)
    ev["after_st"] = ev["ValueAfter"].map(is_st_like)

    put_on = ev[(~ev["before_st"]) & ev["after_st"]].copy()
    put_off = ev[ev["before_st"] & (~ev["after_st"])].copy()

    put_on["symbol"] = put_on["Symbol"].astype(str).str.zfill(6)
    put_on["institution_id"] = put_on["InstitutionID"].map(_norm_id)
    put_on["listed_co_id"] = put_on["institution_id"]
    put_on["reason_class"] = put_on["ReasonID"].map(classify_reason)
    put_on["_d"] = pd.to_datetime(put_on["DeclareDate"], errors="coerce")
    put_on["_c"] = pd.to_datetime(put_on["ChangeDate"], errors="coerce")

    # 同一主体多条戴帽：按公告日、生效日、代码、ReasonID 稳定排序后取最早
    order = put_on.sort_values(["_d", "_c", "institution_id", "symbol", "ReasonID"],
                               kind="mergesort")
    first = order.groupby("institution_id", as_index=False, sort=False).first()

    first = first.rename(columns={
        "DeclareDate": "first_st_date",
        "ChangeDate": "first_st_change_date",
        "ValueAfter": "short_name_st",
        "ReasonID": "first_st_reason",
    })
    first["first_st_year"] = pd.to_datetime(first["first_st_date"], errors="coerce").dt.year
    first["first_st_change_year"] = pd.to_datetime(
        first["first_st_change_date"], errors="coerce").dt.year
    first["n_put_on"] = (
        first["institution_id"].map(put_on.groupby("institution_id").size()).astype(int)
    )
    first["board"] = first["symbol"].map(board_of)
    first["industry_code"] = first["listed_co_id"].map(latest["IndustryCode"])
    first["industry_name"] = first["listed_co_id"].map(latest["IndustryName"])

    first = first[MAIN_COLUMNS].copy()
    return put_on, put_off, first


def select_period(first):
    """按生效年度切出：2014 前 / 2014—2025 主表 / 2026 以后。"""
    pre = first[first["first_st_change_year"] < 2014].copy()
    pos = first[first["first_st_change_year"].between(2014, 2025)].copy()
    post = first[first["first_st_change_year"] > 2025].copy()
    pos = pos.sort_values(["first_st_date", "first_st_change_date", "symbol"],
                          kind="mergesort").reset_index(drop=True)
    return pre, pos, post


def build_exit_list(pre, model_table, old_candidate_ids):
    """退出名单：全历史首次在 2014 前 ∩ v1.2 建模表主样本。"""
    lab = pd.read_csv(model_table, dtype={"listed_co_id": str, "symbol": str})
    if "is_main_board" not in lab.columns:
        raise KeyError("建模表缺少 is_main_board，无法确定主样本")
    flag = lab["is_main_board"].astype(str).str.strip().str.lower()
    main = lab[flag.isin(["true", "1"])].copy()
    main["listed_co_id"] = main["listed_co_id"].map(_norm_id)

    total_rows = len(lab)
    main_rows = len(main)
    main_firms = main["listed_co_id"].nunique()
    main_ids = set(main["listed_co_id"])

    exit_ids = set(pre["institution_id"]) & main_ids
    exit_first = pre[pre["institution_id"].isin(exit_ids)].copy()
    exit_first["in_old_728_candidate"] = exit_first["institution_id"].isin(old_candidate_ids)
    exit_first["model_rows"] = exit_first["institution_id"].map(
        main.groupby("listed_co_id").size()).astype(int)
    exit_first = exit_first[EXIT_COLUMNS]
    exit_first = exit_first.sort_values(["first_st_date", "symbol"],
                                        kind="mergesort").reset_index(drop=True)

    kept = main[~main["listed_co_id"].isin(exit_ids)]
    stats = {
        "total_rows": total_rows,
        "main_rows": main_rows,
        "main_firms": main_firms,
        "exit_rows": int(exit_first["model_rows"].sum()),
        "exit_firms": len(exit_first),
        "kept_rows": len(kept),
        "kept_firms": kept["listed_co_id"].nunique(),
        "in_old": int(exit_first["in_old_728_candidate"].sum()),
        "not_old": int((~exit_first["in_old_728_candidate"]).sum()),
        "exit_w1_pos": int((main.loc[main["listed_co_id"].isin(exit_ids), "w1_label"] == 1).sum())
        if "w1_label" in main.columns else None,
        "exit_w2_pos": int((main.loc[main["listed_co_id"].isin(exit_ids), "w2_label"] == 1).sum())
        if "w2_label" in main.columns else None,
        "kept_w1_pos": int((kept["w1_label"] == 1).sum()) if "w1_label" in kept.columns else None,
        "kept_w2_pos": int((kept["w2_label"] == 1).sum()) if "w2_label" in kept.columns else None,
    }
    return exit_first, stats


def run_checks(raw_full, raw_old, latest, full_first, put_on, put_off, pre, pos,
               post, old_first, exit_first, stats):
    problems = []
    checks = []

    def chk(name, ok, detail):
        checks.append((name, ok, detail))
        if not ok:
            problems.append(f"{name}：{detail}")

    # 1 原始表
    n_sub = raw_full["InstitutionID"].dropna().astype(str).str.strip().nunique()
    n_sym = int((raw_full["ChangedItem"] == "证券简称").sum())
    ok = (len(raw_full) == EXPECT_FULL_ROWS and n_sub == EXPECT_FULL_SUBJECTS
          and n_sym == EXPECT_FULL_SYMBOL_EVENTS)
    chk("全历史原始表", ok,
        f"{len(raw_full)} 行 / {n_sub} 主体 / 证券简称事件 {n_sym} 条（应 "
        f"{EXPECT_FULL_ROWS}/{EXPECT_FULL_SUBJECTS}/{EXPECT_FULL_SYMBOL_EVENTS}）")

    # 2 记录数
    ok = (len(put_on) == EXPECT_FULL_PUT_ON and len(put_off) == EXPECT_FULL_PUT_OFF
          and len(full_first) == EXPECT_FULL_FIRST)
    chk("全历史记录数", ok,
        f"戴帽 {len(put_on)} / 摘帽 {len(put_off)} / 终身首次 {len(full_first)}（应 "
        f"{EXPECT_FULL_PUT_ON}/{EXPECT_FULL_PUT_OFF}/{EXPECT_FULL_FIRST}）")

    # 3 区间分解
    ok = (len(pre) == EXPECT_PRE2014_FIRST and len(pos) == EXPECT_POS_2014_2025
          and len(post) == EXPECT_POST2025_FIRST
          and len(pre) + len(pos) + len(post) == len(full_first))
    chk("区间分解", ok,
        f"2014 前 {len(pre)} + 2014—2025 {len(pos)} + 2026 及以后 {len(post)}"
        f" = {len(full_first)}（应 {EXPECT_PRE2014_FIRST}/{EXPECT_POS_2014_2025}/"
        f"{EXPECT_POST2025_FIRST}）")

    # 4 主表主键与日期
    ok = (not pos["listed_co_id"].duplicated().any()
          and pos["first_st_date"].notna().all()
          and pos["first_st_change_date"].notna().all()
          and pos["first_st_change_year"].between(2014, 2025).all()
          and pos["first_st_change_year"].min() == 2014
          and pos["first_st_change_year"].max() == 2025)
    chk("540 主键与日期", ok,
        f"{len(pos)} 行，主键重复 {int(pos['listed_co_id'].duplicated().sum())}，"
        f"日期缺失 {int(pos['first_st_date'].isna().sum())}，"
        f"生效年度 {int(pos['first_st_change_year'].min())}—"
        f"{int(pos['first_st_change_year'].max())}")

    # 5 原因分类
    cls = pos["reason_class"].value_counts()
    ok = int(cls.sum()) == EXPECT_POS_2014_2025 and int(cls.get("待核实", 0)) == 0
    chk("540 原因五分类", ok,
        " / ".join(f"{k} {int(v)}" for k, v in cls.items())
        + f"；合计 {int(cls.sum())}，待核实 {int(cls.get('待核实', 0))}")

    # 6 ID 两列一致 + 行业/板块无缺
    ok = ((pos["institution_id"] == pos["listed_co_id"]).all()
          and pos["industry_code"].notna().all()
          and pos["board"].notna().all())
    chk("540 ID 与描述字段", ok,
        f"institution_id == listed_co_id 全等；行业缺失 "
        f"{int(pos['industry_code'].isna().sum())}；板块缺失 {int(pos['board'].isna().sum())}")

    # 7 逐年合计
    yc = pos["first_st_change_year"].value_counts().sort_index()
    ok = int(yc.sum()) == EXPECT_POS_2014_2025 and len(yc) == 12
    chk("540 逐年（生效年）", ok,
        " ".join(f"{int(k)}:{int(v)}" for k, v in yc.items()) + f"；合计 {int(yc.sum())}")

    # 8 与旧 728 对账
    old_ids = set(old_first["institution_id"])
    pos_ids = set(pos["institution_id"])
    diff = old_ids - pos_ids
    pre_ids = set(pre["institution_id"])
    attr_cols = ["symbol", "first_st_date", "first_st_change_date",
                 "first_st_reason", "short_name_st"]
    a = old_first.set_index("institution_id")
    b = pos.set_index("institution_id")
    common = sorted(pos_ids & old_ids)
    same = True
    for c in attr_cols:
        if (a.loc[common, c].fillna("").astype(str).values
                != b.loc[common, c].fillna("").astype(str).values).any():
            same = False
    ok = (len(old_first) == EXPECT_OLD_FIRST and len(diff) == 188
          and diff <= pre_ids and pos_ids <= old_ids and same)
    chk("与旧 728 对账", ok,
        f"旧 728，其中 540 全保留且五个字段一致；差集 {len(diff)}（应 188），"
        f"全部落在 2014 前：{diff <= pre_ids}")

    # 9 边界公告
    boundary = full_first[
        (full_first["first_st_year"] == 2025) & (full_first["first_st_change_year"] == 2026)
    ]
    chk("边界公告（不入 540）", len(boundary) == EXPECT_POS_2026_ANNOUNCE,
        f"2025 公告 / 2026 生效 {len(boundary)} 条："
        + "、".join(f"{r.symbol}({r.first_st_date})" for r in boundary.itertuples()))

    # 10 退出名单（若传入建模表）
    if exit_first is not None:
        ok = (stats["main_rows"] == EXPECT_MAIN_ROWS
              and stats["main_firms"] == EXPECT_MAIN_FIRMS
              and stats["exit_firms"] == EXPECT_EXIT_FIRMS
              and stats["exit_rows"] == EXPECT_EXIT_ROWS
              and stats["kept_rows"] == EXPECT_KEPT_ROWS
              and stats["kept_firms"] == EXPECT_KEPT_FIRMS
              and stats["in_old"] == EXPECT_EXIT_IN_OLD_728
              and stats["not_old"] == EXPECT_EXIT_NOT_OLD_728)
        chk("退出名单", ok,
            f"主样本 {stats['main_rows']} 行 / {stats['main_firms']} 家 → 退出 "
            f"{stats['exit_firms']} 家 / {stats['exit_rows']} 行 → 余 "
            f"{stats['kept_rows']} 行 / {stats['kept_firms']} 家；"
            f"其中旧 728 内 {stats['in_old']} 家、旧 728 外 {stats['not_old']} 家")
        if not (set(exit_first["listed_co_id"]).isdisjoint(pos_ids)
                and exit_first["first_st_change_year"].max() < 2014
                and set(exit_first["board"]) <= {"沪主板", "深主板"}
                and exit_first["industry_code"].notna().all()):
            problems.append("退出名单：存在与 540 重叠 / 非 2014 前 / 非主板 / 行业缺失")

    return problems, checks, cls, yc, boundary


def report(put_on, put_off, full_first, pre, pos, post, cls, yc, boundary,
           exit_first, stats, old_first):
    print("\n" + "=" * 68)
    print("首次戴帽事件表 —— 实测摘要（v1.3 终身首次口径）")
    print("=" * 68)
    print(f"全历史原始表     {EXPECT_FULL_ROWS} 行 / 主体 {EXPECT_FULL_SUBJECTS}")
    print(f"证券简称事件     {EXPECT_FULL_SYMBOL_EVENTS} 条")
    print(f"戴帽记录         {len(put_on)} 条")
    print(f"摘帽记录         {len(put_off)} 条")
    print(f"终身首次事件     {len(full_first)} 个（{len(full_first)} 家公司）")
    print(f"  2014 年前首次  {len(pre)} 个（退出历史样本）")
    print(f"  2014—2025 收录 {len(pos)} 个（生效年度 ChangeDate 在 2014—2025）")
    print(f"  2026 及以后    {len(post)} 个（研究期外，不收录）")

    print("\n540 主表逐年（入库年度 = 首次生效日 ChangeDate 年度）")
    print("  " + "  ".join(f"{int(k)}:{int(v)}" for k, v in yc.items()))
    print(f"  合计 {int(yc.sum())}")
    print("  （按公告日 DeclareDate 年度合计仍为 540；两条跨年记录单独列在 v1.3 文档）")

    print("\n540 主表原因五分类（按首次事件 ReasonID）")
    for k in ["财务类", "其他", "混合", "规范类", "待核实"]:
        v = int(cls.get(k, 0))
        print(f"  {k:<4s} {v:4d}  {v / len(pos) * 100:5.1f}%")
    print(f"  合计 {int(cls.sum())}")

    print("\n540 主表板块分布")
    for k, v in pos["board"].value_counts().items():
        print(f"  {k:<8s} {v:4d}")

    if exit_first is not None:
        print("\n退出名单（2014 年前曾戴帽 ∩ v1.2 主样本）")
        print(f"  退出 {stats['exit_firms']} 家 / {stats['exit_rows']} 行")
        print(f"  余主样本 {stats['kept_rows']} 行 / {stats['kept_firms']} 家")
        print(f"  旧 728 内 {stats['in_old']} 家；旧 728 外 {stats['not_old']} 家")
        if stats.get("exit_w1_pos") is not None:
            print(f"  退出行携带标签：W1 正例 {stats['exit_w1_pos']}，"
                  f"W2 正例 {stats['exit_w2_pos']}")
            print(f"  余样本标签：W1 正例 {stats['kept_w1_pos']}，"
                  f"W2 正例 {stats['kept_w2_pos']}")

    print("\n边界提示")
    for r in boundary.itertuples():
        print(f"  {r.symbol} 公告 {r.first_st_date} / 生效 {r.first_st_change_date} "
              f"→ 2026 年生效，不入 540")
    print(f"  （同口径下 2026 年新首次共 {len(post)} 个，不在本次 2014—2025 表内）")


def compare_with(model_csv, first):
    """与建模表逐条比对 first_st_date，用于接口交接对账。"""
    print("\n" + "=" * 68)
    print(f"对账：{model_csv}")
    print("=" * 68)
    try:
        other = pd.read_csv(model_csv)
    except Exception as exc:  # noqa: BLE001
        print(f"读取失败：{exc}")
        return
    if "listed_co_id" not in other.columns or "first_st_date" not in other.columns:
        print(f"跳过：缺 listed_co_id 或 first_st_date，实际列 = {list(other.columns)[:8]}")
        return
    a = first[["listed_co_id", "first_st_date"]].copy()
    a["listed_co_id"] = a["listed_co_id"].map(_norm_id)
    a = a.rename(columns={"first_st_date": "ours"})
    b = (other[["listed_co_id", "first_st_date"]]
         .dropna(subset=["first_st_date"])
         .drop_duplicates("listed_co_id")
         .rename(columns={"first_st_date": "theirs"}))
    b["listed_co_id"] = b["listed_co_id"].map(_norm_id)
    m = a.merge(b, on="listed_co_id", how="outer", indicator=True)
    only_ours = m[m["_merge"] == "left_only"]
    only_theirs = m[m["_merge"] == "right_only"]
    both = m[m["_merge"] == "both"].copy()
    both["same"] = (pd.to_datetime(both["ours"]).dt.strftime("%Y-%m-%d")
                    == pd.to_datetime(both["theirs"]).dt.strftime("%Y-%m-%d"))
    diff = both[~both["same"]]
    print(f"仅本次 540 有  {len(only_ours):4d} 个主体（不在对方建模表的样本范围）")
    print(f"仅对方有       {len(only_theirs):4d} 个主体（旧 728 中落在对方样本的早期戴帽主体）")
    print(f"双方都有       {len(both):4d} 个主体，日期一致 {int(both['same'].sum())}，"
          f"不一致 {len(diff)}")
    if len(diff):
        print("\n日期不一致明细（最多 15 条）：")
        print(diff[["listed_co_id", "ours", "theirs"]].head(15).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="生成终身首次戴帽事件表（口径 v1.3）")
    ap.add_argument("--model-table", default=None,
                    help="可选：v1.3 建模表 CSV，用于生成 422 家主样本退出名单")
    ap.add_argument("--compare", default=None,
                    help="可选：与旧建模表 first_st_date 对账")
    ap.add_argument("--out", default=None,
                    help="主表输出路径，默认 data/processed/st_first_events.csv")
    ap.add_argument("--exit-out", default=None,
                    help="退出名单输出路径，默认 data/processed/excluded_pre2014_st_mainboard.csv")
    args = ap.parse_args()

    print("读取原始表 ...")
    raw_full = load_event_table(_resolve_raw(EVENT_FILE_FULL))
    raw_old = load_event_table(_resolve_raw(EVENT_FILE_OLD))
    listed_df, latest = load_listed_table(_resolve_raw(LISTED_FILE))
    print(f"  全历史事件表 {len(raw_full)} 行 / 旧导出 {len(raw_old)} 行 / "
          f"名录表 {len(listed_df)} 行")

    put_on, put_off, full_first = build_first_events(raw_full, latest)
    pre, pos, post = select_period(full_first)

    old_on, old_off, old_first = build_first_events(raw_old, latest)
    print(f"  旧导出独立复算：戴帽 {len(old_on)} / 摘帽 {len(old_off)} / 首次 {len(old_first)}")
    old_ids = set(old_first["institution_id"])

    exit_first, stats = None, None
    if args.model_table:
        exit_first, stats = build_exit_list(pre, args.model_table, old_ids)

    problems, checks, cls, yc, boundary = run_checks(
        raw_full, raw_old, latest, full_first, put_on, put_off, pre, pos, post,
        old_first, exit_first, stats)

    print("\n自检：")
    for name, ok, detail in checks:
        print(f"  {'✓' if ok else '✗'} {name}：{detail}")
    if exit_first is not None:
        print(f"  ✓ 退出名单字段检查：与 540 不相交 "
              f"{set(exit_first['listed_co_id']).isdisjoint(set(pos['institution_id']))}；"
              f"板块仅主板；行业无缺 {exit_first['industry_code'].notna().all()}")

    report(put_on, put_off, full_first, pre, pos, post, cls, yc, boundary,
           exit_first, stats, old_first)

    if problems:
        print("\n自检未通过：")
        for p in problems:
            print("  ✗ " + p)
        sys.exit(1)
    print("\n自检全部通过 ✓")

    out_path = args.out or os.path.join(OUT_DIR, "st_first_events.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pos.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n已写出主表：{out_path}")
    print(f"  {len(pos)} 行 × {len(pos.columns)} 列")
    print(f"  列：{', '.join(pos.columns)}")

    if exit_first is not None:
        exit_path = args.exit_out or os.path.join(
            OUT_DIR, "excluded_pre2014_st_mainboard.csv")
        os.makedirs(os.path.dirname(exit_path), exist_ok=True)
        exit_first.to_csv(exit_path, index=False, encoding="utf-8-sig")
        print(f"\n已写出退出名单：{exit_path}")
        print(f"  {len(exit_first)} 行 × {len(exit_first.columns)} 列")
        print(f"  列：{', '.join(exit_first.columns)}")

    if args.compare:
        compare_with(args.compare, pos)


if __name__ == "__main__":
    main()
