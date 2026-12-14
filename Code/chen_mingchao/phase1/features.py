"""【AI 辅助生成｜Codex · GPT-6】05 首报指标、同键比较与相邻差分。"""

from decimal import Decimal as D, localcontext
import math
from common import (
    pd,
    np,
    io,
    get,
    DETAIL,
    summary,
    original,
    unique,
    check,
    text_csv,
    package,
    mid,
    save,
    emit,
    KEY,
    ID,
    count,
)

SPEC = [
    ("roa", "roa", "资产收益率", "净利润 / 年末总资产"),
    ("opm", "op_margin", "营业利润率", "营业利润 / 营业收入"),
    ("lev", "leverage", "资产负债率", "年末总负债 / 年末总资产"),
    ("wc_ta", "working_capital", "营运资本率", "(流动资产 − 流动负债) / 年末总资产"),
    ("aturn", "turnover", "资产周转率", "营业收入 / 年初年末总资产均值"),
    ("rev_growth", "growth", "营收增长率", "营业收入 / 本报上年营业收入 − 1"),
    ("size", "log_assets", "规模", "ln(年末总资产元 / 1000000)"),
    ("ocf_ta", "cfo_assets", "经营现金流资产比", "经营现金流量净额 / 年末总资产"),
    ("ocf_td", "cfo_debt", "经营现金流负债比", "经营现金流量净额 / 年末总负债"),
]
NAMES = [s[0] for s in SPEC]
BASE7 = NAMES[:7]
DELTA = {"roa": "net_profit", "lev": "total_liabilities", "ocf_ta": "cfo_net"}


def calc(v, opening, last, gate):
    assets = v["total_assets"]
    sales = v["revenue"]
    debt = v["total_liabilities"]
    cash = v["cfo_net"]
    terms = [
        (v["net_profit"], assets),
        (v["operating_profit"], sales),
        (debt, assets),
        (v["total_current_assets"] - v["total_current_liabilities"], assets),
        (sales, (opening + assets) / 2),
        (sales, last),
        (assets, assets),
        (cash, assets),
        (cash, debt),
    ]
    output = {}
    for k, (num, den) in zip(NAMES, terms):
        reason = gate
        if reason == "可计算":
            if k == "aturn" and pd.isna(opening):
                reason = "无明确期初资产"
            elif k == "aturn" and min(opening, assets) <= 0:
                reason = "期初或期末资产非正"
            elif pd.isna(den):
                reason = "分母缺失"
            elif den <= 0:
                reason = "分母非正"
            elif pd.isna(num):
                reason = "分子缺失"
        value = np.nan
        if reason == "可计算":
            value = (
                math.log(assets / 1e6) if k == "size" else num / den - int(k == "rev_growth")
            )
            check(math.isfinite(value), k + " 非有限值")
        output[k] = value
        output[k + "_why"] = reason
    return output


def unit_tests():
    v = dict(
        total_assets=100.0,
        total_liabilities=0.0,
        revenue=0.0,
        cfo_net=-5.0,
        net_profit=-7.0,
        operating_profit=-4.0,
        total_current_assets=12.0,
        total_current_liabilities=15.0,
    )
    out = calc(v, np.nan, -1, "可计算")
    check(
        out["roa"] == -0.07
        and out["ocf_ta"] == -0.05
        and out["lev"] == 0
        and out["wc_ta"] == -0.03,
        "保留负值和真实零",
    )
    check(
        all(pd.isna(out[x]) for x in ["aturn", "rev_growth", "opm", "ocf_td"]),
        "非正分母和期初缺失",
    )
    v.update(total_assets=-12.0, total_liabilities=np.nan)
    out = calc(v, 100, 50, "可计算")
    check(
        all(pd.isna(out[x]) for x in ["aturn", "ocf_ta", "ocf_td", "size", "roa"]),
        "负资产与缺失分母",
    )
    v.update(total_assets=100.0, cfo_net=np.nan)
    check(calc(v, 90, 50, "可计算")["ocf_ta_why"] == "分子缺失", "分子缺失")


def process():
    amounts = text_csv(DETAIL / "02_amount_trail.csv")
    docs = summary("02_doc_evidence")
    unique(docs, ["doc_id"])
    unique(amounts, ["doc_id", "variable"])
    check(set(docs.doc_id) == set(amounts.doc_id) and len(amounts) == 272, "原件差集")
    r = mid("clean_roster")
    unique(r, KEY)
    trial = original("trial").set_index("case_id")
    output = []
    for doc in docs.itertuples():
        g = amounts.loc[amounts.doc_id.eq(doc.doc_id)].set_index("variable")
        yr = int(doc.year)
        a = g.loc["total_assets"]
        s = g.loc["revenue"]
        check(
            len(g) == 8 and g.symbol.eq(doc.symbol).all() and g.year.eq(doc.year).all(),
            "原件键",
        )
        check(s.heading == str(yr - 1) + "年度", "上期收入列")
        at_start = a.heading == f"{yr}年1月1日"
        check(at_start or a.heading == f"{yr-1}年12月31日", "资产列")
        pub = pd.Timestamp(doc.indexed_on)
        score = pd.Timestamp(yr + 1, 4, 30)
        gate = "可计算"
        if pub >= score:
            gate = "披露当日" if pub == score else "迟报"
        elif doc.consolidated != "True":
            gate = "未编合并表"
        elif doc.catalog_first != "True":
            gate = "原版待核"
        check((gate == "可计算") == (doc.first_usable == "True"), "准入条件差异")
        values = calc(
            g.pdf.astype(float),
            float(a.comparison) if at_start else np.nan,
            float(s.comparison),
            gate,
        )
        output.append(
            dict(
                case_id=doc.case_id,
                symbol=doc.symbol,
                year=yr,
                role=doc.role,
                doc_id=doc.doc_id,
                published_on=pub,
                score_date=score,
                gate=gate,
                opening_tag=a.heading,
                asset_comparison=float(a.comparison),
                sales_comparison=float(s.comparison),
                **values,
            )
        )
    x = pd.DataFrame(output)
    v = x.merge(r[KEY + ["company_id"]], how="left", validate="1:1", on=KEY)
    check(
        len(v) == 34 and v.company_id.eq(v.case_id.map(trial.company_id)).all(), "历史主体不同"
    )
    unique(v, ID)
    unique(v, KEY)
    v["ready7"] = v[BASE7].notna().all(axis=1)
    v["ready9"] = v[NAMES].notna().all(axis=1)
    v["available"] = v[NAMES].notna().sum(axis=1)
    return v, amounts


def compare(v):
    old = original("statement_trial").set_index("case_id")
    delivery = text_csv(io.BytesIO(package()["02_日期与特征/trial_features_20.csv"])).set_index(
        "case_id"
    )
    x = v[v.role == "annual"].set_index("case_id").sort_index()
    check(
        len(x) == 20 and x.index.equals(old.index) and x.index.equals(delivery.index), "交接行"
    )
    for sheet in [old, delivery]:
        check(sheet.symbol.eq(x.symbol).all(), "交接代码")
    check(
        delivery.listed_co_id.eq(x.company_id).all()
        and delivery.year.astype(int).eq(x.year).all(),
        "交接主体财年",
    )
    check(
        delivery[["w1_label", "w2_label", "d_roa", "d_lev", "d_ocf_ta"]].eq("").all().all()
        and delivery.approved_for_model.eq("False").all(),
        "原包标签或变化量",
    )
    for e, actual in [
        (delivery.dt, x.score_date),
        (old.score_date, x.score_date),
        (delivery.published_on, x.published_on),
    ]:
        check(pd.to_datetime(e).eq(actual).all(), "评分或公布日")
    check(old.opening_tag.eq(x.opening_tag).all(), "期初标签")
    for k in ["sales_comparison", "asset_comparison"]:
        check(old[k].astype(float).eq(x[k]).all(), "比较列")
    records = []
    for k, n, title, formula in SPEC:
        active = x[k]
        for source, index, m in [(old, n, "试做"), (delivery, k, "交接")]:
            previous = pd.to_numeric(source[index].replace("", np.nan), errors="raise")
            if k == "size" and m == "试做":
                previous = previous - math.log(1e6)
            check(active.isna().eq(previous.isna()).all(), "空值不同 " + k)
            np.testing.assert_allclose(active, previous, atol=1e-12, rtol=1e-12, equal_nan=True)
            records.append(
                dict(
                    field=k,
                    source=m,
                    rows=len(x),
                    valid=active.count(),
                    negative=int(active.lt(0).sum()),
                    missing=int(active.isna().sum()),
                    max_abs_diff=(active - previous).abs().max(),
                    missing_mismatch=0,
                )
            )
    check(x.available.sum() == 106, "试算单元格")
    emit(pd.DataFrame(records), "05_checks")
    print("20例", x.available.value_counts().to_dict())


def changes(v, amounts):
    # 通过主体和财年平移精确配对，不用上一条观察代替上一年。
    pre = v[
        [
            "company_id",
            "year",
            "case_id",
            "score_date",
            "published_on",
            "doc_id",
            "gate",
            *DELTA,
        ]
    ].copy()
    pre["year"] += 1
    pre.rename(columns={k: "prev_" + k for k in pre if k not in ID}, inplace=True)
    t = v.merge(pre, on=ID, how="left", validate="1:1")
    pairs = t.prev_doc_id.notna()
    check((~pairs | t.case_id.eq(t.prev_case_id)).all(), "配对主体")
    valid = (
        t.gate.eq("可计算")
        & t.prev_gate.eq("可计算")
        & t.prev_published_on.lt(t.prev_score_date)
        & t.prev_score_date.lt(t.score_date)
    )
    t["pair"] = pairs
    t["change_ready"] = valid
    t["pair_reason"] = np.select(
        [~pairs, t.gate.ne("可计算"), t.prev_gate.ne("可计算")],
        ["无已核上期报告", "当期未过时间或合并口径", "前期未过时间或合并口径"],
        default="两期具备",
    )
    lookup = amounts.set_index(["doc_id", "variable"]).pdf
    hand = []
    for k, f in DELTA.items():
        t["d_" + k] = (t[k] - t["prev_" + k]).where(valid)
        check(t["d_" + k].notna().eq(valid).all(), "差值缺失 " + k)
        with localcontext() as ctx:
            ctx.prec = 40
            for row in t[valid].itertuples():
                a, b, c, d = [
                    D(lookup.loc[doc, key])
                    for doc in (row.doc_id, row.prev_doc_id)
                    for key in (f, "total_assets")
                ]
                exact = (a * d - c * b) / (b * d)
                check(abs(float(exact) - getattr(row, "d_" + k)) < 1e-12, "交叉乘法复核")
                hand.append(
                    dict(
                        case_id=row.case_id,
                        field="d_" + k,
                        equation=f"{a} / {b} − {c} / {d}",
                        result=str(exact),
                        current=row.doc_id,
                        previous=row.prev_doc_id,
                    )
                )
    emit(pd.DataFrame(hand), "05_substitution", False)
    print("当期、前期均有原件", pairs.sum(), "均可试算", valid.sum(), "交叉乘法", len(hand))
    return t


def panel(t):
    keys = ["company_id", "symbol", "year", "score_date"]
    w = get("04_windows")
    r = mid("review_panel")
    tags = list(t.columns.difference(keys + ["case_id"], sort=False))
    z = w.merge(t[keys + tags], on=keys, how="outer", validate="1:1", indicator=True)
    others = z._merge.eq("right_only")
    check(
        others.sum() == 2
        and set(z.loc[others, "doc_id"])
        == set(t.loc[t.case_id.isin(["C06", "C09"]) & t.role.eq("previous"), "doc_id"]),
        "未匹配原件",
    )
    save(z.loc[others, keys + ["doc_id"]], "05_right")
    save(z.loc[z._merge.eq("left_only"), keys], "05_left")
    a = z[~others].copy().sort_values(keys).reset_index(drop=True)
    for col in keys:
        a[col] = a[col].astype(w[col].dtype)
    for col in w.columns:
        if pd.api.types.is_bool_dtype(w[col]):
            check(a[col].notna().all(), "左侧逻辑值缺失 " + col)
            a[col] = a[col].astype(w[col].dtype)
    pd.testing.assert_frame_equal(
        a[w.columns], w.sort_values(keys).reset_index(drop=True), check_exact=True
    )
    check(len(a) == len(r) and a.gate.eq("可计算").eq(a.eligible_pdf).all(), "原件可用标记改变")
    for k in ["pair", "change_ready", "ready7", "ready9"]:
        a[k] = a[k].eq(True).fillna(False)
    a["full12"] = a.ready9 & a.change_ready
    a["rows"] = 1
    a["pdf_known"] = a.doc_id.notna()
    a["observed7"] = a[BASE7].notna().any(axis=1)
    a["cash_both"] = a[NAMES[7:]].notna().all(axis=1)
    a["paired_in_panel"] = a.change_ready & a.prev_doc_id.isin(a.doc_id.dropna())
    a["held_for_history"] = a.ready9 & ~a.before_risk
    check(
        (a.ready9 & a.before_risk).sum() + a.held_for_history.sum() == a.ready9.sum(),
        "暂扣数量",
    )
    for i in (1, 2):
        a["check" + str(i)] = a.ready9 & a.before_risk & a[f"w{i}_end"].le(r.source_end.min())
        a["candidate" + str(i)] = a["check" + str(i)] & a[f"w{i}_hit"]
    a["proxy9"] = (
        r.sort_values(keys).reset_index(drop=True)[[s[1] for s in SPEC]].notna().all(axis=1)
    )
    check(
        r.sort_values(keys)[keys]
        .reset_index(drop=True)
        .astype(str)
        .equals(a[keys].astype(str)),
        "数据库代理键",
    )
    cols = [
        "rows",
        "strict_time",
        "proxy9",
        "pdf_known",
        "eligible_pdf",
        "db_clear_before",
        "observed7",
        "ready7",
        "cash_both",
        "ready9",
        "pair",
        "change_ready",
        "paired_in_panel",
        "full12",
        "held_for_history",
        "check1",
        "candidate1",
        "check2",
        "candidate2",
        "approved_for_model",
    ]
    emit(count(a, ["year"], cols), "05_panel")
    print(a[cols].sum().to_dict())
    # 对照接口保留同样本缺失。完整案例只是单列诊断，不能据完整度重选训练集。
    for tag, mask in [("verified", a.eligible_pdf), ("complete", a.ready9)]:
        idx = keys + ["y1", "y2_plan", "y2_team", "approved_for_model"]
        small = a.loc[mask, idx + BASE7]
        large = a.loc[mask, idx + NAMES]
        unique(small, keys)
        pd.testing.assert_frame_equal(small, large[small.columns], check_exact=True)
        save(small, "05_" + tag + "_7")
        save(large, "05_" + tag + "_9")
    save(a.drop(columns="_merge"), "05_joint")
    save(t, "05_reports")
    emit(
        t[
            [
                "case_id",
                "year",
                "role",
                "gate",
                "opening_tag",
                "available",
                "ready7",
                "ready9",
                "pair",
                "change_ready",
                "pair_reason",
            ]
        ],
        "05_cases",
    )
    missing = []
    for name, df in [
        ("20例当期", t[t.role.eq("annual")]),
        ("底表有原件", a[a.pdf_known]),
        ("合并原报且早于", a[a.eligible_pdf]),
        ("全底表", a),
    ]:
        for k in NAMES:
            for reason, n in df[k + "_why"].fillna("未核原件").value_counts().items():
                missing.append(
                    dict(scope=name, field=k, reason=reason, n=n, denominator=len(df))
                )
    reasons = pd.DataFrame(missing)
    check(
        (
            reasons.groupby(["scope", "field"]).n.sum()
            == reasons.groupby(["scope", "field"]).denominator.first()
        ).all(),
        "缺失归因不闭合",
    )
    emit(reasons, "05_reasons")
    dictionary = pd.DataFrame(SPEC, columns=["field", "prior_field", "meaning", "formula"])
    dictionary["block"] = ["基础"] * 7 + ["现金流"] * 2
    dictionary["unit"] = ["小数"] * 4 + ["次", "小数", "百万元取自然对数", "小数", "小数"]
    emit(dictionary, "05_fields")


if __name__ == "__main__":
    unit_tests()
    v, amounts = process()
    compare(v)
    panel(changes(v, amounts))
