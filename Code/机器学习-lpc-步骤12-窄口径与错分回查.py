# -*- coding: utf-8 -*-
"""
步骤12：窄口径（财务类 *ST）共享逻辑回归另拟合 + 宽口径主模型错分回查 + 规则过渡年度构成
（2026-12-21 补做；只新增输出，不改动步骤 1—11 任何结果）

输入：
  机器学习-lpc-建模表_带标签.csv（步骤2）
  机器学习-lpc-预测分数.csv（步骤3，取宽口径主模型 score_lr 原分数作对照）
  data/processed/st_first_events.csv（540 事件表，原因分类与公告/生效日）
输出：
  机器学习-lpc-窄口径财务类检验.csv
  机器学习-lpc-错分回查_汇总.csv
  机器学习-lpc-错分回查_代表案例.csv
  机器学习-lpc-规则过渡_年度原因构成.csv

口径（窄口径）：
  - 样本 = 主样本切分内有效行（与宽口径相同），仅「财务类」首次警示计正例；
  - 窗内首次警示但原因为 其他/规范类/混合 的行视为竞争事件，从训练/验证/测试剔除；
  - 其余（窗内无事件）保持 0；W2 主口径中首年已 ST 记 0 的处理沿用宽口径。
  - 选参阶段训练集拟合；选参冻结后在 train+valid 上重拟合（ML1 流程）。
  - v1.4：严格早于口径 + 严格错期固定切分（标签列由步骤2 产出）。
  - 模型与主分析共享：9 项特征（7 基础 + 2 现金流）、L2 逻辑回归、C∈{0.1,1,10}
    由 7 项基础组在验证集按 AP 选定后固定给 9 项、预处理仅在训练集拟合、
    同分按证券代码升序。
环境说明：
  本机无 scikit-learn，L2 逻辑回归用 scipy L-BFGS-B 直接最小化与
  sklearn LogisticRegression 相同的目标 0.5*||w||^2 + C*sum(log(1+exp(-y*z)))
  （截距不惩罚，y∈{-1,1}）；AP 按阈值分组、AUC 按平均秩计算，与 sklearn 定义一致。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "data" / "processed"
SEED = 42
C_GRID = [0.1, 1.0, 10.0]

FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES = FEATURES_BASE + ["ocf_ta", "ocf_td"]

# (window, label_col, split_col, 窗口终点相对评分日的年数)
WINDOWS = [("W1", "w1_label", "w1_split", 1), ("W2", "w2_label", "w2_split", 2)]


# ---------------------------------------------------------------- 指标实现

def ap_score(y, s):
    """Average Precision（阈值分组积分，等价 sklearn.average_precision_score）。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos = y.sum()
    if pos == 0:
        return np.nan
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    # 按不同分数分组，取每组末尾的累计 TP 与名义阈值
    uniq, first_idx = np.unique(-ss, return_index=True)  # -s 升序 => s 降序
    ends = np.r_[first_idx[1:] - 1, len(ss) - 1]
    tp = np.cumsum(ys)[ends]
    precision = tp / (ends + 1)
    recall = tp / pos
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)


def auc_score(y, s):
    """ROC-AUC（平均秩，处理同分）。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    npos, nneg = y.sum(), len(y) - y.sum()
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ---------------------------------------------------------------- L2 逻辑回归

def fit_logistic(X, y, C):
    """最小化 0.5*||w||^2 + C*sum(log(1+exp(-y*(Xw+b))))，截距不惩罚。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n, p = X.shape
    ysign = np.where(y == 1, 1.0, -1.0)

    def obj_grad(params):
        w, b = params[:p], params[p]
        z = X @ w + b
        # log(1+exp(-y*z)) 稳定写法
        loss = np.logaddexp(0.0, -ysign * z).sum()
        f = 0.5 * w @ w + C * loss
        prob_wrong = 1.0 / (1.0 + np.exp(np.clip(ysign * z, -40, 40)))  # sigmoid(-y*z)
        g = -C * (ysign * prob_wrong)
        gw = w + X.T @ g
        gb = g.sum()
        return f, np.r_[gw, gb]

    x0 = np.zeros(p + 1)
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-9})
    if not res.success:
        raise RuntimeError(f"L-BFGS-B 未收敛: {res.message}")
    return res.x[:p], res.x[p]


def predict_logistic(X, w, b):
    z = np.asarray(X, dtype=float) @ w + b
    return 1.0 / (1.0 + np.exp(-z))


def fit_preprocess(X_train):
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    Xf = X_train.fillna(median).clip(lower, upper, axis=1)
    mu = Xf.mean()
    sd = Xf.std(ddof=0).replace(0, 1.0)
    return lower, upper, median, mu, sd


def transform(X, lower, upper, median, mu, sd):
    return ((X.fillna(median).clip(lower, upper, axis=1)) - mu) / sd


# ---------------------------------------------------------------- 窄口径检验

def quota_eval(y, s, years, q=0.05):
    """按年取前 ceil(n_year*q) 名，返回 k、命中 TP 与指标。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    years = np.asarray(years)
    tp = 0
    k = 0
    for yr in np.unique(years):
        idx = np.where(years == yr)[0]
        kk = int(np.ceil(len(idx) * q))
        order = sorted(idx, key=lambda i: (-s[i], i))
        top = order[:kk]
        tp += int(y[top].sum())
        k += kk
    pos = int(y.sum())
    n = len(y)
    prec = tp / k if k else 0.0
    rec = tp / pos if pos else np.nan
    lift = prec / (pos / n) if pos else np.nan
    return k, tp, prec, rec, lift


def narrow_window(df, window, label_col, split_col, broad_scores):
    mask = df[split_col].isin(["train", "valid", "test"]) & df[label_col].notna()
    sub_b = df[mask].copy()

    # 竞争事件：窗内首次警示但非财务类
    is_pos_b = sub_b[label_col] == 1
    competing = is_pos_b & (sub_b["first_st_reason"] != "财务类")
    sub = sub_b[~competing].copy()
    sub["y_narrow"] = ((sub[label_col] == 1) & (sub["first_st_reason"] == "财务类")).astype(int)

    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()
    y = sub["y_narrow"].to_numpy()

    # 1) 7 项基础组在窄口径验证集选 C
    lo, hi, med, mu, sd = fit_preprocess(sub.loc[tr, FEATURES_BASE].astype(float))
    Xb = transform(sub[FEATURES_BASE].astype(float), lo, hi, med, mu, sd)
    best_c, best_val = None, -np.inf
    val_aps = {}
    for c in C_GRID:
        w, b = fit_logistic(Xb[tr], y[tr], c)
        ap_v = ap_score(y[va], predict_logistic(Xb[va], w, b))
        val_aps[c] = ap_v
        if ap_v > best_val:
            best_val, best_c = ap_v, c

    # 2) 9 项窄口径逻辑回归（固定 C；选参阶段训练集拟合，之后 train+valid 重拟合）
    lo, hi, med, mu, sd = fit_preprocess(sub.loc[tr, FEATURES].astype(float))
    Xall_sel = transform(sub[FEATURES].astype(float), lo, hi, med, mu, sd)
    # 选参阶段模型的验证 AP（仅留档核对；测试分数用重拟合模型）
    wsel, bsel = fit_logistic(Xall_sel[tr], y[tr], best_c)
    ap9_val_sel = ap_score(y[va], predict_logistic(Xall_sel[va], wsel, bsel))
    trv = tr | va
    lo2, hi2, med2, mu2, sd2 = fit_preprocess(sub.loc[trv, FEATURES].astype(float))
    Xall = transform(sub[FEATURES].astype(float), lo2, hi2, med2, mu2, sd2)
    wn, bn = fit_logistic(Xall[trv], y[trv], best_c)
    s_narrow = predict_logistic(Xall, wn, bn)

    # 3) 对照分数：M0 常数、M1 -ROA、宽口径原分数（不重训）
    s_m0 = np.full(len(sub), float(y[tr].mean()))
    s_m1 = -sub["roa"].astype(float).fillna(med2["roa"]).to_numpy()
    s_broad = broad_scores.reindex(pd.MultiIndex.from_frame(
        sub[["listed_co_id", "year"]])).to_numpy()
    assert not np.isnan(s_broad).any(), "宽口径分数缺失"

    models = [
        ("M0_常数分数", s_m0, "训练集窄口径正例率（常数）"),
        ("M1_-ROA", s_m1, "单指标 −ROA（训练集中位数填补）"),
        ("M2_宽口径逻辑回归(原分数,不重训)", s_broad, "宽口径 9 项 LR 分数直接用于窄口径正例"),
        ("M2n_窄口径逻辑回归(另拟合)", s_narrow, f"9 项 LR，C={best_c}（7 项基础组窄口径验证集 AP={best_val:.4f} 选定；train+valid 重拟合，选参阶段 9 项验证 AP={ap9_val_sel:.4f}）"),
    ]

    rows = []
    for name, s, note in models:
        yt, st, yrt = y[te], s[te], sub.loc[te, "year"].to_numpy()
        k, tp, prec, rec, lift = quota_eval(yt, st, yrt, 0.05)
        rows.append({
            "window": window, "model": name,
            "训练集正例": int(y[tr].sum()), "验证集正例": int(y[va].sum()), "测试集正例": int(yt.sum()),
            "测试集样本": int(te.sum()), "测试集正例率": round(float(yt.mean()), 4),
            "测试集AP": round(ap_score(yt, st), 4),
            "ROC_AUC": round(auc_score(yt, st), 4),
            "前5%名额k": int(k), "命中TP": int(tp),
            "查准率": round(prec, 4),
            "召回率": round(rec, 4) if not np.isnan(rec) else np.nan,
            "lift": round(float(lift), 2) if not np.isnan(lift) else np.nan,
            "备注": note,
        })

    aux = {
        "window": window, "宽口径样本": len(sub_b), "竞争事件剔除": int(competing.sum()),
        "窄口径样本": len(sub), "窄口径正例": int(y.sum()),
        "训练正例": int(y[tr].sum()), "验证正例": int(y[va].sum()), "测试正例": int(y[te].sum()),
        "C选定": best_c, "验证AP各C": {str(k): round(float(v), 4) for k, v in val_aps.items()},
    }
    return rows, aux, sub, y, s_narrow


# ---------------------------------------------------------------- 错分回查

def misclass_audit(df, wide, ev):
    # 特征与事件信息
    feat_cols = ["listed_co_id", "year", "symbol", "short_name", "roa", "opm", "lev",
                 "wc_ta", "aturn", "rev_growth", "size", "ocf_ta", "ocf_td",
                 "first_st_reason"]
    f = df[feat_cols].copy()
    f["symbol"] = f["symbol"].astype(str).str.zfill(6)
    t = wide[(wide["口径"] == "主口径") & (wide["model"] == "M2_逻辑回归")].copy()
    t["symbol"] = t["symbol"].astype(str).str.zfill(6)
    t = t.merge(f.drop(columns=["symbol", "short_name"]),
                on=["listed_co_id", "year"], how="left")
    t["dt"] = pd.to_datetime(t["dt"])

    # 540 事件表：公司终身首次警示年份（用于判断 FP 是否「延后戴帽」）
    evm = ev[["listed_co_id", "first_st_date", "first_st_year", "reason_class"]].copy()
    evm["ev_date"] = pd.to_datetime(evm["first_st_date"])
    t = t.merge(evm[["listed_co_id", "ev_date", "first_st_year", "reason_class"]],
                on="listed_co_id", how="left")

    sum_rows, case_rows = [], []
    for window, years_lag in [("W1", 1), ("W2", 2)]:
        tw = t[t["window"] == window].copy()
        tw["win_end"] = tw["dt"] + pd.DateOffset(years=years_lag)
        fp = tw[(tw["label"] == 0) & (tw["flag_5pct"] == 1)].copy()
        fn = tw[(tw["label"] == 1) & (tw["flag_5pct"] == 0)].copy()
        tp = tw[(tw["label"] == 1) & (tw["flag_5pct"] == 1)].copy()
        pos = tw[tw["label"] == 1].copy()

        # FP 中「窗口结束后至 2025 才首次戴帽」与「截至 2025 未戴帽」
        fp_later = fp[fp["ev_date"] > fp["win_end"]]
        fp_never = fp[fp["ev_date"].isna()]
        # FN 原因构成
        fn_reason = fn["reason_class"].fillna(fn["first_st_reason"]).value_counts().to_dict()
        fn_fin = fn[fn["first_st_reason"] == "财务类"]

        sum_rows.append({
            "window": window, "测试样本": len(tw),
            "前5%名额": int(tw["flag_5pct"].sum()),
            "命中TP": len(tp), "误报FP": len(fp), "漏报FN": len(fn),
            "正例数": len(pos),
            "FP_窗口后至2025才戴帽_行": int((fp["ev_date"] > fp["win_end"]).sum()),
            "FP_窗口后至2025才戴帽_家": int(fp["listed_co_id"][fp["ev_date"] > fp["win_end"]].nunique()),
            "FP_首年已ST记0_行": int(((fp["ev_date"] <= fp["win_end"]) & fp["ev_date"].notna()).sum()),
            "FP_截至2025未戴帽_行": int(fp["ev_date"].isna().sum()),
            "FP_截至2025未戴帽_家": int(fp["listed_co_id"][fp["ev_date"].isna()].nunique()),
            "FN_财务类": int(fn_reason.get("财务类", 0)),
            "FN_其他": int(fn_reason.get("其他", 0)),
            "FN_规范类": int(fn_reason.get("规范类", 0)),
            "FN_混合": int(fn_reason.get("混合", 0)),
            "FN财务类_ROA中位": round(float(fn_fin["roa"].median()), 4),
            "FN财务类_lev中位": round(float(fn_fin["lev"].median()), 3),
            "FN财务类_营收增速中位": round(float(fn_fin["rev_growth"].median()), 4),
            "TP财务类_ROA中位": round(float(tp[tp["first_st_reason"] == "财务类"]["roa"].median()), 4),
            "TP财务类_lev中位": round(float(tp[tp["first_st_reason"] == "财务类"]["lev"].median()), 3),
            "FP_ROA中位": round(float(fp["roa"].median()), 4),
            "FP_lev中位": round(float(fp["lev"].median()), 3),
        })

        def add_case(row, kind):
            is_fp = kind.startswith("FP")
            if is_fp:
                later = (not pd.isna(row["ev_date"])) and (row["ev_date"] > row["win_end"])
                if later:
                    note = (f"前5%名额、得分排在当年第{int(row['rank_in_year'])}；次年未在窗口内戴帽，"
                            f"但于 {row['ev_date'].date()} 首次戴帽（{row['reason_class']}），属时点延后而非完全误判")
                elif pd.isna(row["ev_date"]):
                    note = (f"前5%名额、得分排在当年第{int(row['rank_in_year'])}；"
                            f"截至 2025 年末未首次戴帽，为真误报")
                else:
                    note = f"前5%名额、得分排在当年第{int(row['rank_in_year'])}；首次戴帽 {row['ev_date'].date()}"
            else:
                note = (f"得分排当年第{int(row['rank_in_year'])}/{int(row['n_in_year'])}（未进前5%）；"
                        f"{row['first_st_date']} 首次戴帽（{row['first_st_reason']}）")
            case_rows.append({
                "window": window, "year": int(row["year"]), "symbol": row["symbol"],
                "short_name": row["short_name"], "类型": kind,
                "rank_in_year": int(row["rank_in_year"]), "n_in_year": int(row["n_in_year"]),
                "score": round(float(row["score"]), 4),
                "label": int(row["label"]),
                "first_st_date": row["first_st_date"],
                "reason": row["first_st_reason"],
                "roa": round(float(row["roa"]), 4) if not pd.isna(row["roa"]) else np.nan,
                "lev": round(float(row["lev"]), 3) if not pd.isna(row["lev"]) else np.nan,
                "ocf_ta": round(float(row["ocf_ta"]), 4) if not pd.isna(row["ocf_ta"]) else np.nan,
                "rev_growth": round(float(row["rev_growth"]), 4) if not pd.isna(row["rev_growth"]) else np.nan,
                "size": round(float(row["size"]), 3) if not pd.isna(row["size"]) else np.nan,
                "回查备注": note,
            })

        # 代表性案例：FP 取「得分最高」与「延后戴帽中最靠前」各 1；FN 取「紧邻名额线外」与「财务类里得分最低」各 1
        fp_top = fp.sort_values(["year", "rank_in_year"]).iloc[0]
        add_case(fp_top, "FP_得分最高")
        if len(fp_later):
            fl = fp_later.sort_values(["year", "rank_in_year"]).iloc[0]
            if fl.name != fp_top.name:
                add_case(fl, "FP_延后戴帽")
        # FN：名额线外第一（rank 最小）
        fn_near = fn.sort_values(["year", "rank_in_year"]).iloc[0]
        if fn_near["first_st_reason"] == "财务类":
            add_case(fn_near, "FN_紧邻名额线外")
        else:
            fn_fin_near = fn_fin.sort_values(["year", "rank_in_year"]).iloc[0]
            add_case(fn_fin_near, "FN_紧邻名额线外")
        # FN 财务类里得分最低（rank 最大）
        fn_low = fn_fin.sort_values(["year", "rank_in_year"], ascending=[True, False]).iloc[0]
        add_case(fn_low, "FN_财务类得分最低")
        # 若 FN 中非财务类占比高，补 1 例其他原因漏报（非财务类里排名最靠后）
        fn_oth = fn[fn["first_st_reason"] != "财务类"]
        if len(fn_oth):
            fo = fn_oth.sort_values(["year", "rank_in_year"], ascending=[True, False]).iloc[0]
            add_case(fo, "FN_非财务类漏报")

    return pd.DataFrame(sum_rows), pd.DataFrame(case_rows)


# ---------------------------------------------------------------- 规则过渡

def rule_transition(ev):
    # 年度归集口径与表 2-3 一致：按首次警示生效年度（first_st_change_year）封口
    ev = ev.copy()
    ev["year"] = ev["first_st_change_year"].astype(int)
    ct = pd.crosstab(ev["year"], ev["reason_class"])
    for col in ["财务类", "其他", "规范类", "混合"]:
        if col not in ct:
            ct[col] = 0
    ct = ct[["财务类", "其他", "规范类", "混合"]]
    ct["合计"] = ct.sum(axis=1)
    ct["财务类占比"] = (ct["财务类"] / ct["合计"]).round(4)
    ev["star"] = ev["short_name_st"].astype(str).str.contains(r"\*ST", na=False)
    star = ev.groupby("year")["star"].mean().round(4)
    ct["含*ST标志占比"] = star
    ct = ct.reset_index().rename(columns={"year": "年度"})
    ev["period"] = np.where(ev["year"] <= 2020, "2014—2020", "2021—2025")
    period = pd.crosstab(ev["period"], ev["reason_class"]).reindex(
        ["2014—2020", "2021—2025"]).fillna(0).astype(int)
    period["合计"] = period.sum(axis=1)
    for col in ["财务类", "其他", "规范类", "混合"]:
        period[col + "_占比"] = (period[col] / period["合计"]).round(3)
    return ct, period.reset_index().rename(columns={"index": "期间"})


# ---------------------------------------------------------------- 入口

def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv", dtype={"symbol": str})
    df["symbol"] = df["symbol"].str.zfill(6)
    df = df[df["in_main_sample"].astype(bool)].copy()
    print(f"主样本: {len(df)} 行 / {df['listed_co_id'].nunique()} 家")

    ps = pd.read_csv(OUT / "机器学习-lpc-预测分数.csv", dtype={"symbol": str})
    ps["symbol"] = ps["symbol"].str.zfill(6)

    all_rows, aux_list = [], []
    for window, label_col, split_col, _ in WINDOWS:
        b = ps[ps["window"] == window].set_index(["listed_co_id", "year"])["score_lr"]
        rows, aux, _, _, _ = narrow_window(df, window, label_col, split_col, b)
        all_rows += rows
        aux_list.append(aux)
        print(f"\n== {window} 窄口径: 宽口径{aux['宽口径样本']} − 竞争事件{aux['竞争事件剔除']} = {aux['窄口径样本']}；"
              f"正例 {aux['窄口径正例']}（训练/验证/测试 {aux['训练正例']}/{aux['验证正例']}/{aux['测试正例']}）；"
              f"选定 C={aux['C选定']}；验证 AP 各 C={aux['验证AP各C']}")
        for r in rows:
            print(f"  {r['model']:<28s} 测正例 {r['测试集正例']:>3d} AP {r['测试集AP']:.4f} "
                  f"AUC {r['ROC_AUC']:.3f} k={r['前5%名额k']} TP={r['命中TP']} "
                  f"查准 {r['查准率']:.4f} 召回 {r['召回率']:.4f} lift {r['lift']}")

    narrow_df = pd.DataFrame(all_rows)
    narrow_df.to_csv(OUT / "机器学习-lpc-窄口径财务类检验.csv", index=False)

    wide = pd.read_csv(OUT / "机器学习-lpc-宽口径测试预测.csv", dtype={"symbol": str})
    ev = pd.read_csv(DATA / "st_first_events.csv")
    msum, mcase = misclass_audit(df, wide, ev)
    msum.to_csv(OUT / "机器学习-lpc-错分回查_汇总.csv", index=False)
    mcase.to_csv(OUT / "机器学习-lpc-错分回查_代表案例.csv", index=False, encoding="utf-8-sig")
    print("\n== 错分回查汇总")
    print(msum.to_string())
    print("\n== 代表案例")
    print(mcase[["window", "year", "symbol", "short_name", "类型", "rank_in_year",
                 "score", "reason", "roa", "lev", "回查备注"]].to_string())

    ct, period = rule_transition(ev)
    ct.to_csv(OUT / "机器学习-lpc-规则过渡_年度原因构成.csv", index=False)
    print("\n== 规则过渡：年度原因构成")
    print(ct.to_string(index=False))
    print("\n== 分期间")
    print(period.to_string(index=False))

    print("\n已生成：窄口径财务类检验.csv / 错分回查_汇总.csv / 错分回查_代表案例.csv / 规则过渡_年度原因构成.csv")


if __name__ == "__main__":
    main()
