# -*- coding: utf-8 -*-
"""
步骤10：稳健性与扩展分析（v1.4 严格早于 + 严格错期 + train+valid 重拟合）

输出：机器学习-lpc-稳健性与扩展分析.csv

主分析口径（步骤3—8）：
  - 样本：沪深主板非金融 A 股（含原中小板），剔除 v1.3 退出名单（2014 前已戴帽的 422 家）
  - 时点：严格早于（仅提前公布；当日公布剔除）；对照组保留 4/30 日终当日
  - W2：主口径首年已首次 ST 记 0；条件口径剔除首年已 ST 与 D1 前已退市
  - 特征：9 项（7 基础 + 2 现金流），逻辑回归为主模型
  - 选参：C 始终用 7 项基础组在验证集按 AP 选定，再固定沿用给 9/12 项
  - 同分/排序不影响本步骤 AP

本步骤逐一切换以下设定并报告测试集 AP / ROC-AUC：
  A. 样本范围  ：主样本 vs 含双创全样本 vs 仅双创子样本（均剔除退出名单）
  B. 披露时点  ：主口径（当日保留）vs 严格早于（剔除当日公布）
  C. W2 定义    ：主口径（首年已 ST 记 0）vs 条件口径（剔除首年已 ST 且 D1 前在险）
  D. W2 切分    ：主口径（2018/2020 留空档）vs 无空档对照
  E. 特征集     ：7 项基础 / 9 项主模型 / 12 项扩展（含 3 项变化量）

模型设定与步骤3/6/7 一致：LR（7 项基础组验证集选 C 后固定）、RF（200 树、
min_samples_leaf=20，max_depth ∈ {3,5} 验证集选优）；预处理只在训练集拟合。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
SEED = 42
C_GRID = [0.1, 1.0, 10.0]
DEPTH_GRID = [3, 5]
N_TREES = 200
MIN_LEAF = 20

F7 = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
F9 = F7 + ["ocf_ta", "ocf_td"]
F12 = F9 + ["d_roa", "d_lev", "d_ocf_ta"]

W1 = ("W1", "w1_label", "w1_split")
W2 = ("W2", "w2_label", "w2_split")


def safe_ap(y, s):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, s))


def safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


class Prep:
    """只在训练集拟合的分位数缩尾/中位数填补/标准化。"""

    def __init__(self, X, tr):
        Xtr = X[tr]
        self.lower = Xtr.quantile(0.01)
        self.upper = Xtr.quantile(0.99)
        self.median = Xtr.median()
        self.scaler = StandardScaler().fit(self._clean(Xtr))

    def _clean(self, d):
        return d.fillna(self.median).clip(self.lower, self.upper, axis=1)

    def transform(self, d):
        return self.scaler.transform(self._clean(d))


def select_c(sub, label_col, split_col):
    """7 项基础组在验证集按 AP 选 C（v1.3 规则），返回 (best_c, best_ap)。"""
    y = sub[label_col].astype(int).to_numpy()
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    X = sub[F7].astype(float)
    prep = Prep(X, tr)
    Xtr_s, Xva_s = prep.transform(X[tr]), prep.transform(X[va])
    # 注意：Prep 构造时只用训练集拟合；上面先 fit 再取 transform(X[tr])，一致。
    best_c, best_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xtr_s, y[tr])
        ap = safe_ap(y[va], clf.predict_proba(Xva_s)[:, 1])
        if not np.isnan(ap) and ap > best_ap:
            best_ap, best_c = ap, c
    return best_c, best_ap


def run_lr(sub, label_col, split_col, feats):
    y = sub[label_col].astype(int).to_numpy()
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()
    trv = tr | va
    best_c, base_ap = select_c(sub, label_col, split_col)
    X = sub[feats].astype(float)
    # 选参阶段：训练集拟合、验证集评价
    prep = Prep(X, tr)
    clf_sel = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_sel.fit(prep.transform(X[tr]), y[tr])
    p_va = clf_sel.predict_proba(prep.transform(X[va]))[:, 1]
    # 选参冻结后在 train+valid 重拟合
    prep2 = Prep(X, trv)
    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(prep2.transform(X[trv]), y[trv])
    p_te = clf.predict_proba(prep2.transform(X[te]))[:, 1]
    return {"AP_valid": safe_ap(y[va], p_va), "AP_base_valid": base_ap,
            "AP_test": safe_ap(y[te], p_te),
            "AUC_test": safe_auc(y[te], p_te), "超参": f"C={best_c}（7项基础组选定；train+valid重拟合）"}


def run_rf(sub, label_col, split_col, feats):
    y = sub[label_col].astype(int).to_numpy()
    X = sub[feats].astype(float)
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()
    trv = tr | va
    med = X[tr].median()
    Xtr_f, Xva_f = X[tr].fillna(med), X[va].fillna(med)
    best_d, best_ap = None, -np.inf
    for d in DEPTH_GRID:
        rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=d,
                                    min_samples_leaf=MIN_LEAF,
                                    random_state=SEED, n_jobs=-1)
        rf.fit(Xtr_f, y[tr])
        ap = safe_ap(y[va], rf.predict_proba(Xva_f)[:, 1])
        if not np.isnan(ap) and ap > best_ap:
            best_ap, best_d = ap, d
    med2 = X[trv].median()
    rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=best_d,
                                min_samples_leaf=MIN_LEAF,
                                random_state=SEED, n_jobs=-1)
    rf.fit(X[trv].fillna(med2), y[trv])
    p_te = rf.predict_proba(X[te].fillna(med2))[:, 1]
    return {"AP_valid": best_ap, "AP_test": safe_ap(y[te], p_te),
            "AUC_test": safe_auc(y[te], p_te), "超参": f"max_depth={best_d}（train+valid重拟合）"}


def evaluate(df, cat, scheme, window_tuple, feats, model, note=""):
    window, label_col, split_col = window_tuple
    sub = df[df[split_col].isin(["train", "valid", "test"]) & df[label_col].notna()].copy()
    if len(sub) == 0:
        return None
    tr = sub[split_col] == "train"
    va = sub[split_col] == "valid"
    te = sub[split_col] == "test"
    yte = sub.loc[te, label_col].astype(int)
    ytr = sub.loc[tr, label_col].astype(int)
    yva = sub.loc[va, label_col].astype(int)
    if ytr.nunique() < 2 or yva.nunique() < 2:
        res = {"AP_valid": np.nan, "AP_test": np.nan, "AUC_test": np.nan,
               "超参": "训练/验证集单一类别，未建模"}
    else:
        fn = run_lr if model == "逻辑回归" else run_rf
        res = fn(sub, label_col, split_col, feats)
    return {
        "分析类别": cat, "方案": scheme, "window": window,
        "特征数": len(feats), "模型": model,
        "训练集n": int(tr.sum()), "训练集正例": int(sub.loc[tr, label_col].sum()),
        "验证集n": int(va.sum()), "验证集正例": int(sub.loc[va, label_col].sum()),
        "测试集n": int(te.sum()), "测试集正例": int(yte.sum()),
        "测试正例率": round(float(yte.mean()), 4) if len(yte) else np.nan,
        "验证集AP": round(res["AP_valid"], 4) if not np.isnan(res["AP_valid"]) else np.nan,
        "测试集AP": round(res["AP_test"], 4) if not np.isnan(res["AP_test"]) else np.nan,
        "测试集ROC_AUC": round(res["AUC_test"], 4) if not np.isnan(res["AUC_test"]) else np.nan,
        "选定超参": res["超参"], "说明": note,
    }


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv")
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    main_flag = df["in_main_sample"].astype(bool)
    excl_flag = df["is_excluded_pre2014"].astype(bool)
    main_df = df[main_flag].copy()
    all_df = df[~excl_flag].copy()                         # 含双创，剔退出名单
    gem_df = df[(~excl_flag) & (~df["is_main_board"].astype(bool))].copy()

    # 对照口径：4/30 日终保留当日公布（使用步骤2 的 *_eod 标签列；仅作稳健性）
    eod_df = main_df.copy()
    for main_col, eod_col in [("w1_label", "w1_label_eod"), ("w2_label", "w2_label_eod"),
                              ("w2_label_excl", "w2_label_excl_eod")]:
        eod_df[main_col] = main_df[eod_col]
    same_day = main_df["disclosure_status"] == "当日公布"
    print(f"主样本: {len(main_df)} 行/{main_df['listed_co_id'].nunique()} 主体；"
          f"主口径严格早于，主样本剔除当日公布 {same_day.sum()} 行（eod 列仅作对照）")
    print(f"含双创全样本（剔退出名单）: {len(all_df)} 行；仅双创: {len(gem_df)} 行")

    rows = []
    both = [W1, W2]
    cases = [
        # (类别, 方案, 数据, 窗口, 特征, 说明)
        ("A 样本范围", "主样本：沪深主板非金融", main_df, both, F9, "主分析基准（严格早于；剔422家退出名单）"),
        ("A 样本范围", "扩展：含创业板+科创板", all_df, both, F9, "沪深主板+双创非金融（剔退出名单）"),
        ("A 样本范围", "仅双创子样本", gem_df, both, F9, "创业板+科创板，仅供参考"),
        ("B 披露时点", "主口径：严格早于（剔除当日公布）", main_df, both, F9, "基准（公布日 < 4/30 决策日）"),
        ("B 披露时点", "对照：4/30 日终保留当日", eod_df, both, F9, "稳健性对照（旧主口径）"),
        ("C 第二窗口定义", "主口径：首年已ST记0", main_df, [W2], F9, "原方案"),
        ("C 第二窗口定义", "条件口径：剔除首年已ST与D1前退市", main_df,
         [("W2", "w2_label_excl", "w2_split")], F9, "补充分析（D1时仍在险且未首次ST）"),
        ("E 特征集", "7 项基础", main_df, both, F7, "H1"),
        ("E 特征集", "9 项主模型（7+2现金流）", main_df, both, F9, "H2 主检验"),
        ("E 特征集", "12 项扩展（+3变化量）", main_df, both, F12, "H3 扩展"),
    ]
    total = sum(len(windows) for _, _, _, windows, _, _ in cases) * 2
    done = 0
    for cat, scheme, data, windows, feats, note in cases:
        for wt in windows:
            for model in ["逻辑回归", "随机森林"]:
                r = evaluate(data, cat, scheme, wt, feats, model, note)
                if r:
                    rows.append(r)
                done += 1
                print(f"  [{done}/{total}] {cat} | {scheme} | {wt[0]} | {model}"
                      + (f" -> AP={r['测试集AP']:.4f}" if r and not pd.isna(r['测试集AP']) else ""))

    out = pd.DataFrame(rows)
    out_path = OUT / "机器学习-lpc-稳健性与扩展分析.csv"
    out.to_csv(out_path, index=False)
    print(f"\n已生成: {out_path}（{len(out)} 行）")

    # 控制台摘要：只打印 LR 主结果
    lr = out[out["模型"] == "逻辑回归"]
    for cat in lr["分析类别"].unique():
        print(f"\n===== {cat}（逻辑回归）=====")
        r = lr[lr["分析类别"] == cat][["方案", "window", "特征数", "训练集n", "测试集n", "测试集正例",
                                      "测试正例率", "测试集AP", "测试集ROC_AUC", "选定超参"]]
        print(r.to_string(index=False))


if __name__ == "__main__":
    main()
