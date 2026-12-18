# -*- coding: utf-8 -*-
"""
步骤11：提前期曲线（H1 / H2 / H3）【v1.3 422 口径；不改特征、不改模型，仅延长标签窗口】

输入：机器学习-lpc-建模表_带标签.csv（步骤2 产出；含 w1_label / w2_label / w2_split 等）
输出：
  机器学习-lpc-提前期曲线.csv               主交付：H1/H2/H3 × 4 模型（各自切分）
  机器学习-lpc-提前期曲线_指标明细.csv      各自切分 + 共同测试年 2021，含 2%/5% 名额明细与选参
  机器学习-lpc-提前期曲线_共同测试年份.csv  仅共同测试年 2021（统一 W2 切分重训三窗口）
  机器学习-lpc-提前期曲线_年度缺失.csv      H3 逐年可用性（左删失 / 披露异常 / 右删失 / 有效 / 正例）
  机器学习-lpc-提前期曲线_切分汇总.csv      H1/H2/H3 各自切分与共同测试年切分的年份、行数、正例数
  report/figures/fig7_提前期曲线.png        两面板： (a) 各自切分  (b) 共同测试年 2021

定义与口径：
  - H1 = 未来 12 个月内首次 ST      （= 现 W1；w1_label / w1_split）
  - H2 = 第 13—24 个月首次 ST        （= 现 W2 主口径；w2_label / w2_split）
  - H3 = 第 25—36 个月首次 ST        （新增；沿用 W2 时间切分与完整性要求）
  - 事件日沿用 v1.3 主口径的首次 ST 公告日 first_st_date；生效日仅用于事件表年度归集。
  - H3 主口径与 W2 主口径一致：D 时在险、随访满 36 个月的观测中，第 25—36 个月首次 ST
    记 1，其余（含第 1/2 年已首次 ST、退市前无警示）记 0；随访未满 36 个月置空（右删失）。
  - 数据截止 DATA_END = 2025-12-30（STK_ITEMCHANGE 最大日期）。H3 满 36 个月的评分年
    为 2012—2021；2022—2025 年右删失，其中 2022 年是 W2 测试年份之一，整年不可用。
  - 模型、特征（9 项主模型，C 由 7 项基础组验证集 AP 选定后固定）、RF 深度选择、
    同分按六位证券代码升序，全部沿用步骤 7；仅标签窗口变化。
  - 共同测试年 2021：三窗口统一按 W2 切分（train 2014—2017 / valid 2019 / test 2021）
    重训与评价，三窗口共用同一批 2,361 个测试观测，隔离年份与样本构成变化。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DATA_END = pd.Timestamp("2025-12-30")
SEED = 42
C_GRID = [0.1, 1.0, 10.0]
DEPTH_GRID = [3, 5]
N_TREES = 200
MIN_LEAF = 20
QUOTAS = [2, 5]

FEATURES_BASE = ["roa", "opm", "lev", "wc_ta", "aturn", "rev_growth", "size"]
FEATURES = FEATURES_BASE + ["ocf_ta", "ocf_td"]
MODELS = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林"]

SPLIT_W2 = {"train": (2014, 2017), "valid": (2019, 2019), "test": (2021, 2022)}
SPLIT_COMMON = {"train": (2014, 2017), "valid": (2019, 2019), "test": (2021, 2021)}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

COLORS = {"M1_-ROA": "#bf9000", "M2_逻辑回归": "#1f4e79", "M3_随机森林": "#c0504d"}
MODEL_CN = {"M1_-ROA": "M1 −ROA", "M2_逻辑回归": "M2 逻辑回归", "M3_随机森林": "M3 随机森林"}


def split_of(year, spec):
    for k, (lo, hi) in spec.items():
        if lo <= year <= hi:
            return k
    return ""


# ---------------------------------------------------------------- 预处理 / 选参

def fit_preprocess(X_train):
    """缩尾 1%/99% + 中位数填补 + 标准化，全部只在训练集拟合。"""
    lower = X_train.quantile(0.01)
    upper = X_train.quantile(0.99)
    median = X_train.median()
    scaler = StandardScaler()
    scaler.fit(X_train.fillna(median).clip(lower, upper, axis=1))
    return lower, upper, median, scaler


def transform(X, lower, upper, median, scaler):
    return scaler.transform(X.fillna(median).clip(lower, upper, axis=1))


def select_c_base(Xb, y, tr, va):
    """7 项基础组在验证集按 AP 选 C（与步骤 3/6/7 相同规则）。"""
    lo, hi, med, sc = fit_preprocess(Xb[tr])
    Xtr_s = transform(Xb[tr], lo, hi, med, sc)
    Xva_s = transform(Xb[va], lo, hi, med, sc)
    best_c, best_ap = None, -np.inf
    for c in C_GRID:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED)
        clf.fit(Xtr_s, y[tr])
        ap = average_precision_score(y[va], clf.predict_proba(Xva_s)[:, 1])
        if ap > best_ap:
            best_ap, best_c = ap, c
    return best_c, best_ap


# ---------------------------------------------------------------- 单窗口训练与评价

def run_horizon(df, scheme, horizon, label_col, split_col, test_years):
    """在同一套特征/模型/选参/同分规则下训练 4 个模型并评价测试集。"""
    mask = df[split_col].isin(["train", "valid", "test"]) & df[label_col].notna()
    sub = df[mask].copy()
    y = sub[label_col].astype(int).to_numpy()
    tr = (sub[split_col] == "train").to_numpy()
    va = (sub[split_col] == "valid").to_numpy()
    te = (sub[split_col] == "test").to_numpy()

    # 7 项基础组验证集选 C，固定给 9 项主模型
    Xb = sub[FEATURES_BASE].astype(float)
    best_c, base_val_ap = select_c_base(Xb, y, tr, va)

    X = sub[FEATURES].astype(float)
    lower, upper, median, scaler = fit_preprocess(X[tr])
    Xall_s = transform(X, lower, upper, median, scaler)
    Xtr_s = transform(X[tr], lower, upper, median, scaler)

    scores = {}
    base_rate = float(y[tr].mean())
    scores["M0_常数分数"] = np.full(len(sub), base_rate)
    scores["M1_-ROA"] = -X["roa"].fillna(median["roa"]).to_numpy()

    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf.fit(Xtr_s, y[tr])
    scores["M2_逻辑回归"] = clf.predict_proba(Xall_s)[:, 1]

    Xtr_f = X[tr].fillna(median)
    Xva_f = X[va].fillna(median)
    Xall_f = X.fillna(median)
    best_d, best_rf_ap, best_rf = None, -np.inf, None
    for d in DEPTH_GRID:
        rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=d,
                                    min_samples_leaf=MIN_LEAF,
                                    random_state=SEED, n_jobs=-1)
        rf.fit(Xtr_f, y[tr])
        ap = average_precision_score(y[va], rf.predict_proba(Xva_f)[:, 1])
        if ap > best_rf_ap:
            best_rf_ap, best_d, best_rf = ap, d, rf
    scores["M3_随机森林"] = best_rf.predict_proba(Xall_f)[:, 1]

    # 测试集评价：AP、AUC、逐年前 2%/5% 名额（同分按六位证券代码升序，跨年汇总）
    test_year = sub.loc[te, "year"].to_numpy()
    symbol = sub.loc[te, "symbol"].astype(str).str.zfill(6).to_numpy()
    y_te = y[te]
    n_te = int(te.sum())
    pos_te = int(y_te.sum())
    prev = pos_te / n_te if n_te else np.nan
    rows = []
    for model in MODELS:
        sc = scores[model]
        st = sc[te]
        ap = average_precision_score(y_te, st) if 0 < pos_te < n_te else np.nan
        auc = roc_auc_score(y_te, st) if 0 < pos_te < n_te else np.nan
        tdf = pd.DataFrame({"year": test_year, "label": y_te, "score": st, "symbol": symbol})
        tdf = tdf.sort_values(["year", "score", "symbol"],
                              ascending=[True, False, True], kind="stable")
        tdf["rank"] = tdf.groupby("year").cumcount() + 1
        tdf["n_year"] = tdf.groupby("year")["score"].transform("size")
        rec = {
            "口径方案": scheme, "horizon": horizon, "model": model,
            "训练年份": f"{int(sub.loc[tr, 'year'].min())}—{int(sub.loc[tr, 'year'].max())}",
            "训练行数": int(tr.sum()), "训练正例数": int(y[tr].sum()),
            "验证年份": "、".join(str(int(v)) for v in sorted(sub.loc[va, "year"].unique())),
            "验证行数": int(va.sum()), "验证正例数": int(y[va].sum()),
            "测试年份": "、".join(str(int(v)) for v in sorted(np.unique(test_year))),
            "测试行数": n_te, "测试正例数": pos_te,
            "正例率": round(prev, 4),
            "AP": round(float(ap), 4), "ROC_AUC": round(float(auc), 4),
            "选定C": best_c, "基础组验证AP": round(float(base_val_ap), 4),
            "RF深度": best_d, "RF验证AP": round(float(best_rf_ap), 4),
            "样本行数": int(len(sub)), "正例数": int(y.sum()),
            "测试年份说明": test_years,
        }
        for q in QUOTAS:
            k_year = np.ceil(tdf["n_year"] * q / 100.0).astype(int)
            sel = tdf[tdf["rank"] <= k_year]
            hits = int(sel["label"].sum())
            K = int(len(sel))
            prec = hits / K if K else np.nan
            recall_ = hits / pos_te if pos_te else np.nan
            lift = prec / prev if prev else np.nan
            rec.update({
                f"top{q}_k": K, f"top{q}_hits": hits,
                f"top{q}_precision": round(prec, 4) if not np.isnan(prec) else np.nan,
                f"top{q}_recall": round(recall_, 4) if not np.isnan(recall_) else np.nan,
                f"top{q}_lift": round(lift, 3) if not np.isnan(lift) else np.nan,
            })
        rows.append(rec)
    print(f"  [{scheme}/{horizon}] n={len(sub)} pos={int(y.sum())} "
          f"train={int(tr.sum())}/{int(y[tr].sum())} valid={int(va.sum())}/{int(y[va].sum())} "
          f"test={n_te}/{pos_te} C={best_c} depth={best_d} "
          f"AP(LR/RF)={rows[2]['AP']:.4f}/{rows[3]['AP']:.4f}")
    return rows


def build_h3_labels(df):
    """H3（第 25—36 个月首次 ST）标签；与 W2 主口径同样要求评分日在险、随访满 36 个月。"""
    dt = pd.to_datetime(df["dt"])
    ev = pd.to_datetime(df["event"], errors="coerce")
    info_bad = (df["timing_status"] != "正常") | df["disclosure_status"].isin(["晚报", "无披露日"])
    left = ev.notna() & (ev <= dt)
    h3_end = dt + pd.DateOffset(years=3)
    complete = h3_end <= DATA_END
    valid = ~left & ~info_bad & complete
    pos = valid & (ev > dt + pd.DateOffset(years=2)) & (ev <= h3_end)
    h3_label = pd.Series(np.nan, index=df.index)
    h3_label[valid] = 0.0
    h3_label[pos] = 1.0
    return {
        "h3_label": h3_label, "h3_end": h3_end, "h3_complete": complete,
        "h3_valid": valid, "h3_pos": pos, "h3_left": left,
        "h3_info": info_bad & ~left,
    }


def main():
    df = pd.read_csv(OUT / "机器学习-lpc-建模表_带标签.csv", low_memory=False,
                     dtype={"symbol": str, "first_st_date": str})
    df["symbol"] = df["symbol"].str.zfill(6)
    df = df[df["in_main_sample"].astype(bool)].copy()
    print(f"主样本（422 家退出名单口径）：{len(df)} 行 / {df['listed_co_id'].nunique()} 家")
    assert len(df) == 32017 and df["listed_co_id"].nunique() == 2871

    h3 = build_h3_labels(df)
    for k, v in h3.items():
        df[k] = v
    df["h3_split"] = df["year"].map(lambda y: split_of(y, SPLIT_W2))
    df["common_split"] = df["year"].map(lambda y: split_of(y, SPLIT_COMMON))

    # ---- 自检：H1/H2 与现有标签一致；H3 计数符合年表 ----
    for lab, sp, n_exp, pos_exp in [("w1_label", "w1_split", 19682, 314),
                                    ("w2_label", "w2_split", 14485, 255),
                                    ("h3_label", "h3_split", 12077, 244)]:
        s = df[df[sp].isin(["train", "valid", "test"]) & df[lab].notna()]
        assert len(s) == n_exp and int(s[lab].sum()) == pos_exp, (lab, len(s), int(s[lab].sum()))
    assert int(df.loc[df["h3_split"] == "test", "h3_label"].notna().sum()) == 2361
    assert int(df.loc[df["h3_split"] == "test", "h3_label"].sum()) == 46
    print("标签自检通过：H1 19,682/314；H2 14,485/255；H3 12,077/244（test 2,361/46）")

    # ---- 逐年 H3 可用性（互斥拆分，便于报告写清缺失） ----
    year_rows = []
    for y, g in df.groupby("year"):
        total = len(g)
        left = int(g["h3_left"].sum())
        info = int(g["h3_info"].sum())
        right = int((~g["h3_complete"] & ~g["h3_left"] & ~g["h3_info"]).sum())
        valid = int(g["h3_valid"].sum())
        pos = int(g["h3_pos"].sum())
        assert left + info + right + valid == total
        year_rows.append({
            "year": int(y), "主样本行数": total,
            "评分日": str(pd.Timestamp(g["dt"].iloc[0]).date()),
            "36个月随访终点": str(pd.Timestamp(g["h3_end"].iloc[0]).date()),
            "随访满36个月": bool(g["h3_complete"].iloc[0]),
            "左删失_评分日已戴帽": left,
            "披露时点异常": info,
            "右删失_随访未满36个月": right,
            "有效行数": valid, "正例数": pos, "负例数": valid - pos,
            "W2切分": g["h3_split"].iloc[0],
        })
    year_df = pd.DataFrame(year_rows)
    year_df.to_csv(OUT / "机器学习-lpc-提前期曲线_年度缺失.csv", index=False)
    print("\nH3 逐年可用性：")
    print(year_df[["year", "主样本行数", "左删失_评分日已戴帽", "披露时点异常",
                   "右删失_随访未满36个月", "有效行数", "正例数", "随访满36个月"]].to_string(index=False))

    # ---- 六套训练/评价：各自切分 + 共同测试年 2021 ----
    own_specs = [
        ("H1", "w1_label", "w1_split", "2022、2023"),
        ("H2", "w2_label", "w2_split", "2021、2022"),
        ("H3", "h3_label", "h3_split", "2021（2022 右删失）"),
    ]
    detail = []
    print("\n各自切分（H1=W1 切分；H2/H3=W2 切分）：")
    for horizon, lab, sp, note in own_specs:
        detail += run_horizon(df, "各自切分", horizon, lab, sp, note)
    print("\n共同测试年 2021（三窗口统一 W2 切分：train 2014—2017 / valid 2019 / test 2021）：")
    for horizon, lab in [("H1", "w1_label"), ("H2", "w2_label"), ("H3", "h3_label")]:
        detail += run_horizon(df, "共同测试年2021", horizon, lab, "common_split", "2021")

    detail = pd.DataFrame(detail)
    detail.to_csv(OUT / "机器学习-lpc-提前期曲线_指标明细.csv", index=False)

    # ---- 主交付 CSV：列与顺序严格按需求 ----
    main_cols = ["horizon", "model", "样本行数", "正例数", "测试行数", "测试正例数",
                 "AP", "top5_hits", "top5_recall", "top5_lift"]
    main_df = detail[detail["口径方案"] == "各自切分"].copy()
    main_df["model"] = pd.Categorical(main_df["model"], categories=MODELS, ordered=True)
    main_df = main_df.sort_values(["horizon", "model"]).reset_index(drop=True)
    main_df["horizon"] = pd.Categorical(main_df["horizon"], categories=["H1", "H2", "H3"], ordered=True)
    main_df = main_df.sort_values(["horizon", "model"]).reset_index(drop=True)
    main_out = main_df[main_cols].copy()
    main_out.to_csv(OUT / "机器学习-lpc-提前期曲线.csv", index=False)

    # ---- 共同测试年对照 CSV ----
    common_cols = ["horizon", "model", "训练行数", "训练正例数", "验证行数", "验证正例数",
                   "测试行数", "测试正例数", "AP", "top2_hits", "top2_precision", "top2_recall",
                   "top2_lift", "top5_hits", "top5_precision", "top5_recall", "top5_lift",
                   "选定C", "RF深度"]
    common_df = detail[detail["口径方案"] == "共同测试年2021"].copy()
    common_df["model"] = pd.Categorical(common_df["model"], categories=MODELS, ordered=True)
    common_df = common_df.sort_values(["horizon", "model"]).reset_index(drop=True)
    common_df[common_cols].to_csv(OUT / "机器学习-lpc-提前期曲线_共同测试年份.csv", index=False)

    # ---- 切分汇总（各自切分 + 共同测试期） ----
    split_rows = []
    for scheme, specs in [("各自切分", [("H1", "w1_label", "w1_split"),
                                    ("H2", "w2_label", "w2_split"),
                                    ("H3", "h3_label", "h3_split")]),
                          ("共同测试年2021", [("H1", "w1_label", "common_split"),
                                           ("H2", "w2_label", "common_split"),
                                           ("H3", "h3_label", "common_split")])]:
        for horizon, lab, sp in specs:
            s = df[df[sp].isin(["train", "valid", "test"]) & df[lab].notna()]
            for split in ["train", "valid", "test"]:
                g = s[s[sp] == split]
                split_rows.append({
                    "口径方案": scheme, "horizon": horizon, "split": split,
                    "年份": "、".join(str(int(v)) for v in sorted(g["year"].unique())),
                    "行数": len(g), "正例数": int(g[lab].sum()),
                    "正例率(%)": round(float(g[lab].mean() * 100), 2) if len(g) else np.nan,
                })
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(OUT / "机器学习-lpc-提前期曲线_切分汇总.csv", index=False)

    # ---- 控制台摘要 ----
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n==== 主交付：机器学习-lpc-提前期曲线.csv（各自切分）====")
    print(main_out.to_string(index=False))
    print("\n==== 共同测试年 2021 对照（统一切分重训）====")
    print(detail[detail["口径方案"] == "共同测试年2021"][
        ["horizon", "model", "训练行数", "训练正例数", "验证行数", "验证正例数",
         "测试行数", "测试正例数", "AP", "top5_hits", "top5_precision", "top5_recall",
         "top5_lift", "top2_hits", "top2_precision", "top2_lift"]].to_string(index=False))
    print("\n==== H3 切分 ====")
    print(split_df[(split_df["horizon"] == "H3") & (split_df["口径方案"] == "各自切分")].to_string(index=False))

    # ---- 图 7：两面板提前期曲线 ----
    draw_figure(detail)


def draw_figure(detail):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    specs = [
        ("各自切分", "(a) 各自切分（H1 用 W1 切分，H2/H3 用 W2 切分）",
         "测试年：H1 2022—23；H2 2021—22；H3 2021"),
        ("共同测试年2021", "(b) 共同测试年 2021（统一切分重训，样本相同）",
         "训练 2014—2017 / 验证 2019 / 测试 2021；三窗口同一批 2,361 条"),
    ]
    for ax, (scheme, title, note) in zip(axes, specs):
        sub = detail[(detail["口径方案"] == scheme)]
        for m in ["M1_-ROA", "M2_逻辑回归", "M3_随机森林"]:
            g = sub[sub["model"] == m].set_index("horizon").loc[["H1", "H2", "H3"]]
            ax.plot([0, 1, 2], g["AP"].astype(float).to_numpy(), marker="o", lw=2.0,
                    ms=6, color=COLORS[m], label=MODEL_CN[m])
        pos = [int(sub[(sub["horizon"] == h) & (sub["model"] == "M2_逻辑回归")]["测试正例数"].iloc[0])
               for h in ["H1", "H2", "H3"]]
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"H1\n12 个月\n测试正例 {pos[0]}",
                            f"H2\n13—24 个月\n测试正例 {pos[1]}",
                            f"H3\n25—36 个月\n测试正例 {pos[2]}"], fontsize=9)
        ax.set_xlim(-0.35, 2.35)
        ymax = sub[sub["model"].isin(["M1_-ROA", "M2_逻辑回归", "M3_随机森林"])]["AP"].astype(float).max()
        ax.set_ylim(0.02, ymax * 1.22)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("")
        ax.text(0.5, -0.33, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color="#595959")
    axes[0].set_ylabel("测试集 AP")
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle("图7　提前期曲线：预测窗口从 12 个月拉长到 36 个月的测试集 AP（主样本）",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = FIG / "fig7_提前期曲线.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存：{out}")


if __name__ == "__main__":
    main()
