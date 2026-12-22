# -*- coding: utf-8 -*-
"""
步骤9：报告图表（初稿）

只读取步骤1—8 已落盘的 CSV / 数据侧标签表，不重新训练模型；输出 PNG 到 report/figures/。

输入：
  Code/机器学习-lpc-建模表_带标签.csv
  Code/机器学习-lpc-四模型对比.csv
  Code/机器学习-lpc-逐年评价.csv
  Code/机器学习-lpc-提前天数明细.csv
  Code/机器学习-lpc-名额比较.csv
  Code/机器学习-lpc-现金流增量检验.csv
  data/processed/st_first_events.csv
输出：
  report/figures/fig1_样本切分.png
  report/figures/fig2_四模型测试AP.png
  report/figures/fig3_逐年AP.png
  report/figures/fig4_提前天数与事件月份.png
  report/figures/fig5_名额档位.png
  report/figures/fig6_现金流增量.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

C_MAIN = "#1f4e79"
C_ACCENT = "#c0504d"
C_GRAY = "#8c8c8c"
C_GREEN = "#4f8a5b"
C_GOLD = "#bf9000"
SPLIT_CN = {"train": "训练", "valid": "验证", "test": "测试"}
MODEL_CN = {
    "M0_常数分数": "M0 常数",
    "M1_-ROA": "M1 −ROA",
    "M2_逻辑回归": "M2 逻辑回归",
    "M3_随机森林": "M3 随机森林",
    "B0a_净资产为负": "B0-a 净资产为负",
    "B0b_资产负债率": "B0-b 资产负债率",
}
COLORS = {
    "M0_常数分数": "#bfbfbf",
    "M1_-ROA": "#9dc3e6",
    "M2_逻辑回归": C_MAIN,
    "M3_随机森林": C_ACCENT,
    "B0a_净资产为负": "#a6a6a6",
    "B0b_资产负债率": "#7f7f7f",
}


def fig1():
    df = pd.read_csv(ROOT / "Code" / "机器学习-lpc-建模表_带标签.csv")
    df = df[df["in_main_sample"].astype(bool)]
    rows = []
    for w, l, s in [("W1 未来一年", "w1_label", "w1_split"), ("W2 满一年", "w2_label", "w2_split")]:
        v = df[df[l].notna()]
        for sp in ["train", "valid", "test"]:
            g = v[v[s] == sp]
            rows.append({"window": w, "split": sp, "n": len(g), "pos": int(g[l].sum()),
                         "prev": g[l].mean() * 100})
    d = pd.DataFrame(rows)
    d["label"] = d["window"].str[:2] + "-" + d["split"].map(SPLIT_CN)
    colors = [C_MAIN if x.startswith("W1") else C_ACCENT for x in d["window"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for ax, col, title, fmt in zip(
        axes,
        ["n", "pos", "prev"],
        ["样本数（条）", "正例数（家/年）", "正例率（%）"],
        ["{:,.0f}", "{:,.0f}", "{:.2f}%"],
    ):
        bars = ax.bar(d["label"], d[col], color=colors, width=0.68)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        for b, v in zip(bars, d[col]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, max(d[col]) * 1.18)
    fig.suptitle("图1　两窗口时间切分的样本与正例分布（v1.4 严格早于主样本：沪深主板非金融，剔 422 家退出名单）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig1_样本切分.png", bbox_inches="tight")
    plt.close(fig)


def fig2():
    d = pd.read_csv(ROOT / "Code" / "机器学习-lpc-四模型对比.csv")
    d = d[(d["split"] == "test") & (d["口径"] == "主口径")]
    models = ["M0_常数分数", "M1_-ROA", "M2_逻辑回归", "M3_随机森林",
              "B0a_净资产为负", "B0b_资产负债率"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, w in zip(axes, ["W1", "W2"]):
        sub = d[d["window"] == w].set_index("model").loc[models]
        colors = [COLORS[m] for m in models]
        bars = ax.bar([MODEL_CN[m] for m in models], sub["AP"], color=colors, width=0.7)
        ax.set_title(f"{'W1 未来一年' if w == 'W1' else 'W2 满一年'}（n={int(sub['n'].iloc[0]):,}，正例 {int(sub['pos'].iloc[0])}，"
                     f"正例率 {sub['prevalence'].iloc[0]:.4f}，虚线）", fontsize=10)
        ax.set_ylim(0, 0.18)
        ax.axhline(sub["prevalence"].iloc[0], color="#555555", ls=":", lw=1.2)
        for b, v in zip(bars, sub["AP"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
        ax.tick_params(axis="x", rotation=25, labelsize=8.5)
        ax.axvline(3.5, color="#bbbbbb", lw=0.8)
    axes[0].set_ylabel("测试集平均精确率 AP")
    fig.suptitle("图2　四模型与附加基线的测试集 AP 对比（前四柱为方案点名四模型，后两柱为规则基线）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig2_四模型测试AP.png", bbox_inches="tight")
    plt.close(fig)


def fig3():
    d = pd.read_csv(ROOT / "Code" / "机器学习-lpc-逐年评价.csv")
    models = ["M1_-ROA", "M2_逻辑回归", "M3_随机森林"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), sharey=True)
    for ax, w in zip(axes, ["W1", "W2"]):
        sub = d[(d["window"] == w) & (d["model"].isin(models))]
        years = sorted(sub["year"].unique())
        x = np.arange(len(years))
        width = 0.25
        for k, m in enumerate(models):
            g = sub[sub["model"] == m].set_index("year").loc[years]
            xx = x + (k - 1) * width
            bars = ax.bar(xx, g["AP"].values, width * 0.92, color=COLORS[m], label=MODEL_CN[m])
            for b, v in zip(bars, g["AP"].values):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=8, color=COLORS[m])
        ax.set_xticks(x)
        ax.set_xticklabels([str(y) for y in years])
        ax.set_ylim(0, 0.28)
        ax.set_title("W1 未来一年" if w == "W1" else "W2 满一年", fontsize=10.5)
        ax.set_xlabel("评分截面年份")
        ax.set_ylabel("测试年 AP")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("图3　测试集逐年 AP：主样本各年度模型排序（v1.4）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig3_逐年AP.png", bbox_inches="tight")
    plt.close(fig)


def fig4():
    ev = pd.read_csv(ROOT / "data" / "processed" / "st_first_events.csv")
    m = pd.to_datetime(ev["first_st_date"], errors="coerce").dt.month
    mc = m.value_counts().reindex(range(1, 13), fill_value=0)

    adv = pd.read_csv(ROOT / "Code" / "机器学习-lpc-提前天数明细.csv")
    adv = adv[adv["model"].isin(["M2_逻辑回归", "M3_随机森林"])]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    bars = ax.bar(mc.index, mc.values, color=C_MAIN, width=0.72)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("首次风险警示公告月份")
    ax.set_ylabel("事件数（家）")
    ax.set_title("(a) 540 个首次事件的公告月份分布（v1.4 全历史）", fontsize=10.5)
    for b in bars:
        if b.get_height() > 0:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{int(b.get_height())}", ha="center", fontsize=7.5)
    ax.axvline(4, color=C_ACCENT, ls="--", lw=1)
    ax.text(4.45, max(mc.values) * 0.92, "4 月：{:.1f}%".format(mc[4] / mc.sum() * 100), color=C_ACCENT, fontsize=9)

    ax = axes[1]
    groups = [("W1", "M2_逻辑回归"), ("W1", "M3_随机森林"),
              ("W2", "M2_逻辑回归"), ("W2", "M3_随机森林")]
    data, labels, colors = [], [], []
    for w, mo in groups:
        g = adv[(adv["window"] == w) & (adv["model"] == mo)]["advance_days"]
        data.append(g.values)
        labels.append(f"{w}\n{'M2 逻辑' if mo == 'M2_逻辑回归' else 'M3 随机森林'}")
        colors.append(C_MAIN if mo == "M2_逻辑回归" else C_ACCENT)
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="black", lw=1.4))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(max(x) for x in data) * 1.18)
    ax.set_ylabel("提前天数（评分日 → 首次公告日）")
    ax.set_title("(b) 前5%名额命中正例的提前天数", fontsize=10.5)
    for i, g in enumerate(data, 1):
        ax.text(i, np.median(g) + 22, f"中位 {np.median(g):.0f} 天", ha="center", fontsize=8)
    fig.suptitle("图4　公告季节性决定提前天数的月份集中（v1.4 全历史 540 个首次 ST 事件）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig4_提前天数与事件月份.png", bbox_inches="tight")
    plt.close(fig)


def fig5():
    d = pd.read_csv(ROOT / "Code" / "机器学习-lpc-名额比较.csv")
    d["quota"] = d["quota"].astype(str).str.rstrip("%").astype(int)
    models = ["M2_逻辑回归", "M3_随机森林", "B0b_资产负债率", "M0_常数分数"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2), sharex=True)
    for j, w in enumerate(["W1", "W2"]):
        for i, metric in enumerate(["查准率", "召回率"]):
            ax = axes[i, j]
            for m in models:
                g = d[(d["window"] == w) & (d["model"] == m)].sort_values("quota")
                ls = "--" if m in ("B0b_资产负债率", "M0_常数分数") else "-"
                ax.plot(g["quota"], g[metric], marker="o", lw=1.8, ls=ls,
                        color=COLORS[m], label=MODEL_CN[m])
            ax.set_title(f"{'W1 未来一年' if w == 'W1' else 'W2 满一年'}：{metric}", fontsize=10.5)
            ax.set_ylim(0, 0.60 if metric == "召回率" else 0.26)
            ax.set_xticks([2, 5, 10])
            ax.set_xticklabels(["2%", "5%", "10%"])
            ax.tick_params(labelsize=9)
            if i == 1:
                ax.set_xlabel("名额档位（每截面取前 k%）")
            if j == 0:
                ax.set_ylabel(metric)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, frameon=False, loc="lower center", ncol=4)
    fig.suptitle("图5　名额档位下的查准率与召回率（虚线为对照/基线）", fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(OUT / "fig5_名额档位.png", bbox_inches="tight")
    plt.close(fig)


def fig6():
    d = pd.read_csv(ROOT / "Code" / "机器学习-lpc-现金流增量检验.csv")
    groups = ["基础组(7项)", "基础+现金流(9项,主模型)", "扩展组(12项)"]
    short = ["7 项基础", "9 项主模型（+现金流）", "12 项扩展（+变化量）"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(3)
    width = 0.34
    for k, (win, color) in enumerate([("W1", C_MAIN), ("W2", C_ACCENT)]):
        vals = [d[(d["window"] == win) & (d["特征组"] == g)]["测试集AP"].iloc[0] for g in groups]
        off = (k - 0.5) * width
        bars = ax.bar(x + off, vals, width, color=color, alpha=0.6, label=f"{win}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("测试集 AP")
    ax.set_ylim(0, 0.16)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    cov = {}
    for win in ["W1", "W2"]:
        r = d[(d["window"] == win) & (d["特征组"] == groups[0])].iloc[0]
        cov[win] = (int(r["共同子样本数"]), int(r["有效切分样本数"]), r["共同子样本覆盖率"] * 100)
    ax.set_title("图6　现金流增量检验（H2）：7 项 → 9 项加入现金流后 AP 未上升；12 项为扩展\n"
                 f"（共同子样本：W1 {cov['W1'][0]:,}/{cov['W1'][1]:,}={cov['W1'][2]:.1f}%，"
                 f"W2 {cov['W2'][0]:,}/{cov['W2'][1]:,}={cov['W2'][2]:.1f}%；C 由 7 项基础组验证集选定后固定）",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_现金流增量.png", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6]:
        fn()
        print("ok", fn.__name__)
    print("图表已输出:", OUT)
