# ml-for-team

> 经济金融机器学习期末小组项目 · 《财报指标能否提前一年预警上市公司被 ST》

## 本分支内容（dev/lengpaocha013-collab · 林沛成 · 模型端）

- `Code/`：ST 预警模型端完整程序（步骤 1–6，已接入真实数据）+ 运行产出 CSV，详见 `Code/机器学习-lpc-README.md`。
- 已按 `docs/研究口径约定_v1.1.md`（main 分支）与 `docs/接口问题清单.md` 的 4 处冲突全部修正，并接入真实 parquet 数据跑通。

## 数据来源

- 真实数据在 `main` 分支：`data/processed/*.parquet`（财报三表）、`data/raw/STK_*.xlsx`（事件表 + 名录表）。
- 本分支不含数据文件，复现时先把 main 的数据放到仓库根目录，再运行 `Code/` 下脚本。
