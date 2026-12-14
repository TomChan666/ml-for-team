# ml-for-team

## 陈铭超 · 第一阶段核查（2026-12-14）

**[12 月 15 日数据完备性复核](Code/chen_mingchao/checks/README.md)**　原包与入库金额逐项一致。底表 28,001 行中有 3 行共 5 个原始空值，首版与警示史覆盖另计。

[直接下载第一阶段交接包（ZIP）](Code/chen_mingchao/phase1/phase1_20261214.zip)　｜　[结果与复现方法](Code/chen_mingchao/phase1/README.md)　｜　[数据章节初稿](Code/chen_mingchao/phase1/数据章节初稿.md)　｜　[审查记录](Code/chen_mingchao/records/第一阶段审阅.md)

无需密码。先看工作簿“核查导航”，可定位 5 条晚报测试记录。两窗候选仍待逐户核实，尚无通过全部审核的建模记录。以下第一周材料保留作版本对照。本节由 AI 辅助整理。

## 陈铭超 · 第一周交接（2026-12-13）

[下载第一周交接包（ZIP）](Code/chen_mingchao/handoff/week1_20261213.zip)　｜　[交接顺序和模型版本说明](Code/chen_mingchao/handoff/README.md)　｜　[试做程序与复现说明](Code/chen_mingchao/README.md)

下载后可直接解压，无需密码。请先阅读交接说明。原包保留第一周试做记录，正式样本与两窗标签待三方共同确认。

本分支保留下方早期导出说明。当前试做以主库 `6542c8f` 为准，`18cbd5d` 仅用于补证，具体版本见[输入记录](Code/chen_mingchao/references/inputs.csv)。本节由 AI 辅助整理。

## 早期导出记录（`18cbd5d`）

该版提交备注为「最终要用的数据库，前面的不用管」。以下保留当时 `data/raw/` 下的 8 份工作簿说明。

| 工作簿 | 用途 |
| --- | --- |
| `STK_LISTEDCOINFOANL.xlsx` | 年度证券信息、行业和上市状态 |
| `CG_Co.xlsx` | 补齐早期证券的上市日、退市日和股票类型 |
| `TRDNEW_Co.xlsx` | 市场类型和上市板块核对，与 `CG_Co.xlsx` 配合使用 |
| `STK_ITEMCHANGE.xlsx` | 新版上市状态变更记录，公告日期覆盖 1998-04-27 至 2026-12-08 |
| `IAR_Rept.xlsx` | 年报公布日期，使用报告类型为年报的记录 |
| `FS_Combas.xlsx` | 合并资产负债表 |
| `FS_Comins.xlsx` | 合并利润表 |
| `FS_Comscfd.xlsx` | 合并现金流量表，直接法 |

当时的计划是保留财务三表原始导出，实证取 2013–2024 财年末的合并年报。用年报公布日核对评分日的信息可得性，用首发年报原文核验金额版本。本次交接的主库和历史补证按上方输入记录区分。
