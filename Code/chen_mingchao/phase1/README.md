# 陈铭超｜第一阶段核查与交接

【AI 辅助整理与复算｜Codex · GPT-6｜2026 年 12 月 14 日】财报指标与首次风险警示研究。范围为[工作清单](../notes/plan.md)中的六项个人准备，按[审查记录](../records/第一阶段审阅.md)逐项核对。本人意见、组员回复和共同决定单独留档。

**[下载第一阶段交接包](phase1_20261214.zip)**　｜　[数据章节初稿](数据章节初稿.md)　｜　[提交历史](https://github.com/TomChan666/ml-for-team/commits/dev/TomChan666/Code/chen_mingchao/phase1)

解压无需密码。先打开《第一阶段核查.xlsx》的“核查导航”。工作簿含导航和 23 张结果表，表头批注提供原字段名。12 列及以上的宽表预设 A3 横向打印，其余数据表用 A4 横向，逐格查阅可直接使用 WPS。可编辑的《数据章节初稿.docx》按教师要求设置正文。另附 23 份 CSV、说明、公开索引和校验清单。第一周旧包保留历史记录，同一事项以本轮复核说明为准。

## 交接时先确认什么

| 对接人 | 先看 | 可处理的内容 |
|---|---|---|
| 陈炫烨 | [事件与两窗](事件口径.md)、工作簿“公告证据” | 核 C02、C07、C18 的日期差异与同次实施决定。188 个主体的补史更早，99 个原因码有别。查首发、当时适用规则和分组，原始原因不能沿用到另一事件。 |
| 林沛成 | [模型勘误](勘误建议.md)、[特征复核](特征复核.md) | 用预测文件行号复查 183 条晚报，其中 5 条在测试组。同步核全期同日及未匹配记录。共享程序需能指定 7、9 项及可选的 12 项。 |
| 陈铭超 | [首版核查](首版核查.md)、[筛选说明](筛选说明.md) | 按统一财年批量补查首份合并报告、上市状态与随访，重点保留无法核验及退出原因。 |
| 三人共同 | [待定事项](../notes/plan.md) | 明确主板范围与代码、同日时点、首版、第二窗分母、切分和特征规则。记录既有结果已查看的事实、决定及版本。 |

个人底表 28,001 行中有 26,181 行严格早于评分日。可查合并原报且时间合格 23 行，九项齐全 17 行。另一项检查有 23 行已凭警示原件排除，两组仅重叠 8 行。两窗全底表严格时点试算的 274、290 条是库内候选。经原件和九项完整度进一步筛查，仅余 2、3 条候选。正式准入数为 0。不能由候选推断正例率或模型优劣。

## 复现方法

使用完整 Git 历史及有访问权的项目副本。只下载阶段包可查看材料，重建依赖项目代码、历史对象和经许可的数据。基准环境为 Windows、Python 3.13.12、Git，依赖见 [requirements.txt](requirements.txt)。在仓库根目录打开 PowerShell，先确认当前版本，勿改动同学分支。

```powershell
git fetch origin
git branch --show-current
git log -1 --format="%H %s" -- Code/chen_mingchao/phase1
Set-Location -LiteralPath Code/chen_mingchao
python -m pip install -r phase1/requirements.txt
```

全新副本首次运行按下列顺序执行。已有本人核验或签认的文件请保留，直接使用下方独立核验命令。首次获取公开原件需要联网，已缓存的原件逐个检查哈希。

```powershell
python -B -X utf8 scripts/run_all.py
python -B -X utf8 phase1/run.py
```

已有完整基准时，独立核验使用下列命令。前者从固定输入复建试做产物，后者在个人项目的独立目录复建本阶段并比较。只核数据时，第二行可追加 `--data-only`。

```powershell
python -B -X utf8 scripts/run_all.py --verify
python -B -X utf8 phase1/run.py --verify
```

- 数据脚本依次为 `dates.py`、`editions.py`、`scope.py`、`labels.py`、`features.py`。`deliver.py` 调用 `workbook.py` 和 `chapter.py` 打包。日志记录代码指纹、运行时提交、工作区状态、依赖、命令、输入及输出哈希。正式交付版本以个人分支的实际提交号为准。
- 试做基准见 `data/processed/` 和 `outputs/last_run.json`。本阶段基准见 `local/phase1/`，独立核验见 `local/phase1_批次号/`，日志见 `local/phase1_logs/`。程序逐个比对 23 份结果表和 43 份核查文件。若列式文件仅编码不同，还须核验字段类型、顺序和每个值。任何数据差异都需查明。阶段包按完整字节比对，供同环境复现。
- 可选执行 `python -B -X utf8 phase1/catalog.py`，另在本地生成 `audit/02_catalog_refresh.csv`，不替换本轮冻结目录，也不计入 66 项。若公开站点更新、断链或校验不符，保留原件与差异记录，重新审定版本。程序不要求登录个人数据库账户。

## 输入与版本

| 证据 | 固定版本及用途 |
|---|---|
| [十项输入与哈希](../references/inputs.csv) | 主库 `6542c8f` 的合并三表、年度名录、上市状态变更及字典。个人补证 `18cbd5d` 的长历史、年报公布日和两项公司资料。原始列映射见 `outputs/column_map.csv`。 |
| [公告清单](../references/public_sources.csv)及[文件校验](../references/public_hashes.csv) | 34 份年报与 30 份公告。另有[年度分类检索](sources/annual_catalog.csv) 75 条及[同日更正公告](https://static.cninfo.com.cn/finalpage/2023-04-18/1216443472.PDF)。原件保存于本地。 |
| [旧版交接](../handoff/README.md) | 试做程序 `bacf463`，交接 `d78a683`。复核边界表、实际公布日、20 例指标和差异清单。 |
| [陈炫烨的事件候选](https://github.com/TomChan666/ml-for-team/tree/eea5cac61f95d5aece548b09aef0cd18527fea4c/data/processed) | `eea5cac` 的主体候选、公告及生效日、原因码、分组。 |
| [林沛成的预测文件](https://github.com/TomChan666/ml-for-team/tree/a139ce6d7629157158bfd3ea786d1a0c1a7b2672/Code) | `a139ce6` 的预测分数和宽口径测试预测。仅复核输入，不改既有预测。 |

## 如何追到具体记录

- 披露时点按 `01_dates` 与 `01_model_dates` 区分分母。用 `01_source_rows` 回到源行，这 2,808 行还包含命中多代码或名录异常的按时记录。正式样本核查按证券与评分日、主体与评分日分别检验唯一性。
- 从 `02_coverage` 到 `02_doc_evidence` 看合并口径与最早可查版本，再从 `03_flow` 到 `03_overlap` 核逐年剔除。第 5、6 步未交叉到证据的行与确实核对通过的行分开列示。
- `04_counts` 中 `timed = short_follow + held + plan_pool`。第二窗 `team_pool = plan_pool − first_year`。这两式只是待核池的算术。按窗检查个体史及结局后才能判正负。`04_flags` 中的争议标识允许重叠。按 `04_cases`、`04_documents` 核公告页码，用 `04_tests` 对照边界。
- 按 `05_fields` 核字段、单位和顺序，按 `05_checks`、`05_reasons`、`05_panel` 核数值、空位和逐年覆盖。核查键、未匹配双方、差异金额、影响行、原始原因、生效日、上下期代入式、两窗与特征联表仅在本地 `local/phase1/audit/` 或独立批次的 `audit/` 内重建。逐行文件 `05_joint.parquet` 有完整审核状态，不得直接送入模型。

## 权限与期末提交

依据[数据来源与权限](../references/来源与权限.md)及个人此前说明，项目有可读取的导出批次和组内使用授权说明。原始大包下载时刻、未获权的更正类资料、当前订阅期限及允许向外部再分发的具体范围未独立核实。本次新增公开材料含程序、方法、汇总、公开公告信息和问题定位，不另传国泰安原始表、完整逐行明细、原件文件、凭据或个人互评。

按《作业与期末项目提交材料要求初稿》第 2—3 页，期末由组长汇总 6,000 字以上的报告 PDF、实际展示材料、完整 `Code/`、关键 AI 交互、Git 历史与最终提交标识、复现说明，并提供仓库链接。报告正文用宋体小四、1.25 倍行距，末页写分工。教师统一提供的数据无需重复上传，自取数据说明来源及获取办法，受限部分须确认可交付范围与渠道。课程结束后一周内交电子、打印及附件，具体日期、平台与打印安排以另行通知为准。个人互评由各人直接交助教。本阶段包供组内核对，期末仍须补齐正式数据、报告及相应附件。
