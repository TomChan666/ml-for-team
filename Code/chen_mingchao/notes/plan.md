# 第一周陈铭超工作清单

【AI 辅助生成｜Codex · GPT-6｜待本人复核】依《02》37—41、62—64 页。仅在有证据且审查通过后勾选。原件、参数或规则变化时取消受影响项的勾选，保留版本及原因，重新核验。各步记录见 records/，本清单不代表小组已验收。

- [x] 1 明确口径。在老师要求、研究方案和本轮范围已知后，逐项判断独立条件，列明键、期间、公式和边界。见 docs/specs/任务与口径.md 和 references/初始字典.md。
- [x] 2 保护原件。前提为范围通过。核对主分支与个人补证的来源、版本、获取记录及只读哈希，结果另存。见 references/inputs.csv，10 项均与原版本逐字节相符。
- [x] 3 读取诊断。前提为输入匹配。核行列、字段、单位、键、缺失、冲突、权限可见性，严禁未经核实补值。见 outputs/diagnostics.json 和 input_fields.csv，600018 两条上市经历已标出。
- [x] 4 单表清理。先查异常，保留原值和排除记录，检查清理后的键、时间及候选事件。见 outputs/cleaning.json、listing_intervals.csv、column_map.csv 和两个 exceptions 表。
- [x] 5 连接与随访。通过单表核验后校验基数、双侧匹配、数值及两个窗口的时间条件。见 outputs/joins.csv、flow.csv、coverage.csv 以及各连接左右未匹配清单。
- [x] 6a 计算九项指标和字典。仅从已审查面板试算，核实单位、分母、连续性、有效数及回算。见 outputs/annual_counts.csv、extreme_cases.csv、ratio_summary.csv、variable_dictionary.csv、missing_reasons.csv 和 recalculation.csv。
- [x] 6b1 公开原件。通过 6a 后固定公告、年报的来源和哈希，核日期与文本位置，隔离冲突。见 references/public_sources.csv、public_hashes.csv、disclosure_index.csv、outputs/public_documents.csv 及 evidence/pdf/。
- [x] 6b2 金额定位。以冻结 PDF 和年报公布日核对同年表头、单位、项目和首列，列页码与差异。见 outputs/amount_checks.csv 和 comparison_checks.csv。
- [x] 6b3 队友补充的主体键。按 P06、P08 直接读取原始主体号，比较警示和退市两种连接方法及多证券情形。见 docs/specs/主体键核对.md、outputs/identity_counts.csv、identity_comparison.csv、exit_if_id_only.csv。
- [x] 6b 试做与证据。前步通过后形成真实约 20 条四类候选，逐条列出处、核查意见、证据强弱，原码与公告证据可查。见 outputs/trial.csv、trial_20.csv、statement_trial.csv、notice_checks.csv、date_conflict.csv、annual_candidates.csv 和 data/processed/review_panel.parquet。
- [x] 7a 结果和字典。逐表核对字段、键、有效数及来源，生成带空白人工栏的工作簿，读回逐格验证。见 outputs/陈铭超_第一周试做与核查.xlsx 与 delivery_fields.csv。
- [x] 7 交付。完成前述范围审查后从原始版本复跑、读回、核对文件与计数，交说明、代码、记录与结果。见 README.md、records/复跑核对.md、outputs/last_run.json 和 local/runs/。12 步均正常退出，124 项逐字节一致。
- [ ] 账户与首版。只有真实授权页面、原始首发材料或可验证的版本证据可作确认。不能从历史导出推断现时权限。
- [x] 交接材料总体核查。陈铭超于 2026-12-13 反馈已核查、基本无问题并要求向个人分支发布。依据见 records/交互/2026-12-13_03.md。
- [ ] 逐行签认和同伴回执。保留原件及署名副本，以实际回执为准。程序及子代理不代签。

- [ ] 正式标签与组内验收。先确认第二窗分母、规模单位、披露时点及特殊口径，再按完整公告史和可追溯首版建样。本轮两窗正式标签均空。
